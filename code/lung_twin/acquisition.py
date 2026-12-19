from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydicom import dcmread
from pydicom.dataset import Dataset
from scipy import ndimage

from .gas import Array
from .records import Series
from .sources import atomic
from .volumes import Volume, segment_lung


@dataclass(frozen=True)
class Frame:
    data: Volume
    affine: Array
    reference: str
    subject: str
    study: str
    channel: str

    def __post_init__(self) -> None:
        if self.data.ndim != 3 or not np.isfinite(self.data).all():
            raise ValueError("Invalid image stack")
        if self.affine.shape != (4, 4) or not np.allclose(self.affine[-1], [0, 0, 0, 1]):
            raise ValueError("Invalid grid mapping")
        if not np.isfinite(self.affine).all() or abs(np.linalg.det(self.affine[:3, :3])) < 1e-9:
            raise ValueError("Degenerate spatial geometry")
        if self.channel not in ("CT", "PT") or not self.reference:
            raise ValueError("Missing imaging reference")

    @property
    def spacing(self) -> Array:
        return np.asarray(np.linalg.norm(self.affine[:3, :3], axis=0), dtype=float)

    def aligned(
        self, target: Frame, target_to_source: Array | None = None, reviewed_same_day: bool = False
    ) -> Volume:
        if self.subject != target.subject or (
            self.study != target.study and (not reviewed_same_day or target_to_source is None)
        ):
            raise ValueError("Forbidden cross-examination image fusion")
        if target_to_source is None:
            if self.reference != target.reference:
                raise ValueError("A reviewed spatial mapping is required for different frames")
            target_to_source = np.eye(4)
        if target_to_source.shape != (4, 4) or not np.allclose(target_to_source[-1], [0, 0, 0, 1]):
            raise ValueError("Expected homogeneous physical coordinates")
        if not np.isfinite(target_to_source).all() or np.linalg.det(target_to_source[:3, :3]) <= 0:
            raise ValueError("Invalid inter-modality transform")
        voxel = np.linalg.solve(self.affine, target_to_source @ target.affine)
        values = ndimage.affine_transform(
            self.data,
            voxel[:3, :3],
            offset=voxel[:3, 3],
            output_shape=target.data.shape,
            order=1,
            prefilter=False,
            cval=0.0,
        )
        return np.asarray(values, dtype=np.float32)


def direction(header: Dataset) -> tuple[Array, Array, Array]:
    raw = np.asarray(header.ImageOrientationPatient, dtype=float)
    if raw.shape != (6,) or not np.isfinite(raw).all():
        raise ValueError("Missing direction cosines")
    along_column, along_row = raw.reshape(2, 3)
    normal = np.cross(along_column, along_row)
    axes = np.stack((normal, along_row, along_column))
    if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-4):
        raise ValueError("Nonorthogonal acquisition axes")
    return normal, along_row, along_column


def geometry(headers: Sequence[Dataset]) -> tuple[list[int], Array]:
    if len(headers) < 2:
        raise ValueError("A three-dimensional acquisition requires multiple planes")
    reference = headers[0]
    axes = np.stack(direction(reference))
    spacing = np.asarray(reference.PixelSpacing, dtype=float)
    if spacing.shape != (2,) or not np.all(spacing > 0):
        raise ValueError("Invalid in-plane resolution")
    locations = []
    for header in headers:
        if (header.Rows, header.Columns) != (reference.Rows, reference.Columns):
            raise ValueError("Variable acquisition matrix")
        if not np.allclose(header.PixelSpacing, spacing) or not np.allclose(
            direction(header), axes, atol=1e-5
        ):
            raise ValueError("Incompatible plane geometry")
        locations.append(np.array(header.ImagePositionPatient, dtype=float))
    positions = np.stack(locations)
    depth = positions @ axes[0]
    order = np.argsort(depth)
    deltas = np.diff(depth[order])
    dz = float(np.median(deltas))
    if dz <= 0 or not np.allclose(deltas, dz, atol=0.01, rtol=1e-4):
        raise ValueError("Duplicate, missing or nonuniform axial planes")
    steps = np.diff(positions[order], axis=0)
    if not np.allclose(steps, dz * axes[0], atol=0.01):
        raise ValueError("Gantry tilt requires upstream geometric correction")
    affine = np.eye(4)
    affine[:3, :3] = axes.T @ np.diag([dz, *spacing])
    affine[:3, 3] = positions[order[0]]
    return order.tolist(), affine


def calibrated(ds: Dataset, suv_factor: float | None) -> Volume:
    if int(ds.get("NumberOfFrames", 1)) != 1 or int(ds.SamplesPerPixel) != 1:
        raise ValueError("Only single-frame monochrome files are supported")
    slope = float(ds.get("RescaleSlope", 1))
    intercept = float(ds.get("RescaleIntercept", 0))
    if not np.isfinite(slope + intercept) or slope <= 0:
        raise ValueError("Invalid pixel scaling")
    scaled = ds.pixel_array.astype(np.float32) * slope + intercept
    if ds.Modality == "CT":
        if ds.get("RescaleType", "HU") != "HU" or suv_factor is not None:
            raise ValueError("CT must be calibrated in HU")
    elif ds.Modality == "PT":
        units = str(ds.get("Units", ""))
        if units == "GML":
            if suv_factor is not None or ds.get("SUVType", "BW") != "BW":
                raise ValueError("Unexpected SUV normalization or duplicate scaling")
        elif units == "BQML":
            if suv_factor is None or not np.isfinite(suv_factor) or suv_factor <= 0:
                raise ValueError("Supply a verified activity-to-SUV factor")
            scaled = scaled * suv_factor
        else:
            raise ValueError("Unrecognized PET units")
        if np.min(scaled) < 0:
            raise ValueError("Negative calibrated PET values require review")
    else:
        raise ValueError("No calibration for this modality")
    return np.asarray(scaled, dtype=np.float32)


def seconds(value: object) -> float:
    text = str(value)
    if not re.fullmatch(r"[0-9]{6}(?:\.[0-9]{1,6})?", text):
        raise ValueError("Incomplete DICOM time")
    hour, minute, second = int(text[:2]), int(text[2:4]), float(text[4:])
    if hour >= 24 or minute >= 60 or second >= 60:
        raise ValueError("Invalid DICOM time")
    return 3600 * hour + 60 * minute + second


def activity_scale(headers: Sequence[Dataset], acrin_fdg: bool = False) -> float:
    keys = set()
    for h in headers:
        if h.get("Units") != "BQML" or h.get("DecayCorrection") != "START":
            raise ValueError("Expected activity corrected to scan start")
        if not {"ATTN", "DECY"}.issubset(h.get("CorrectedImage", ())):
            raise ValueError("Unconfirmed attenuation or decay correction")
        items = h.get("RadiopharmaceuticalInformationSequence", ())
        if len(items) != 1:
            raise ValueError("A single identified FDG administration is required")
        item = items[0]
        name = str(item.get("Radiopharmaceutical", "")).upper().strip()
        nuclides = item.get("RadionuclideCodeSequence", ())
        acrin_f18 = (
            acrin_fdg
            and not name
            and len(nuclides) == 1
            and "FLUORINE" in str(nuclides[0].get("CodeMeaning", "")).upper()
            and "18" in str(nuclides[0].get("CodeMeaning", ""))
        )
        if not acrin_f18 and not re.search(r"\bFDG\b|FLUORODEOXYGLUCOSE", name):
            raise ValueError("Unconfirmed FDG administration")
        day = str(h.get("SeriesDate", ""))
        if not re.fullmatch(r"[0-9]{8}", day) or day != str(h.get("AcquisitionDate", "")):
            raise ValueError("Ambiguous acquisition date")
        when = seconds(h.get("SeriesTime"))
        if when > seconds(h.get("AcquisitionTime")):
            raise ValueError("Postprocessed series needs a reviewed activity factor")
        stamp = str(item.get("RadiopharmaceuticalStartDateTime", ""))
        if stamp and not stamp.startswith(day):
            raise ValueError("Administration day differs from scan day")
        start = seconds(stamp[8:] if stamp else item.get("RadiopharmaceuticalStartTime"))
        if (
            stamp
            and "RadiopharmaceuticalStartTime" in item
            and start != seconds(item.RadiopharmaceuticalStartTime)
        ):
            raise ValueError("Conflicting administration times")
        if start >= when:
            raise ValueError("Ambiguous elapsed time")
        weight = float(h.get("PatientWeight", 0))
        dose = float(item.get("RadionuclideTotalDose", 0))
        half_life = float(item.get("RadionuclideHalfLife", 0))
        if not np.isfinite([weight, dose, half_life]).all() or min(weight, dose, half_life) <= 0:
            raise ValueError("Missing or invalid dose, weight or half life")
        if "RescaleSlope" not in h or "RescaleIntercept" not in h:
            raise ValueError("Missing PET rescale parameters")
        keys.add((day, when, start, weight, dose, half_life))
    if len(keys) != 1:
        raise ValueError("Inconsistent PET calibration across planes")
    _, when, start, weight, dose, half_life = keys.pop()
    activity = dose * 2 ** (-(when - start) / half_life)
    if activity <= 0:
        raise ValueError("Invalid remaining activity")
    return float(weight * 1000 / activity)


def check_index(headers: Sequence[Dataset], expected: Series) -> None:
    if len(headers) != expected.frames:
        raise ValueError("Incomplete indexed series")
    for h in headers:
        if (h.PatientID, h.StudyInstanceUID, h.SeriesInstanceUID, h.Modality) != (
            expected.subject,
            expected.study,
            expected.uid,
            expected.channel,
        ):
            raise ValueError("Plane and indexed series disagree")
        if expected.day is not None:
            day = datetime.strptime(str(h.get("StudyDate", "")), "%Y%m%d").date()
            if day.toordinal() != expected.day:
                raise ValueError("Study date differs from index")


def read_stack(
    folder: Path,
    channel: str,
    suv_factor: float | None = None,
    *,
    expected: Series | None = None,
    use_header: bool = False,
    acrin_fdg: bool = False,
) -> Frame:
    paths = sorted(folder.glob("*.dcm"))
    if not paths:
        raise ValueError("No DICOM files selected")
    headers = [dcmread(path, stop_before_pixels=True) for path in paths]
    unique_fields = (
        "PatientID",
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "FrameOfReferenceUID",
        "Modality",
    )
    for name in unique_fields:
        values = {str(h.get(name, "")).strip() for h in headers}
        if len(values) != 1 or not all(values):
            raise ValueError("Mixed or incomplete DICOM series")
    if len({str(h.SOPInstanceUID) for h in headers}) != len(headers):
        raise ValueError("Repeated plane object")
    reference = headers[0]
    if reference.Modality != channel:
        raise ValueError("Unexpected modality")
    if expected is not None:
        check_index(headers, expected)
    if channel == "PT":
        units = {h.get("Units") for h in headers}
        if len(units) != 1:
            raise ValueError("Inconsistent PET units")
        if use_header and units == {"BQML"}:
            if suv_factor is not None:
                raise ValueError("Specify one activity calibration method")
            suv_factor = activity_scale(headers, acrin_fdg)
    order, affine = geometry(headers)
    data = np.empty((len(paths), int(reference.Rows), int(reference.Columns)), dtype=np.float32)
    for index, i in enumerate(order):
        data[index] = calibrated(dcmread(paths[i]), suv_factor)
    return Frame(
        data,
        affine,
        str(reference.FrameOfReferenceUID),
        str(reference.PatientID),
        str(reference.StudyInstanceUID),
        channel,
    )


def annotation_data(path: Path, shape: tuple[int, ...]) -> dict[str, np.ndarray[Any, Any]]:
    expected = {"lesion": shape, "lung": shape, "lobes": (5, *shape), "box": (2, 3), "center": (3,)}
    fields = {}
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) - set(expected):
            raise ValueError("Unrecognized annotation payload")
        for name in source.files:
            field = source[name]
            if field.shape != expected[name] or not np.isfinite(field).all():
                raise ValueError("Mismatched annotation dimensions")
            if name not in ("box", "center") and np.any((field < 0) | (field > 1)):
                raise ValueError("Expected fractional mask membership")
            fields[name] = field
    if "lesion" in fields and "box" not in fields:
        raise ValueError("A baseline box is required for lesion localization")
    return fields


def restrict_thorax(payload: dict[str, np.ndarray[Any, Any]], margin: float) -> None:
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Invalid thoracic margin")
    if "lung" not in payload:
        payload["lung"] = segment_lung(payload["ct"])
    lung = payload["lung"]
    if not lung.any():
        raise ValueError("Empty pulmonary support")
    limits = ndimage.find_objects((lung > 0).astype(np.uint8), max_label=1)[0]
    low = np.array([axis.start for axis in limits])
    high = np.array([axis.stop for axis in limits])
    shape = np.array(lung.shape)
    if "box" in payload:
        box = payload["box"]
        if (
            np.any(box[0] < 0)
            or np.any(box[1] > shape)
            or np.any(box[0] >= box[1])
            or not np.all(box == box.astype(int))
        ):
            raise ValueError("Invalid box on native CT grid")
        low = np.minimum(low, box[0].astype(int))
        high = np.maximum(high, box[1].astype(int))
    if "center" in payload:
        center = payload["center"]
        if np.any(center < 0) or np.any(center >= shape):
            raise ValueError("Center outside native CT grid")
        low = np.minimum(low, np.floor(center).astype(int))
        high = np.maximum(high, np.ceil(center).astype(int) + 1)
    padding = np.ceil(margin / payload["spacing"]).astype(int)
    low = np.maximum(0, low - padding)
    high = np.minimum(shape, high + padding)
    crop = tuple(slice(int(i), int(j)) for i, j in zip(low, high, strict=True))
    for name in ("ct", "pet", "lung", "lesion", "lobes"):
        if name in payload:
            region: Any = (Ellipsis, *crop)
            payload[name] = payload[name][region]
    for name in ("box", "center"):
        if name in payload:
            payload[name] = payload[name] - low
    payload["origin_index"] = low
    payload["native_shape"] = shape


def prepare(
    ct: Frame,
    output: Path,
    annotations: Path | None,
    pet: Frame | None,
    target_to_pet: Array | None,
    thoracic_margin: float | None = None,
    reviewed_same_day: bool = False,
) -> None:
    if output.suffix != ".npz" or output.exists():
        raise ValueError("Select a new NPZ destination")
    if ct.channel != "CT" or (pet is not None and pet.channel != "PT"):
        raise ValueError("Expected CT and optional calibrated FDG-PET")
    if pet is None and target_to_pet is not None:
        raise ValueError("PET registration has no source")
    payload: dict[str, np.ndarray[Any, Any]] = {"ct": ct.data, "spacing": ct.spacing}
    if annotations is not None:
        payload.update(annotation_data(annotations, ct.data.shape))
    if pet is not None:
        payload["pet"] = pet.aligned(ct, target_to_pet, reviewed_same_day)
    if thoracic_margin is not None:
        restrict_thorax(payload, thoracic_margin)
    with atomic(output) as target:
        with target.open("wb") as handle:
            np.savez_compressed(handle, allow_pickle=False, **payload)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a single audited acquisition to a common CT grid"
    )
    parser.add_argument("ct", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fdg", type=Path)
    parser.add_argument("--suv-factor", type=float)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--ct-to-fdg", type=Path)
    args = parser.parse_args()
    if args.fdg is None and args.suv_factor is not None:
        parser.error("A PET factor requires an FDG series")
    ct = read_stack(args.ct, "CT")
    pet = read_stack(args.fdg, "PT", args.suv_factor) if args.fdg else None
    mapping = np.load(args.ct_to_fdg, allow_pickle=False) if args.ct_to_fdg else None
    prepare(ct, args.output, args.annotations, pet, mapping)


if __name__ == "__main__":
    main()
