from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from pydicom import dcmread
from pydicom.dataset import Dataset

from . import RELEASE
from .archive import Visit, build_roster, census, selected_pairs
from .crosscheck import independent_screen
from .folds import Study, assemble, fold_indices, load_roster
from .sources import digest, structure_record
from .training import Engine, StageObjective, Worker, create_world, curriculum, set_seed
from .volumes import Processor, fit_quantiles


def verify_clinical(root: Path, index: Sequence[Visit], config: DictConfig) -> dict[str, Any]:
    expected = {}
    for visit in index:
        case = visit.clinical
        if visit.role != "baseline" or case is None:
            continue
        record = visit.entry("baseline.npz")
        expected[case.subject] = (
            record["site"],
            record["peak"],
            record["outcome"],
            record["reserve"],
            date.fromordinal(case.image_day),
            date.fromordinal(case.followup_day),
            case.followup,
        )
    independent_screen(root, expected)
    return {"status": "PASS", "independently_linked": len(expected), **census(index, config)}


def axial_files(directory: Path) -> list[Path]:
    ordered = []
    for path in directory.glob("*.dcm"):
        plane = dcmread(
            path,
            stop_before_pixels=True,
            specific_tags=["ImagePositionPatient", "ImageOrientationPatient"],
        )
        if list(plane.ImageOrientationPatient) != [1, 0, 0, 0, 1, 0]:
            raise ValueError("Independent sample check expects axial input")
        ordered.append((float(plane.ImagePositionPatient[-1]), path))
    return [item[1] for item in sorted(ordered)]


def reference_activity(plane: Dataset) -> float:
    dose = plane.RadiopharmaceuticalInformationSequence[0]

    def parse(value: object) -> datetime:
        text = str(value)
        return datetime.strptime(text, "%H%M%S.%f" if "." in text else "%H%M%S")

    elapsed = (parse(plane.SeriesTime) - parse(dose.RadiopharmaceuticalStartTime)).total_seconds()
    decay = math.log(2) / float(dose.RadionuclideHalfLife)
    return (
        float(plane.PatientWeight)
        * 1000
        * math.exp(decay * elapsed)
        / float(dose.RadionuclideTotalDose)
    )


def verify_alignment(folder: Path, file: Path) -> None:
    ct = axial_files(folder / "CT")
    pt = axial_files(folder / "PT")
    with np.load(file, allow_pickle=False) as grid:
        pet = grid["pet"]
        roi = grid["lung"]
        peak = np.unravel_index(np.argmax(pet * roi), pet.shape)
        z, y, x = grid["origin_index"] + np.asarray(peak)
        plane = dcmread(ct[z])
        hu = float(plane.pixel_array[y, x]) * float(plane.RescaleSlope) + float(
            plane.RescaleIntercept
        )
        np.testing.assert_allclose(grid["ct"][peak], hu, atol=1e-4)
        target = np.array(plane.ImagePositionPatient, dtype=float)
        target[:2] += np.asarray(plane.PixelSpacing, dtype=float)[::-1] * [x, y]
        first = dcmread(pt[0], stop_before_pixels=True)
        last = dcmread(pt[-1], stop_before_pixels=True)
        dz = (last.ImagePositionPatient[-1] - first.ImagePositionPatient[-1]) / (len(pt) - 1)
        offset = target - np.array(first.ImagePositionPatient, dtype=float)
        a, b, c = offset / [first.PixelSpacing[1], first.PixelSpacing[0], dz]
        i, j, k = map(math.floor, (a, b, c))
        if not (0 <= k < len(pt) - 1 and 0 <= i < first.Columns - 1 and 0 <= j < first.Rows - 1):
            raise ValueError("Calibration observation outside PET support")
        value = 0.0
        for layer, w in ((k, 1 + k - c), (k + 1, c - k)):
            scan = dcmread(pt[layer])
            raw = scan.pixel_array[j : j + 2, i : i + 2].astype(float)
            pixels = raw * float(scan.RescaleSlope) + float(scan.RescaleIntercept)
            point = np.array([1 + j - b, b - j]) @ pixels @ np.array([1 + i - a, a - i])
            value += w * float(point) * reference_activity(scan)
        if value <= 0:
            raise ValueError("No positive reference uptake")
        np.testing.assert_allclose(pet[peak], value, rtol=0.001, atol=1e-5)


def training_fold(index: Sequence[Visit], rows: Sequence[Study], config: DictConfig) -> int:
    clinical = [v for v in index if v.role == "baseline"]
    strata = [
        (str(v.clinical.site), v.clinical.reserve is not None)
        for v in clinical
        if v.clinical is not None
    ]
    folds = fold_indices(strata, config.reported.folds, config.engineering.seed)
    sample = {row.person for row in rows if row.partition == "D1"}
    if not sample or not sample.issubset({v.person for v in clinical}):
        raise ValueError("Unmatched D1 baseline in sample")
    for position, validation in enumerate(folds):
        if sample.isdisjoint(clinical[i].person for i in validation):
            return position
    raise ValueError("The sample crosses the validation boundary of every fold")


def spatial_update(roster: Path, config: DictConfig, scratch: Path) -> dict[str, Any]:
    rows = load_roster(roster)
    worker = Worker(torch.device("cpu"))
    phase = curriculum(config)[0]
    set_seed(phase.seed)
    bounds = fit_quantiles([s.baseline for s in rows], config.engineering.pet_quantiles)
    processor = Processor(
        bounds, edge=config.reported.reference_edge, spacing=config.reported.grid_mm
    )
    batch = assemble(rows, processor, phase.name, worker.device)
    if batch.measured.any() or any(
        t.isfinite().any() for t in (batch.start, batch.target, batch.reserve)
    ):
        raise ValueError("Clinical supervision entered a spatial batch")
    if (
        not batch.baseline.available.all()
        or not (batch.baseline.regions[:, -1].flatten(1).sum(1) > 0).all()
    ):
        raise ValueError("Missing PET or pulmonary support")

    def start() -> Engine:
        return Engine(StageObjective(create_world(config), phase, config), worker)

    engine = start()
    for group in engine.optimizer.param_groups:
        group["lr"] = phase.lr(0, config.reported.warmup)
    weights = dict(engine.objective.world.named_parameters())
    initial = {
        name: v.detach().clone()
        for name, v in weights.items()
        if name in {"ct.0.0.weight", "pet.0.0.weight"}
    }
    loss, norm = engine.train_batch(batch)
    if (
        norm <= 0
        or not math.isfinite(norm)
        or len(initial) != 2
        or any(torch.equal(weights[name], v) for name, v in initial.items())
    ):
        raise ArithmeticError("Both imaging branches must update")
    state = scratch / "spatial.pt"
    signature = digest(roster)
    engine.store(state, 1, signature, [loss])
    fresh = start()
    if fresh.restore(state, signature) != (1, [loss]) or fresh.steps != 1:
        raise ArithmeticError("Incorrect training state recovery")
    restored = fresh.objective.state_dict()
    for name, parameter in engine.objective.state_dict().items():
        torch.testing.assert_close(parameter, restored[name], rtol=0, atol=0)
    torch.testing.assert_close(
        engine.optimizer.state_dict(), fresh.optimizer.state_dict(), rtol=0, atol=0
    )
    return {
        "status": "PASS",
        "paired_batch": len(rows),
        "shape": list(batch.baseline.ct.shape),
        "objective": loss,
        "gradient_norm": norm,
        "updated_encoders": len(initial),
        "restored_updates": fresh.steps,
        "learning_rate": engine.optimizer.param_groups[0]["lr"],
    }


def verify_pixels(
    images: Path, index: Sequence[Visit], config: DictConfig, scratch: Path
) -> dict[str, Any]:
    receipt = structure_record(images)
    sample = json.loads((RELEASE / "source_register.json").read_text())["spatial_sample"]
    if receipt != sample["files"]:
        raise ValueError("Unexpected source files for the spatial verification")
    if any(p.name in {"review.json", "regions.npz", "ct_to_pet.npy"} for p in images.rglob("*")):
        raise ValueError("The reference sample requires unmodified inputs")
    output = scratch / "inputs"
    coverage = build_roster(index, images, output, config, True)
    roster = output / "roster.json"
    rows = load_roster(roster)
    selected = selected_pairs(index, images, True)
    for row in rows:
        visit = selected[row.person, "C" if row.partition == "C" else "baseline"]
        verify_alignment(visit.folder, row.baseline)
    fold = training_fold(index, rows, config)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        update = spatial_update(roster, config, scratch)
    finally:
        torch.set_num_threads(previous)
    return {
        "status": "PASS",
        "source": receipt,
        "coverage": coverage,
        "independent_voxel_pairs": len(rows),
        "D1_validation_fold_excluded": fold,
        "spatial": update,
    }
