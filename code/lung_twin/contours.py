from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig
from pydicom import dcmread
from pydicom.dataset import Dataset

from .records import Series, load_series


def inventory(selection: Iterable[Series]) -> dict[str, int]:
    items = list(selection)
    keys = {x.uid for x in items}
    if len(keys) != len(items):
        raise ValueError("Repeated selection")
    return {
        "people": len({x.subject for x in items}),
        "studies": len({x.study for x in items}),
        "series": len(keys),
    }


def phase(label: str) -> int | None:
    tokens = re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%", label)
    if len(tokens) != 1:
        return None
    value = float(tokens[0])
    return int(value) if value in (0, 50) else None


def studies(series: Iterable[Series]) -> dict[str, list[Series]]:
    grouped: dict[str, list[Series]] = defaultdict(list)
    for item in series:
        grouped[item.study].append(item)
    return grouped


def two_phase(series: Iterable[Series]) -> list[list[Series]]:
    return [
        rows
        for rows in studies(series).values()
        if {phase(r.description) for r in rows} == {0, 50} and len(rows) == 2
    ]


def paired_unlabelled(entries: Sequence[Series], rules: DictConfig) -> list[Series]:
    result = []
    for group in studies(entries).values():
        eligible = [r for r in group if r.frames >= 60]
        ct = [r for r in eligible if r.channel == "CT" and r.description in rules.ct]
        pet = [r for r in eligible if r.channel == "PT" and r.description in rules.pet]
        if len(ct) == 1 and len(pet) == 1:
            result.extend([ct[0], pet[0]])
    return result


def repeat_days(entries: Sequence[Series], model: str) -> dict[str, int]:
    groups: dict[tuple[str, int], list[Series]] = defaultdict(list)
    for scan in entries:
        if scan.channel != "CT" or scan.equipment != model or scan.day is None:
            continue
        if phase(scan.description) is not None:
            groups[scan.subject, scan.day].append(scan)
    repeats = [two_phase(g) for g in groups.values()]
    valid = [g for g in repeats if len(g) >= 2]
    return {**inventory(item for day in valid for pair in day for item in pair), "days": len(valid)}


def plans(entries: Sequence[Series]) -> list[Series]:
    source = [r for r in entries if r.channel == "RTSTRUCT" and r.equipment == "Pinnacle3"]
    visits = Counter(g[0].subject for g in studies(source).values())
    return [r for r in source if visits[r.subject] >= 3 and phase(r.description) is not None]


def referenced_ct(data: Dataset, lookup: dict[str, Series], structure: Series) -> Series:
    if (str(data.PatientID), str(data.StudyInstanceUID), str(data.Modality)) != (
        structure.subject,
        structure.study,
        "RTSTRUCT",
    ):
        raise ValueError("Structure ownership differs from manifest")
    references = {
        str(r.SeriesInstanceUID)
        for frame in data.ReferencedFrameOfReferenceSequence
        for study in frame.RTReferencedStudySequence
        for r in study.RTReferencedSeriesSequence
    }
    if len(references) != 1:
        raise ValueError("Expected one CT reference")
    target = lookup[references.pop()]
    if (
        target.channel != "CT"
        or target.subject != structure.subject
        or target.study != structure.study
    ):
        raise ValueError("CT reference outside planning study")
    return target


def planes(roi: Dataset) -> set[float]:
    heights = set()
    for polygon in roi.get("ContourSequence", []):
        points = np.asarray(polygon.ContourData, dtype=float).reshape(-1, 3)
        if (
            not len(points)
            or len(points) != int(polygon.NumberOfContourPoints)
            or not np.isfinite(points).all()
        ):
            raise ValueError("Incomplete contour")
        if np.ptp(points[:, 2]) > 0.001:
            raise ValueError("Contour is not axial")
        heights.add(round(float(np.mean(points[:, 2])), 5))
    return heights


@dataclass(frozen=True)
class Review:
    plan: Series
    ct: Series
    present: bool
    concordant: bool
    gap: float

    @property
    def passed(self) -> bool:
        return self.present and self.concordant and self.gap <= 3.1


def trace(data: Dataset, plan: Series, ct: Series) -> Review:
    names = {
        int(item.ROINumber): str(item.ROIName).lower().replace(" ", "")
        for item in data.StructureSetROISequence
    }
    if len(names) != len(data.StructureSetROISequence):
        raise ValueError("Repeated ROI in structure")
    largest = 0.0
    labels: set[int | None] = set()
    for region in data.ROIContourSequence:
        name = names[int(region.ReferencedROINumber)]
        if "tumor" not in name:
            continue
        heights = planes(region)
        if not heights:
            continue
        if len(heights) > 1:
            largest = max(largest, float(np.max(np.diff(sorted(heights)))))
        tag = re.search(r"_c(\d+)$", name)
        labels.add(int(tag[1]) if tag else None)
    correct = labels == {phase(ct.description)} == {phase(plan.description)} and None not in labels
    return Review(plan, ct, bool(labels), correct, largest)


def structure_reviews(folder: Path, entries: list[Series]) -> list[Review]:
    expected = {r.uid: r for r in plans(entries)}
    lookup = {r.uid: r for r in entries}
    reviews = []
    for path in folder.rglob("*.dcm"):
        ds = dcmread(path, stop_before_pixels=True)
        uid = str(ds.SeriesInstanceUID)
        if uid not in expected:
            raise ValueError("Repeated or unselected structure file")
        row = expected.pop(uid)
        ct = referenced_ct(ds, lookup, row)
        reviews.append(trace(ds, row, ct))
    if expected:
        raise ValueError("Incomplete RT structure selection")
    return reviews


def weekly_pairs(reviews: Sequence[Review]) -> dict[tuple[str, str], tuple[str, int, bool]]:
    excluded = {r.plan.subject for r in reviews if not r.concordant}
    complete = two_phase(r.plan for r in reviews if r.plan.subject not in excluded)
    totals = Counter(g[0].subject for g in complete)
    permitted = {g[0].study for g in complete if totals[g[0].subject] >= 3}
    pairs: dict[tuple[str, str], tuple[str, int, bool]] = {}
    seen = set()
    lookup = {r.plan.uid: r for r in reviews}
    for group in complete:
        if group[0].study not in permitted:
            continue
        by_phase = {phase(g.description): lookup[g.uid] for g in group}
        start, end = by_phase[0], by_phase[50]
        day = start.ct.day
        person = start.ct.subject
        if day is None or any(
            r.ct.day != day
            or r.plan.day != day
            or r.ct.subject != person
            or r.ct.study != start.ct.study
            for r in (start, end)
        ):
            raise ValueError("Unmatched respiratory acquisition")
        key = start.ct.uid, end.ct.uid
        if key in pairs or (person, day) in seen:
            raise ValueError("Nonunique weekly imaging visit")
        seen.add((person, day))
        pairs[key] = person, day, not (start.passed and end.passed)
    return pairs


def audit_structures(folder: Path, entries: list[Series]) -> dict[str, Any]:
    reviews = structure_reviews(folder, entries)
    paired = weekly_pairs(reviews)
    selected = {uid for pair in paired for uid in pair}
    repeated = inventory(item for r in reviews if r.ct.uid in selected for item in (r.plan, r.ct))
    return {
        "structures": inventory(r.plan for r in reviews),
        "tumor": sum(r.present for r in reviews),
        "phase_discrepancies": sum(not r.concordant for r in reviews),
        "subjects_excluded": len({r.plan.subject for r in reviews if not r.concordant}),
        "gap_only": sum(r.concordant and r.gap > 3.1 for r in reviews),
        "passed": sum(r.passed for r in reviews),
        "weekly": repeated,
    }


def image_audit(root: Path, rules: DictConfig) -> dict[str, Any]:
    lung = load_series(root, "4d_lung")
    tracer = load_series(root, "ct_vs_pet_ventilation_imaging")
    c = load_series(root, "nsclc_radiogenomics")
    contrast = [
        r
        for r in tracer
        if r.channel == "PT"
        or (r.channel == "CT" and r.description.startswith(("RespLow", "CT Lung")))
    ]
    return {
        "unlabelled": inventory(paired_unlabelled(c, rules)),
        "tracer": inventory(contrast),
        "cone": repeat_days(lung, rules.cone),
        **audit_structures(root / "rt", lung),
    }
