from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite, log
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .anatomy import Scan
from .volumes import Processor, VolumeSet, stack_scans


@dataclass(frozen=True)
class Study:
    partition: str
    person: str
    source: str
    site: str
    baseline: Path
    peak: float | None
    outcome: float | None
    reserve: float | None
    future: Path | None
    registered: tuple[bool, ...]

    def __post_init__(self) -> None:
        if (
            self.partition not in {"D1", "D2", "C"}
            or not self.person
            or not self.source
            or not self.site
        ):
            raise ValueError("Unrecognized data role or missing grouping fields")
        if self.partition == "C" and any(
            v is not None for v in (self.peak, self.outcome, self.reserve, self.future)
        ):
            raise ValueError("Unlabelled studies cannot carry clinical data")
        if self.partition == "D1" and (self.outcome is None or self.peak is None):
            raise ValueError("Missing central peak uptake")
        if any(
            v is not None and (not isfinite(v) or v <= 0)
            for v in (self.peak, self.outcome, self.reserve)
        ):
            raise ValueError("Invalid measurement")
        if self.reserve is not None and self.reserve < 10:
            raise ValueError("Unscreened DLCO")
        if len(self.registered) != 7 or not all(type(x) is bool for x in self.registered):
            raise ValueError("Require seven registration flags")
        if self.future is None and any(self.registered):
            raise ValueError("Registration requires a paired target")

    @property
    def stratum(self) -> tuple[str, bool]:
        return self.site, self.reserve is not None


def relative_file(folder: Path, reference: str) -> Path:
    member = Path(reference)
    path = (folder / member).resolve()
    if member.is_absolute() or not path.is_relative_to(folder.resolve()) or path.suffix != ".npz":
        raise ValueError("Expected a local relative image file")
    return path


def parse_study(raw: dict[str, Any], folder: Path) -> Study:
    future = relative_file(folder, raw["future"]) if raw.get("future") else None
    return Study(
        raw["partition"],
        raw["person"],
        raw["source"],
        raw["site"],
        relative_file(folder, raw["baseline"]),
        raw.get("peak"),
        raw.get("outcome"),
        raw.get("reserve"),
        future,
        tuple(raw.get("registered", [False] * 7)),
    )


def load_roster(path: Path) -> list[Study]:
    records = json.loads(path.read_text(encoding="utf8"))
    rows = []
    files: set[Path] = set()
    by_key: dict[tuple[str, str], Study] = {}
    for raw in records:
        if raw["partition"] == "D2":
            raw = {k: raw[k] for k in ("partition", "person", "source", "site", "baseline")}
        row = parse_study(raw, path.parent)
        domain = "C" if row.partition == "C" else "ACRIN"
        keys = [(domain + ":person", row.person), (domain + ":source", row.source)]
        previous = [by_key[k] for k in keys if k in by_key]
        if previous:
            if any(x != row for x in previous):
                raise ValueError("Conflicting duplicate study, participant or split")
            continue
        if row.baseline in files or row.future in files or row.baseline == row.future:
            raise ValueError("Reused observation across roles")
        files.add(row.baseline)
        if row.future is not None:
            files.add(row.future)
        for k in keys:
            by_key[k] = row
        rows.append(row)
    return rows


@dataclass(frozen=True)
class Split:
    training: tuple[Study, ...]
    validation: tuple[Study, ...]
    spatial_only: tuple[Study, ...]

    def __post_init__(self) -> None:
        if any(s.partition != "D1" for s in self.training + self.validation):
            raise ValueError("Only D1 is available for model development")
        if any(s.partition != "C" for s in self.spatial_only):
            raise ValueError("Unlabelled source required")
        for key in ("person", "source", "baseline"):
            left = {getattr(s, key) for s in self.training}
            right = {getattr(s, key) for s in self.validation}
            if (
                left & right
                or len(left) != len(self.training)
                or len(right) != len(self.validation)
            ):
                raise ValueError("Leakage across participants or sources")


def fold_indices(strata: Sequence[tuple[str, bool]], folds: int, seed: int) -> list[list[int]]:
    if not 2 <= folds <= len(strata):
        raise ValueError("Fewer D1 participants than folds")
    rng = np.random.default_rng(seed)
    freq = Counter(strata)
    eligible = list(range(len(strata)))
    rng.shuffle(eligible)
    eligible.sort(key=lambda r: freq[strata[r]], reverse=True)
    groups: list[list[int]] = [[] for _ in range(folds)]
    cells: list[Counter[tuple[str, bool]]] = [Counter() for _ in groups]
    sites: list[Counter[str]] = [Counter() for _ in groups]
    flags: list[Counter[bool]] = [Counter() for _ in groups]
    for row in eligible:
        site, measured = strata[row]

        def cost(index: int) -> float:
            return (
                4 * len(groups[index])
                + 2 * cells[index][strata[row]]
                + sites[index][site]
                + flags[index][measured]
            )

        chosen = min(rng.permutation(folds).tolist(), key=cost)
        groups[chosen].append(row)
        cells[chosen][strata[row]] += 1
        sites[chosen][site] += 1
        flags[chosen][measured] += 1
    return groups


def balanced_folds(rows: Sequence[Study], folds: int, seed: int) -> list[Split]:
    eligible = [r for r in rows if r.partition == "D1"]
    c = tuple(r for r in rows if r.partition == "C")
    selected = fold_indices([r.stratum for r in eligible], folds, seed)
    groups = [[eligible[i] for i in fold] for fold in selected]
    result = []
    for index, valid in enumerate(groups):
        train = tuple(study for j, fold in enumerate(groups) if j != index for study in fold)
        result.append(Split(train, tuple(valid), c))
    return result


def permute_reserve(rows: Sequence[Study], seed: int) -> list[Study]:
    if any(x.partition != "D1" for x in rows):
        raise ValueError("Label control is restricted to training rows")
    values = [r.reserve for r in rows if r.reserve is not None]
    rng = np.random.default_rng(seed)
    rng.shuffle(values)
    labels = iter(values)
    return [replace(r, reserve=next(labels)) if r.reserve is not None else r for r in rows]


def shuffle_future(rows: Sequence[Study], seed: int) -> list[Study]:
    if not rows or any(r.partition != "D1" or r.peak is None for r in rows):
        raise ValueError("Require D1 baseline values")
    cutoff = float(np.median([r.peak for r in rows]))
    strata: dict[tuple[str, bool], list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r.future is not None and r.peak is not None:
            strata[r.site, r.peak >= cutoff].append(i)
    result = list(rows)
    rng = np.random.default_rng(seed)
    for indices in strata.values():
        if len(indices) == 1:
            result[indices[0]] = replace(rows[indices[0]], registered=(False,) * 7)
            continue
        rng.shuffle(indices)
        for i, j in zip(indices, indices[1:] + indices[:1], strict=True):
            result[i] = replace(rows[i], future=rows[j].future, registered=rows[j].registered)
    return result


@dataclass(frozen=True)
class Batch:
    baseline: Scan
    followup: Scan | None
    registered: Tensor
    start: Tensor
    target: Tensor
    reserve: Tensor
    measured: Tensor
    scale: Tensor


def assemble(rows: Sequence[Study], process: Processor, stage: str, device: torch.device) -> Batch:
    if stage not in {"spatial", "temporal", "head", "validation"}:
        raise ValueError("Unknown task")
    allowed = {"D1", "C"} if stage == "spatial" else {"D1"}
    if any(row.partition not in allowed for row in rows):
        raise ValueError("Study outside authorized data role")
    if len({(row.partition, row.person) for row in rows}) != len(rows):
        raise ValueError("Batch contains multiple baselines from one participant")
    images = [process.read(row.baseline) for row in rows]
    if stage != "spatial" and not all(item.localized for item in images):
        raise ValueError("Unlocalized studies are limited to spatial learning")
    baseline = stack_scans(images).to(device)
    registered = torch.tensor([r.registered for r in rows], device=device)
    followup = None
    if stage == "temporal":
        targets: list[VolumeSet] = []
        for index, r in enumerate(rows):
            if r.future is None or not any(r.registered):
                base = images[index]
                targets.append(
                    VolumeSet(
                        torch.zeros_like(base.ct),
                        None,
                        torch.zeros_like(base.masks),
                        base.scale,
                        base.lateral,
                    )
                )
                registered[index] = False
            else:
                targets.append(process.read(r.future))
        followup = stack_scans(targets).to(device)

    def label(key: str, logarithm: bool) -> Tensor:
        values = []
        for row in rows:
            v = getattr(row, key) if stage in {"head", "validation"} else None
            values.append(float("nan") if v is None else (log(v) if logarithm else float(v)))
        return torch.tensor(values, device=device, dtype=torch.float32)

    d = label("reserve", False)
    scales = torch.tensor([x.scale for x in images], device=device)
    return Batch(
        baseline,
        followup,
        registered,
        label("peak", True),
        label("outcome", True),
        d,
        torch.isfinite(d),
        scales,
    )
