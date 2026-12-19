from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf
from pydicom import dcmread

from . import PROTOCOL, RELEASE
from .acquisition import prepare, read_stack
from .comparisons import Features, tabular_controls
from .contours import paired_unlabelled, studies
from .folds import fold_indices, load_roster
from .records import Candidate, Series, load_series, screen
from .sources import PublicPlane, inputs, objects_in_series, save_json, structure_record


def code_for(domain: str, value: str) -> str:
    return hashlib.sha256((domain + "\0" + value).encode()).hexdigest()


@dataclass(frozen=True)
class Visit:
    role: str
    ct: tuple[Series, ...] = field(repr=False)
    pet: tuple[Series, ...] = field(repr=False)
    clinical: Candidate | None = field(repr=False)

    def __post_init__(self) -> None:
        if not self.ct or not self.pet or self.role not in {"baseline", "future", "C"}:
            raise ValueError("Incomplete visit")
        if len({s.subject for s in self.ct + self.pet}) != 1:
            raise ValueError("Mixed participant identifiers")
        if any(s.channel != "CT" for s in self.ct) or any(s.channel != "PT" for s in self.pet):
            raise ValueError("Incorrect series modality")
        if self.role == "C":
            if min(s.frames for s in self.ct + self.pet) < 60:
                raise ValueError("Spatial series shorter than sixty instances")
            if (
                self.clinical is not None
                or len(self.ct) != 1
                or len(self.pet) != 1
                or self.options != 1
            ):
                raise ValueError("Spatial study requires one unlabelled same-study pair")
        else:
            if self.clinical is None or self.clinical.subject != self.ct[0].subject:
                raise ValueError("Unmatched clinical record")
            if self.role == "future" and not self.clinical.followup:
                raise ValueError("Ineligible follow-up")
            day = self.clinical.image_day if self.role == "baseline" else self.clinical.followup_day
            if any(s.day != day or s.frames < 40 for s in self.ct + self.pet):
                raise ValueError("Invalid ACRIN examination day or instance count")

    @property
    def person(self) -> str:
        domain = "C" if self.role == "C" else "D1"
        return code_for(domain, self.ct[0].subject)

    @property
    def options(self) -> int:
        return sum(a.study == b.study for a in self.ct for b in self.pet)

    def entry(self, name: str) -> dict[str, Any]:
        if self.role == "future":
            raise ValueError("A future scan cannot serve as baseline")
        row: dict[str, Any] = {
            "person": self.person,
            "source": code_for(self.role, self.ct[0].subject + "-source"),
            "baseline": name,
            "partition": "C" if self.clinical is None else "D1",
            "site": "unspecified",
        }
        if self.clinical is not None:
            x = self.clinical
            row.update(site=str(x.site), peak=x.baseline, outcome=x.later, reserve=x.reserve)
        return row


def visits(data: Path, config: DictConfig) -> list[Visit]:
    inputs(data, False, False)
    source = load_series(data, "acrin_nsclc_fdg_pet")
    _, cohort = screen(data, source)
    pool: dict[tuple[str, int, str], list[Series]] = defaultdict(list)
    for item in source:
        if item.day is not None and item.channel in {"CT", "PT"} and item.frames >= 40:
            pool[item.subject, item.day, item.channel].append(item)
    result = []
    for row in cohort:
        for role, day in (("baseline", row.image_day), ("future", row.followup_day)):
            if role == "future" and not row.followup:
                continue
            result.append(
                Visit(
                    role,
                    tuple(pool[row.subject, day, "CT"]),
                    tuple(pool[row.subject, day, "PT"]),
                    row,
                )
            )
    paired = paired_unlabelled(load_series(data, "nsclc_radiogenomics"), config.archive)
    for group in sorted(studies(paired).values(), key=lambda g: g[0].uid):
        result.append(Visit("C", (group[0],), (group[1],), None))
    if len({(v.role, v.person) for v in result}) != len(result):
        raise ValueError("More than one examination per participant and role")
    return result


def clinical_controls(rows: Sequence[Candidate], config: DictConfig) -> dict[str, Any]:
    if len({r.subject for r in rows}) != len(rows):
        raise ValueError("Duplicate D1 participant")
    strata = [(str(row.site), row.reserve is not None) for row in rows]
    groups = fold_indices(strata, config.reported.folds, config.engineering.seed)
    if sorted(i for group in groups for i in group) != list(range(len(rows))):
        raise ValueError("Fold coverage error")

    def design(indices: list[int]) -> Features:
        use = [rows[i] for i in indices]
        return Features(
            np.log([[s.baseline] for s in use]),
            None,
            np.log([s.later for s in use]),
            tuple(code_for("D1", s.subject) for s in use),
        )

    scores: dict[str, float] = defaultdict(float)
    support = []
    for k, valid in enumerate(groups):
        fit = [j for index, group in enumerate(groups) if k != index for j in group]
        result = tabular_controls(design(fit), design(valid), config.engineering.seed)
        if set(result) != {"M0-median", "M0-ridge"} or not np.isfinite(list(result.values())).all():
            raise ArithmeticError("Invalid clinical control evaluation")
        for label, value in result.items():
            scores[label] += value * len(valid)
        support.append(
            {
                "training": len(fit),
                "validation": len(valid),
                "measured_validation": sum(strata[i][1] for i in valid),
            }
        )
    return {
        "participants": len(rows),
        "folds": support,
        "pooled_log_peak_mae": {key: value / len(rows) for key, value in scores.items()},
    }


def census(index: Sequence[Visit], config: DictConfig) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for role in ("baseline", "future", "C"):
        choices = [v.options for v in index if v.role == role]
        report[role] = {
            "candidates": len(choices),
            "same_study_unique": choices.count(1),
            "multiple": sum(n > 1 for n in choices),
            "no_same_study": choices.count(0),
        }
    clinical = [v.clinical for v in index if v.role == "baseline" and v.clinical is not None]
    report["D1_clinical_only"] = clinical_controls(clinical, config)
    return report


def series_uid(folder: Path) -> str:
    file = next(folder.glob("*.dcm"), None)
    if file is None:
        raise ValueError("No DICOM planes for selected modality")
    header = dcmread(file, stop_before_pixels=True, specific_tags=["SeriesInstanceUID"])
    return str(header.SeriesInstanceUID)


@dataclass(frozen=True)
class Selection:
    visit: Visit
    folder: Path = field(repr=False)
    ct: Series = field(repr=False)
    pet: Series = field(repr=False)
    flags: tuple[bool, ...]
    factor: float | None

    def convert(self, path: Path, margin: float) -> None:
        annotations = self.folder / "regions.npz"
        registration = self.folder / "ct_to_pet.npy"
        mapping = np.load(registration, allow_pickle=False) if registration.exists() else None
        ct = read_stack(self.folder / "CT", "CT", expected=self.ct)
        pet = read_stack(
            self.folder / "PT",
            "PT",
            self.factor,
            expected=self.pet,
            use_header=self.factor is None,
            acrin_fdg=self.visit.role != "C",
        )
        prepare(
            ct,
            path,
            annotations if annotations.exists() else None,
            pet,
            mapping,
            margin,
            self.ct.study != self.pet.study,
        )


def choose(folder: Path, lookup: dict[str, Visit]) -> Selection:
    a, b = series_uid(folder / "CT"), series_uid(folder / "PT")
    visit = lookup.get(a)
    if visit is None or visit is not lookup.get(b):
        raise ValueError("Unknown, locked or unmatched participant or visit")
    pair = [(x, y) for x in visit.ct for y in visit.pet if x.uid == a and y.uid == b]
    if len(pair) != 1:
        raise ValueError("Invalid CT and PET pairing")
    ct, pet = pair[0]
    record = folder / "review.json"
    review = json.loads(record.read_text()) if record.exists() else {}
    if not isinstance(review, dict) or set(review) - {"selected", "registered", "suv_factor"}:
        raise ValueError("Only series review, calibration and registration can be supplied")
    if (visit.options != 1 or ct.study != pet.study) and review.get("selected") is not True:
        raise ValueError("Explicit series review required")
    if ct.study != pet.study and not (folder / "ct_to_pet.npy").is_file():
        raise ValueError("Same-day separate studies require a reviewed mapping")
    if "registered" in review and visit.role != "future":
        raise ValueError("Only follow-up has registration flags")
    flags = tuple(review.get("registered", [False] * 7))
    if len(flags) != 7 or any(type(value) is not bool for value in flags):
        raise ValueError("Expected seven registration decisions")
    factor = review.get("suv_factor")
    if factor is not None and (
        type(factor) not in (float, int) or not np.isfinite(factor) or factor <= 0
    ):
        raise ValueError("Invalid reviewed SUV factor")
    return Selection(visit, folder, ct, pet, flags, factor)


def selected_pairs(
    index: Sequence[Visit], images: Path, partial: bool
) -> dict[tuple[str, str], Selection]:
    lookup = {s.uid: v for v in index for s in v.ct + v.pet}
    if len(lookup) != sum(len(v.ct) + len(v.pet) for v in index):
        raise ValueError("Repeated source series")
    selected = {}
    for folder in sorted(images.iterdir()):
        if not folder.is_dir():
            continue
        item = choose(folder, lookup)
        key = (item.visit.person, item.visit.role)
        if key in selected:
            raise ValueError("Multiple selections for one visit")
        selected[key] = item
    if not selected or (not partial and len(selected) != len(index)):
        raise ValueError("Incomplete coverage. Subset review requires explicit opt-in")
    if any(role == "future" and (person, "baseline") not in selected for person, role in selected):
        raise ValueError("Follow-up without a selected baseline")
    return selected


def build_roster(
    index: Sequence[Visit], images: Path, output: Path, config: DictConfig, partial: bool
) -> dict[str, Any]:
    selected = selected_pairs(index, images, partial)
    if output.exists() or output.resolve().is_relative_to(RELEASE):
        raise ValueError("Choose a fresh private destination outside the distribution")
    output.parent.mkdir(exist_ok=True, parents=True)
    rows: list[dict[str, Any]] = []
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        for visit in index:
            if visit.role == "future" or (visit.person, visit.role) not in selected:
                continue
            item = selected[visit.person, visit.role]
            row = visit.entry(f"base-{len(rows)}.npz")
            item.convert(folder / row["baseline"], config.engineering.thoracic_margin_mm)
            future = selected.get((visit.person, "future"))
            if future is not None:
                name = f"later-{len(rows)}.npz"
                future.convert(folder / name, config.engineering.thoracic_margin_mm)
                row.update(future=name, registered=future.flags)
            rows.append(row)
        roster = folder / "roster.json"
        save_json(roster, rows)
        parsed = load_roster(roster)
        if len(parsed) != len(rows):
            raise ValueError("Inconsistent roster after serialization")
        summary = {
            "selected_visits": len(selected),
            "eligible_visits": len(index),
            "D1": sum(r.partition == "D1" for r in parsed),
            "C": sum(r.partition == "C" for r in parsed),
            "future": sum(r.future is not None for r in parsed),
            "registered_future": sum(any(r.registered) for r in parsed),
        }
        save_json(folder / "coverage.json", summary)
        folder.rename(output)
    return summary


def unique_pairs(index: Sequence[Visit], role: str) -> list[tuple[Series, Series]]:
    pairs = [
        (a, b)
        for v in index
        if v.role == role and v.options == 1
        for a in v.ct
        for b in v.pet
        if a.study == b.study
    ]
    return sorted(pairs, key=lambda pair: (pair[0].frames + pair[1].frames, pair[0].uid))


def fetch_sample(index: Sequence[Visit], images: Path) -> None:
    if images.resolve().is_relative_to(RELEASE):
        raise ValueError("Keep raw imaging data outside the distribution")
    sample = json.loads((RELEASE / "source_register.json").read_text())["spatial_sample"]
    urls = (RELEASE / "dataset_urls.txt").read_text().splitlines()
    jobs: list[tuple[PublicPlane, Path]] = []
    for spec in sample["series_groups"]:
        choices = unique_pairs(index, spec["role"])
        base = urls[spec["line"] - 1].split("?")[0]
        for rank in spec["ranks"]:
            folder = images / (spec["role"] + "-" + str(rank))
            for entry in choices[rank - 1]:
                target = folder / entry.channel
                if folder.is_symlink() or target.is_symlink():
                    raise ValueError("Unexpected link in sample collection")
                objects = objects_in_series(base, entry.object_prefix, entry.frames)
                jobs.extend((obj, target / Path(obj.address).name) for obj in objects)
    with ThreadPoolExecutor(max_workers=8) as workers:
        tasks = [workers.submit(obj.materialize, file) for obj, file in jobs]
        for task in tasks:
            task.result()
    if structure_record(images) != sample["files"]:
        raise ValueError("Downloaded planes differ from the verified sample")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Link reviewed CT and FDG series to screened development visits"
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--fetch-sample", action="store_true")
    args = parser.parse_args()
    if args.fetch_sample and (not args.allow_subset or args.images is None):
        parser.error("The spatial sample requires --images and --allow-subset")
    config = OmegaConf.load(PROTOCOL)
    if not isinstance(config, DictConfig):
        raise TypeError("Expected study parameters")
    index = visits(args.data, config)
    if args.images is None:
        if args.allow_subset or args.output.suffix != ".json":
            parser.error("Supply a JSON summary path for the clinical analysis")
        save_json(args.output, census(index, config))
    else:
        if args.fetch_sample:
            fetch_sample(index, args.images)
        build_roster(index, args.images, args.output, config, args.allow_subset)


if __name__ == "__main__":
    main()
