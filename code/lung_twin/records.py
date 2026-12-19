from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from itertools import product
from pathlib import Path
from statistics import median
from typing import Any

import duckdb
import numpy as np
from omegaconf import DictConfig

from .pairing import Bounds, Event, by_stratum, catalogue, compare_checks, count, describe, margins

SOURCES = {
    "acrin_nsclc_fdg_pet": "10.7937/tcia.2019.30ilqfcl",
    "nsclc_radiogenomics": "10.7937/k9/tcia.2017.7hs46erv",
    "4d_lung": "10.7937/k9/tcia.2016.eln8ygle",
    "ct_vs_pet_ventilation_imaging": "10.7937/3ppx-7s22",
}


@dataclass(frozen=True)
class Series:
    subject: str
    study: str
    uid: str
    day: int | None
    channel: str
    frames: int
    description: str
    equipment: str
    object_prefix: str


def load_series(root: Path, collection: str) -> list[Series]:
    with duckdb.connect() as db:
        db.read_parquet(str(root / "series.parquet")).create_view("scans")
        rows = db.execute(
            """select PatientID,StudyInstanceUID,SeriesInstanceUID,StudyDate,
                Modality,instanceCount,SeriesDescription,ManufacturerModelName,crdc_series_uuid
                from scans where collection_id=? and lower(source_DOI)=?""",
            [collection, SOURCES[collection]],
        ).fetchall()
    owners: dict[str, str] = {}
    found: set[str] = set()
    entries = []
    for subject, study, uid, day, channel, frames, description, equipment, prefix in rows:
        if not all((subject, study, uid, channel)) or frames < 1:
            raise ValueError("Invalid manifest record")
        if owners.setdefault(study, subject) != subject or uid in found:
            raise ValueError("Ambiguous imaging ownership")
        found.add(uid)
        ordinal = date.fromisoformat(day).toordinal() if day else None
        entries.append(
            Series(
                subject,
                study,
                uid,
                ordinal,
                channel,
                frames,
                " ".join((description or "").split()),
                (equipment or "").strip(),
                prefix,
            )
        )
    if not entries:
        raise ValueError("Empty source selection")
    return entries


@dataclass(frozen=True)
class ImageDates:
    pet: dict[int, int]
    ct: dict[int, int]

    def match(self, days: int) -> int | None:
        options = [baseline for baseline in self.pet if baseline + days in self.pet]
        return options[0] if len(options) == 1 else None

    def adequate(self, day: int) -> bool:
        return min(self.pet.get(day, 0), self.ct.get(day, 0)) >= 40


def acquisition_dates(series: Iterable[Series]) -> dict[str, ImageDates]:
    scans: dict[str, ImageDates] = {}
    for entry in series:
        if entry.day is None or entry.channel not in {"CT", "PT"}:
            continue
        record = scans.setdefault(entry.subject, ImageDates({}, {}))
        index = record.ct if entry.channel == "CT" else record.pet
        index[entry.day] = max(index.get(entry.day, 0), entry.frames)
    return scans


def read_forms(root: Path) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    with duckdb.connect() as db:
        for name in ("A0", "Q2", "I1", "T1"):
            db.read_parquet(str(root / f"{name}.parquet")).create_view(name)
            bad = db.execute(
                f"""select count(*) from {name} where cn is null or source_batch not in (0,1)
                or source_batch is null or dicom_patient_id is null
                or cast(regexp_extract(dicom_patient_id,'^ACRIN-NSCLC-FDG-PET-([0-9]+)$',1) as bigint)<>cn"""
            ).fetchone()
            if bad is None or bad[0]:
                raise ValueError("Form and imaging keys are inconsistent")
            if name != "Q2":
                duplicates = db.execute(
                    f"select cn from {name} group by cn having count(*)>1"
                ).fetchall()
                if duplicates:
                    raise ValueError("Multiple forms per participant or split overlap")
            if name != "A0":
                orphan = db.execute(
                    f"select cn from {name} anti join A0 using(cn,source_batch) limit 1"
                ).fetchone()
                if orphan:
                    raise ValueError("Unregistered form or partition mismatch")
        intake = db.execute(
            """with registration as (select row_number() over() as position,* from A0)
            select source_batch,cn,r.dicom_patient_id,inst_no,entryage,a0e11,i1e6,i1e5,
                i1e78,i1e79d,i1e83,t1e2d,t1e3d from registration r
            join I1 using(cn,source_batch) left join T1 using(cn,source_batch)
            order by position"""
        ).fetchall()
        reads = db.execute("""select cn,q2e5,q2e10d,
             case when q2e5=1 then q2e18 else q2e43 end as uptake from Q2
             where q2e10d is not null and ((q2e5=1 and q2e12=1 and q2e18>0)
             or (q2e5=2 and q2e12=3 and q2e43>0))""").fetchall()
    return intake, reads


@dataclass(frozen=True)
class Candidate:
    site: int
    age: float
    sex: int
    stage: int
    performance: int
    delay: int
    baseline: float
    later: float
    offset: int
    lead: int | None
    reserve: float | None
    quality: str
    followup: bool
    subject: str = field(repr=False)
    image_day: int = field(repr=False)
    followup_day: int = field(repr=False)

    @property
    def ratio(self) -> float:
        return self.later / self.baseline

    def event(self, cut: float = 0.5, limit: float = 80) -> Event:
        if self.reserve is None:
            raise ValueError("Missing DLCO cannot supply a label")
        return self.ratio <= cut, self.reserve < limit


def quality(value: float | None, test: int | None, lead: int | None) -> str:
    if value is None:
        return "blank"
    if value <= 0:
        return "nonpositive"
    if value < 1:
        return "fractional"
    if value < 10:
        return "below_scale"
    if test != 2 or lead is None or lead <= 0:
        return "unconfirmed_pretherapy"
    return "usable"


def screen(
    root: Path, entries: Sequence[Series] | None = None
) -> tuple[list[list[int]], list[Candidate]]:
    scans = acquisition_dates(
        load_series(root, "acrin_nsclc_fdg_pet") if entries is None else entries
    )
    intake, readings = read_forms(root)
    peaks: dict[tuple[int, int], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for case, visit, day, value in readings:
        peaks[case, visit][day].append(value)
    flow = [[0] * 6 for _ in range(2)]
    candidates = []
    origin = date(1960, 1, 1).toordinal()
    for batch, case, key, site, age, sex, stage, status, test, day, d, start, end in intake:
        row = flow[batch]
        row[0] += 1
        early = peaks[case, 1]
        late = peaks[case, 2]
        if not early or not late:
            continue
        row[1] += 1
        if start is None or end is None or len(early) != 1 or len(late) != 1:
            continue
        t0, t1 = next(iter(early)), next(iter(late))
        if not t0 < start <= end < t1:
            continue
        row[2] += 1
        scan = scans.get(key)
        if scan is None:
            continue
        base = scan.match(t1 - t0)
        if base is None:
            continue
        row[3] += 1
        if not scan.adequate(base):
            continue
        row[4] += 1
        lead = start - day if day is not None else None
        reason = quality(d, test, lead)
        usable = reason == "usable"
        row[5] += int(usable)
        if batch == 0:
            candidates.append(
                Candidate(
                    site,
                    age,
                    sex,
                    stage,
                    status,
                    t1 - end,
                    median(early[t0]),
                    median(late[t1]),
                    base - origin - t0,
                    lead,
                    d if usable else None,
                    reason,
                    scan.adequate(base + t1 - t0),
                    key,
                    base,
                    base + t1 - t0,
                )
            )
    return flow, candidates


def quartiles(values: Iterable[float]) -> list[float]:
    sample = np.array(list(values), dtype=float)
    if not sample.size or not np.isfinite(sample).all():
        raise ValueError("Expected finite measurements")
    return [float(v) for v in np.percentile(sample, [25, 50, 75])]


def profile(group: Sequence[Candidate]) -> dict[str, Any]:
    if not group:
        return {"n": 0}
    frequencies = Counter(row.stage for row in group)
    stages = [frequencies.pop(code, 0) for code in (1, 2, 3)]
    responders = sum(row.ratio <= 0.5 for row in group)
    return {
        "n": len(group),
        "institutions": len({row.site for row in group}),
        "age": quartiles(row.age for row in group),
        "male": sum(row.sex == 1 for row in group),
        "stage": [*stages, sum(frequencies.values())],
        "performance": dict(Counter(row.performance for row in group)),
        "elapsed": quartiles(row.delay for row in group),
        "ratio": quartiles(row.ratio for row in group),
        "responders": responders,
        "response_percent": 100 * responders / len(group),
    }


def sensitivity(rows: Sequence[Candidate], cut: float, limit: float) -> dict[str, Any]:
    events = [r.event(cut, limit) for r in rows if r.reserve is not None]
    missing = [r for r in rows if r.reserve is None]
    h = sum(r.ratio <= cut for r in missing)
    table = count(events)
    residual = margins(table).bounds
    linked = Bounds(table[0], table[0]).extend(len(missing), h)
    hidden = residual.extend(len(missing), h)
    return {
        "ratio_cut": cut,
        "dlco_cut": limit,
        **describe(events),
        "h": h,
        "linked": linked.fractions(len(rows)),
        "hidden": hidden.fractions(len(rows)),
        "missing_fraction": h / hidden.width if hidden.width else None,
    }


def primary(root: Path, plan: DictConfig) -> dict[str, Any]:
    flow, rows = screen(root)
    complete = [r for r in rows if r.reserve is not None]
    missing = [r for r in rows if r.reserve is None]
    a = {r.site for r in complete}
    b = {r.site for r in missing}
    events = [r.event() for r in complete]
    strata = {
        key: by_stratum([getattr(r, key) for r in complete], events)
        for key in ("site", "sex", "stage", "performance")
    }
    strata["pooled"] = by_stratum([r.site for r in complete], events, 5)
    window = [r.event() for r in complete if 84 <= r.delay <= 112]
    seeds = range(plan.order_seeds[0], plan.order_seeds[1] + 1)
    return {
        "screening": flow,
        "followup": sum(r.followup for r in rows),
        "demographics": [profile(x) for x in (rows, complete, missing)],
        "site_types": [len(a - b), len(b - a), len(a & b)],
        "unusable": dict(Counter(r.quality for r in missing)),
        "different_dates": {
            "zero_based": sum(r.offset != 0 for r in complete),
            "one_based": sum(r.offset + 1 != 0 for r in complete),
        },
        "reserve": quartiles(r.reserve for r in complete if r.reserve is not None),
        "lead": quartiles(r.lead for r in complete if r.lead is not None),
        "delay_range": [min(r.delay for r in complete), max(r.delay for r in complete)],
        "uptake": [median(r.baseline for r in complete), median(r.later for r in complete)],
        "joint": catalogue(events),
        "strata": strata,
        "window": describe(window),
        "policy": compare_checks(events, plan.check_budgets, seeds),
        "thresholds": [
            sensitivity(rows, x, y) for x, y in product(plan.ratio_grid, plan.dlco_grid)
        ],
    }
