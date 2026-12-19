from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig
from openpyxl import load_workbook

from .gas import Array, StressBox
from .pairing import Event, describe
from .records import quartiles


def numeric(value: Any) -> float | None:
    if value is None or str(value).strip().lower() in {"", "na", "n/a", ".", "nd", "-"}:
        return None
    result = float(value)
    if not isfinite(result):
        raise ValueError("Invalid workbook value")
    return result


def decline(pre: float, post: float) -> bool:
    if min(pre, post) <= 0:
        raise ValueError("Expected two positive gas measurements")
    return Decimal(str(post)) <= Decimal("0.9") * Decimal(str(pre))


def surgical(path: Path) -> dict[str, Any]:
    workbook = load_workbook(path, data_only=True, read_only=True)
    pairs: list[Event] = []
    counts = []
    try:
        for tab in (1, 2):
            rows = workbook.worksheets[tab].iter_rows(min_row=2, values_only=True)
            header = next(rows)
            names = [re.sub(r"\s", "", str(header[j])).casefold() for j in (6, 14, 15, 16, 17)]
            if (
                names[0] != "dxap"
                or names[1] not in {"copd", "epoc"}
                or names[2:] != ["dlco", "dlcopostop", "localrecurrence"]
            ):
                raise ValueError("Surgical columns have changed")
            reasons: Counter[str] = Counter()
            for row in rows:
                if all(row[i] is None for i in (6, 14, 15, 16, 17)):
                    continue
                if not re.search(r"\bR0\b", str(row[6]), re.I):
                    reasons["resection"] += 1
                    continue
                if any(str(row[i]).strip() not in {"1", "0", "1.0", "0.0"} for i in (14, 17)):
                    reasons["missing_binary"] += 1
                    continue
                before, after = map(numeric, row[15:17])
                if before is None or after is None or min(before, after) <= 0:
                    reasons["missing_pair"] += 1
                    continue
                pairs.append((float(row[17]) == 1, decline(before, after)))
                reasons["kept"] += 1
            counts.append(dict(reasons))
    finally:
        workbook.close()
    return {"sheets": counts, "table": describe(pairs)}


def shrink(early: Array, late: Array) -> float:
    if (
        not early.size
        or early.ndim != 1
        or early.shape != late.shape
        or not np.isfinite([early, late]).all()
    ):
        raise ValueError("Invalid change vectors")
    samples = [(Fraction(float(x)), Fraction(float(y))) for x, y in zip(early, late, strict=True)]
    candidates = {Fraction(0), Fraction(1)}
    for x, y in samples:
        if x and 0 <= y / x <= 1:
            candidates.add(y / x)
    scores = [(sum(abs(y - x * v) for x, y in samples), v) for v in candidates]
    return float(min(scores)[1])


def leave_one_out(changes: Array) -> Array:
    n = len(changes)
    if n < 2 or changes.shape != (n, 2):
        raise ValueError("Expected month one and month four for at least two participants")
    estimates = np.empty(n)
    for index in range(n):
        development = changes[np.arange(n) != index]
        estimates[index] = changes[index, 0] * shrink(development[:, 0], development[:, 1])
    return estimates


def longitudinal_errors(values: Array) -> Array:
    if values.ndim != 3 or values.shape[1:] != (3, 3) or np.any(values <= 0):
        raise ValueError("Expected positive DLCO, VA and KCO at three visits")
    delta = 100 * (values[:, 1:] / values[:, :1] - 1)
    direct, volume, kco = (leave_one_out(delta[:, :, i]) for i in range(3))
    product = 100 * ((1 + volume / 100) * (1 + kco / 100) - 1)
    forecasts = np.stack((np.zeros_like(direct), delta[:, 0, 0], direct, product), axis=1)
    return np.abs(forecasts - delta[:, 1, 0, None])


def percentile(values: Array, draws: int, seed: int) -> list[float]:
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or draws < 1:
        raise ValueError("Invalid bootstrap contrast")
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, (draws, len(values)), replace=True)
    return [float(x) for x in np.percentile(samples.mean(axis=1), [2.5, 97.5])]


def compare(errors: Array, plan: DictConfig) -> dict[str, Any]:
    differences = []
    for i, j in ((2, 0), (2, 1), (3, 2)):
        delta = errors[:, i] - errors[:, j]
        differences.append(
            [float(delta.mean()), *percentile(delta, plan.bootstrap, plan.resample_seed)]
        )
    return {"n": len(errors), "mae": errors.mean(axis=0).tolist(), "differences": differences}


def compatibility(
    values: Array, copd: np.ndarray[Any, Any], bounds: Sequence[float]
) -> list[dict[str, Any]]:
    ratios = values[:, 1:, 0] / values[:, 0, None, 0]
    rows = []
    for eps in bounds:
        low, high = StressBox().limits(eps)
        inside = (low <= ratios) & (ratios <= high)
        rows.append(
            {
                "epsilon": eps,
                "limits": [low, high],
                "inside": [
                    int(inside[:, 0].sum()),
                    int(inside[:, 1].sum()),
                    int(inside[copd, 1].sum()),
                ],
            }
        )
    return rows


def radiation(path: Path, plan: DictConfig) -> dict[str, Any]:
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        table = book.worksheets[0].values
        header = [str(v).strip() for v in next(table)]
        fields = [f"{v}-{m}" for v in ("T0", "T1m", "T4m") for m in ("DLCO", "VA", "DLCO/VA")]
        ct = ["T0_Lung (50%) meanHU", "T4_Lung (50%) meanHU"]
        columns = ["ID", "Sex", "Age", "COPD", *fields, *ct]
        if any(header.count(x) != 1 for x in columns):
            raise ValueError("Ambiguous S1 column")
        rows = [
            {key: row[header.index(key)] for key in columns}
            for row in table
            if row[header.index("ID")] is not None
        ]
    finally:
        book.close()
    if len({r["ID"] for r in rows}) != len(rows):
        raise ValueError("Repeated S1 record")
    paired: list[Event] = []
    data = []
    ages = []
    flags = []
    men = 0
    for row in rows:
        record = np.asarray([numeric(row[k]) for k in fields], dtype=float).reshape(3, 3)
        start, end = (numeric(row[k]) for k in ct)
        if start is not None and end is not None and record[0, 0] > 0 and record[2, 0] > 0:
            paired.append((end > start, decline(record[0, 0], record[2, 0])))
        if not np.all(record[:, 0] > 0):
            continue
        if not np.all(record[:, 1:] > 0):
            raise ValueError("Cannot compare methods on different patients")
        row["COPD"] = str(row["COPD"]).strip().upper()
        row["Sex"] = str(row["Sex"]).strip().upper()
        if row["COPD"] not in ("Y", "N") or row["Sex"] not in ("M", "F"):
            raise ValueError("Invalid demographic category")
        data.append(record)
        men += int(row["Sex"] == "M")
        flags.append(row["COPD"] == "Y")
        ages.append(float(row["Age"]))
    values = np.asarray(data)
    copd = np.asarray(flags)
    identity = np.abs(values[:, :, 0] - values[:, :, 1] * values[:, :, 2])
    opposite = np.prod(values[:, 2, :2] - values[:, 0, :2], axis=1) < 0
    errors = longitudinal_errors(values)
    return {
        "total": len(rows),
        "ages": quartiles(ages),
        "men": men,
        "opposite": [int(opposite.sum()), int(opposite[copd].sum())],
        "identity_max": identity.max(axis=0).tolist(),
        "attenuation": describe(paired),
        "all": compare(errors, plan),
        "copd": compare(errors[copd], plan) if copd.any() else None,
        "envelope": compatibility(values, copd, plan.share_bounds),
    }
