from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from openpyxl import load_workbook
from scipy.optimize import linprog
from scipy.stats import hypergeom

from .gas import Array
from .sources import digest, save_json


def independent_screen(
    root: Path, expected: dict[str, tuple[Any, ...]] | None = None
) -> dict[str, Any]:
    with duckdb.connect() as db:
        for table in ["A0", "I1", "Q2", "T1", "series"]:
            db.read_parquet(str(root / f"{table}.parquet")).create_view(table)
        db.execute("""
            create temp table dates as
            select PatientID as owner,cast(StudyDate as date) as day,
              count(*) filter (where Modality='PT') as pet,
              bool_or(Modality='PT' and instanceCount>=40) as adequate_pet,
              bool_or(Modality='CT' and instanceCount>=40) as adequate_ct
            from series where collection_id='acrin_nsclc_fdg_pet'
              and lower(source_DOI)='10.7937/tcia.2019.30ilqfcl'
            group by owner,day
        """)
        db.execute("""
            create temp table readings as
            select cn, source_batch,
              count(distinct q2e10d) filter(where q2e5=1) as nb,
              count(distinct q2e10d) filter(where q2e5=2) as nf,
              min(q2e10d) filter(where q2e5=1) as baseline,
              max(q2e10d) filter(where q2e5=2) as followup,
              median(q2e18) filter(where q2e5=1) as first_peak,
              median(q2e43) filter(where q2e5=2) as last_peak,
              last_peak / first_peak as ratio
            from Q2 where q2e10d is not null and
              ((q2e5=1 and q2e12=1 and q2e18>0) or (q2e5=2 and q2e12=3 and q2e43>0))
            group by cn,source_batch
        """)
        db.execute("""
            create temp table pairs as
            select d.owner, f.day - d.day as interval_days,
              count(*) as possibilities,
              bool_and(d.adequate_pet and d.adequate_ct) as eligible,
              bool_and(f.adequate_pet and f.adequate_ct) as eligible_future,
              min(d.day) - date '1960-01-01' as file_day
            from dates d join dates f on d.owner=f.owner
            where d.day<f.day and d.pet>0 and f.pet>0
            group by d.owner,interval_days
        """)
        db.execute("""
            create temp table screened as
            with eligibility as (
              select source_batch,cn,inst_no,i1e83,ratio,baseline,file_day,owner,first_peak,last_peak,interval_days,
                nb>0 and nf>0 as both_reads,
                nb=1 and nf=1 and baseline<t1e2d and t1e2d<=t1e3d
                  and t1e3d<followup as brackets,
                possibilities=1 as unique_scan,eligible,eligible_future,
                coalesce(i1e78=2 and i1e79d<t1e2d and i1e83>=10,false) as measured
              from A0 join I1 using(source_batch,cn)
                left join T1 using(source_batch,cn)
                left join readings using(source_batch,cn)
                left join pairs on owner=A0.dicom_patient_id and interval_days=followup-baseline
            )
            select *,brackets and unique_scan and eligible as imaged from eligibility
        """)
        counts = db.execute("""
            select count(*),count(*) filter(where both_reads),count(*) filter(where brackets),
              count(*) filter(where brackets and unique_scan),count(*) filter(where imaged),
              count(*) filter(where imaged and measured)
            from screened group by source_batch order by source_batch
        """).fetchall()
        db.execute(
            "create temp view first_set as select * from screened where source_batch=0 and imaged"
        )
        if expected is not None:
            actual = db.execute("""
                select owner, cast(inst_no as varchar), first_peak, last_peak,
                  case when measured then i1e83 end, date '1960-01-01'+cast(file_day as int),
                  date '1960-01-01'+cast(file_day+interval_days as int),eligible_future
                from first_set
            """).fetchall()
            if (
                len(actual) != len(expected)
                or {k: tuple(values) for k, *values in actual} != expected
            ):
                raise ValueError("Independent D1 labels or assigned acquisition days disagree")
        grid = db.execute("""
            select uptake,cut,
              count(*) filter(where measured and ratio<=uptake),
              count(*) filter(where measured and i1e83<cut),
              count(*) filter(where measured and ratio<=uptake and i1e83<cut),
              count(*) filter(where not measured and ratio<=uptake)
            from first_set cross join (values (0.40),(0.50),(0.60)) as x(uptake)
                cross join (values (70),(80),(90)) as y(cut)
            group by uptake,cut order by uptake,cut
        """).fetchall()
        dates = db.execute("""
            select count(*) filter(where measured and file_day<>baseline),
                count(*) filter(where measured and file_day+1<>baseline),
                count(*) filter(where eligible_future)
            from first_set
        """).fetchone()
        if dates is None:
            raise ValueError("No date comparisons")
        hist = db.execute("""
            select count(*),count(*) filter(where ratio<=0.5),count(*) filter(where i1e83<80)
            from first_set where measured group by inst_no
        """).fetchall()
    support = [hypergeom.support(n, a, b) for n, a, b in hist]
    return {
        "screen": [list(row) for row in counts],
        "dates": list(dates),
        "grid": [[float(c), d, a, b, j, h] for c, d, a, b, j, h in grid],
        "by_site": np.asarray(support).sum(0).tolist(),
    }


def solve_absolute(x: Array, y: Array) -> float:
    n = len(x)
    design = np.block([[x[:, None], -np.eye(n)], [-x[:, None], -np.eye(n)]])
    limits = np.r_[y, -y]
    solution = linprog(
        np.r_[0.0, np.ones(n)],
        A_ub=design,
        b_ub=limits,
        bounds=[(0.0, 1.0)] + [(0.0, None)] * n,
        method="highs",
    )
    if not solution.success:
        raise ArithmeticError("Absolute deviation program failed")
    tie = linprog(
        np.r_[1.0, np.zeros(n)],
        A_ub=design,
        b_ub=limits,
        A_eq=np.r_[0.0, np.ones(n)][None],
        b_eq=[solution.fun],
        bounds=[(0.0, 1.0)] + [(0.0, None)] * n,
        method="highs",
    )
    if not tie.success:
        raise ArithmeticError("Could not select leftmost optimum")
    return float(tie.x[0])


def independent_workbook(root: Path) -> dict[str, Any]:
    workbook = load_workbook(root / "s1.xlsx", read_only=True, data_only=True)
    try:
        source = workbook.worksheets[0].iter_rows(values_only=True)
        columns = list(next(source))
        fields = ["DLCO", "VA", "DLCO/VA"]
        visits = ["T0", "T1m", "T4m"]
        ix = [[columns.index(f"{visit}-{field}") for visit in visits] for field in fields]
        complete = []
        respiratory = []
        for row in source:
            baseline = [row[i] for i in ix[0]]
            if any(not isinstance(x, (int, float)) or x <= 0 for x in baseline):
                continue
            complete.append([[row[k] for k in indices] for indices in ix])
            respiratory.append(str(row[columns.index("COPD")]).strip().lower() == "y")
    finally:
        workbook.close()
    data = np.asarray(complete, dtype=float)
    changes = np.diff(data, axis=2).cumsum(axis=2) / data[:, :, :1] * 100
    predictions = []
    for i, subject in enumerate(changes):
        fitting = np.delete(changes, i, axis=0)
        slopes = np.array(
            [solve_absolute(pair[:, 0], pair[:, 1]) for pair in fitting.transpose(1, 0, 2)]
        )
        direct, volume, coefficient = subject[:, 0] * slopes
        reconstructed = volume + coefficient + volume * coefficient / 100
        predictions.append([0.0, subject[0, 0], direct, reconstructed])
    errors = abs(np.asarray(predictions) - changes[:, 0, 1, None])
    return {
        "all": errors.mean(0).tolist(),
        "copd": errors[np.array(respiratory)].mean(0).tolist(),
        "products": int(np.isclose(data[:, 0] / data[:, 1], data[:, 2], atol=1e-10, rtol=0).sum()),
    }


def tail_expectation(cells: Sequence[int], budget: int) -> float:
    joint, a_only, b_only, neither = cells
    n = sum(cells)
    left = n - budget
    total = 0
    for a in range(min(a_only + joint, left) + 1):
        for b in range(min(b_only + joint, left) + 1):
            upper = min(a, b, joint)
            lower = max(0, a - a_only, b - b_only, a + b - left)
            mass = 0
            for common in range(lower, upper + 1):
                mass += (
                    comb(joint, common)
                    * comb(a_only, a - common)
                    * comb(b_only, b - common)
                    * comb(neither, left - a - b + common)
                )
            if mass:
                low, high = hypergeom.support(left, a, b) if left else (0, 0)
                total += mass * (int(high) - int(low))
    return float(Fraction(100 * total, n * comb(n, left)))


def trace_checks(root: Path, summary: Path) -> dict[str, Any]:
    data = json.loads(summary.read_text())
    measured = independent_screen(root)
    primary = data["acrin"]
    calendar = primary["different_dates"]
    second = independent_workbook(root)
    exact = primary["policy"]["budget"]
    counts = primary["joint"]["cells"]
    recalculated = [tail_expectation(counts, row["k"]) for row in exact]
    checks = {
        "partition_denominators": measured["screen"] == primary["screening"],
        "timeline": measured["dates"]
        == [calendar["zero_based"], calendar["one_based"], primary["followup"]],
        "stratified_support": measured["by_site"] == primary["strata"]["site"]["counts"],
        "threshold_cells": measured["grid"]
        == [
            [r[k] for k in ("ratio_cut", "dlco_cut", "first", "second", "both", "h")]
            for r in primary["thresholds"]
        ],
        "sampling": np.allclose(
            recalculated, [row["uniform_pp"] for row in exact], rtol=0, atol=1e-12
        ),
        "transfer_identity": second["products"] == data["sbrt"]["all"]["n"] * 3,
    }
    for name in ("all", "copd"):
        checks[name + "_linear_program"] = np.allclose(
            second[name], data["sbrt"][name]["mae"], atol=1e-8, rtol=0
        )
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "source_summary": digest(summary),
        "tests": {k: "PASS" if v else "FAIL" for k, v in checks.items()},
        "lp_mae_pp": second,
        "expected_width_pp": recalculated,
        "relational_audit": measured,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check case selection, sample supports and DLCO fits independently"
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    save_json(args.result, trace_checks(args.root, args.summary))


if __name__ == "__main__":
    main()
