from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from typing import Any

from . import RELEASE
from .sources import digest, save_json

Row = dict[str, Any]


def population(record: Row) -> list[float]:
    return [
        record["n"],
        record["institutions"],
        *record["age"],
        record["male"],
        *record["stage"],
        *[record["performance"][str(i)] for i in (0, 1)],
        *record["elapsed"],
        *record["ratio"],
        record["responders"],
        record["response_percent"],
    ]


def paired(record: Row, limits: Row | None = None) -> list[float]:
    if limits is None:
        limits = record["unlinked"]
    return [
        record["n"],
        record["first"],
        record["second"],
        record["both"],
        *limits["counts"],
        limits["width_pp"],
    ]


def cutoff(record: Row) -> list[float]:
    return [
        record["ratio_cut"],
        record["dlco_cut"],
        record["first"],
        record["second"],
        record["both"],
        *record["unlinked"]["counts"],
        record["h"],
        *record["linked"]["counts"],
    ]


def forecast(record: Row) -> list[float]:
    differences = [term for comparison in record["differences"] for term in comparison]
    return [record["n"], *record["mae"], *differences]


def tables(data: Row) -> Row:
    a = data["acrin"]
    s = data["sbrt"]
    i = data["images"]
    screen = a["screening"]
    total = [sum(values) for values in zip(*screen, strict=True)]
    result: Row = {}
    result["T1"] = [
        screen[0][-2],
        a["followup"],
        screen[1][-2],
        i["unlabelled"]["studies"],
        i["weekly"]["people"],
        i["weekly"]["studies"],
        i["tracer"]["people"],
        i["tracer"]["series"],
        i["cone"]["people"],
        i["cone"]["days"],
    ]
    result["T4"] = [*screen, total]
    result["T5"] = [population(group) for group in a["demographics"]]
    result["T6"] = [
        paired(a["joint"]),
        paired(a["joint"], a["strata"]["site"]),
        paired(a["joint"], a["strata"]["pooled"]),
        paired(a["window"]),
        paired(s["attenuation"]),
        paired(data["surgery"]["table"]),
    ]
    result["T7"] = [
        [b["k"], b["maximum"], b["targeted_pp"], b["uniform_pp"], b["orders_pp"]]
        for b in a["policy"]["budget"]
    ]
    result["T8"] = [cutoff(row) for row in a["thresholds"]]
    result["T9"] = [forecast(s[key]) for key in ("all", "copd")]
    result["T10"] = [[r["epsilon"], *r["limits"], *r["inside"]] for r in s["envelope"]]
    result["T11"] = [
        [i[label][field] for field in ("people", "studies", "series")]
        for label in ("unlabelled", "weekly", "structures", "cone", "tracer")
    ]
    return result


def text_results(data: Row) -> Row:
    a = data["acrin"]
    s = data["sbrt"]
    images = data["images"]
    primary = next(r for r in a["thresholds"] if r["ratio_cut"] == 0.5 and r["dlco_cut"] == 80)
    cases = a["joint"]
    cells = cases["cells"]
    n = cases["n"]
    details: Row = {}
    details["S3.1"] = [
        a["different_dates"]["zero_based"],
        *a["site_types"],
        *[a["unusable"][key] for key in ("blank", "nonpositive", "fractional")],
        *a["lead"],
        *a["reserve"],
        *a["delay_range"],
        *a["uptake"],
        a["demographics"][1]["ratio"][1],
    ]
    details["S3.2"] = [
        100 * cells[0] / n,
        *[100 * x for x in cases["clopper_pearson"]],
        100 * cells[0] / cases["first"],
        100 * cells[2] / (n - cases["first"]),
        *cases["unlinked"]["percent"],
        len(cases["tables"]),
        100 * cases["random_count"] / n,
        a["strata"]["site"]["singletons"],
        *[v for key in ("stage", "sex", "performance") for v in a["strata"][key]["counts"]],
    ]
    policy = a["policy"]
    details["S3.3"] = [
        policy["verified"],
        policy["low_in_verified"],
        policy["identified"],
        data["game"]["states"],
        data["game"]["disagreements"],
    ]
    details["S3.4"] = [
        *primary["hidden"]["counts"],
        *primary["linked"]["counts"],
        *primary["linked"]["percent"],
        primary["linked"]["width_pp"],
        100 * primary["missing_fraction"],
        a["demographics"][2]["n"] - primary["h"],
        len(cases["tables"]) - 1,
        primary["h"],
    ]
    details["S3.5"] = [
        s["total"],
        s["all"]["n"],
        s["men"],
        s["copd"]["n"],
        *s["ages"],
        *s["opposite"],
    ]
    details["S3.6"] = [
        images[key]
        for key in ("tumor", "phase_discrepancies", "subjects_excluded", "gap_only", "passed")
    ] + [images["cone"]["days"]]
    details["A.3"] = cells
    return details


def positions(expected: Any, actual: Any, key: str) -> Iterable[Row]:
    if isinstance(expected, list):
        if not isinstance(actual, (list, tuple)) or len(expected) != len(actual):
            raise ValueError("The result layout changed at " + key)
        for index, (target, observed) in enumerate(zip(expected, actual, strict=True)):
            yield from positions(target, observed, f"{key}[{index}]")
        return
    tolerance = Decimal(0)
    if isinstance(expected, Decimal):
        tolerance = Decimal(5).scaleb(int(expected.as_tuple().exponent) - 1)
    value = Decimal(str(actual))
    difference = value - Decimal(expected)
    matched = abs(difference) <= tolerance
    yield {
        "position": key,
        "target": str(expected),
        "observed": actual,
        "tolerance": float(tolerance),
        "difference": float(difference),
        "status": "PASS" if matched else "FAIL",
    }


def compare(summary: Path, article: Path) -> Row:
    data = json.loads(summary.read_text())
    targets = json.loads(article.read_text(), parse_float=Decimal)
    targets.pop("scope")
    calculations = {**tables(data), **text_results(data)}
    if set(calculations) != set(targets):
        raise ValueError("Unmatched result groups")
    sections = {}
    all_failures = []
    total = 0
    for key, expected in targets.items():
        checks = list(positions(expected, calculations[key], key))
        bad = [item for item in checks if item["status"] == "FAIL"]
        sections[key] = {
            "status": "FAIL" if bad else "PASS",
            "checked": len(checks),
            "failures": len(bad),
        }
        total += len(checks)
        all_failures.extend(bad)
    return {
        "status": "FAIL" if all_failures else "PASS",
        "checked": total,
        "matched": total - len(all_failures),
        "summary_sha256": digest(summary),
        "targets_sha256": digest(article),
        "rule": "Exact counts and half the last printed decimal unit. Indices start at zero.",
        "T9_order": "Rows are all and COPD. Columns are n, four MAEs and three triples of difference, lower and upper for direct minus baseline, direct minus carry and components minus direct.",
        "sections": sections,
        "discrepancies": all_failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit printed counts and reported decimal precision"
    )
    parser.add_argument("observations", type=Path)
    parser.add_argument("differences", type=Path)
    args = parser.parse_args()
    output = compare(args.observations, RELEASE / "code" / "published.json")
    save_json(args.differences, output)


if __name__ == "__main__":
    main()
