from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np

from .gas import Array, fixed_marginals
from .scores import aligned, h1, holm
from .sources import save_json


def outcome_table(
    records: Sequence[dict[str, Any]], partition: str, columns: Sequence[str]
) -> dict[str, Array]:
    if not records or len(columns) != len(set(columns)):
        raise ValueError("Expected named endpoint comparisons")
    patients = set()
    values: dict[str, list[float]] = {name: [] for name in columns}
    for record in records:
        if record["partition"] != partition:
            raise ValueError("Outcome belongs to a different data role")
        if record["person"] in patients:
            raise ValueError("Use one matched observation per participant")
        patients.add(record["person"])
        for name in columns:
            values[name].append(float(record[name]))
    output = {key: np.asarray(data) for key, data in values.items()}
    aligned(*output.values())
    return output


def locked_primary(records: Sequence[dict[str, Any]], seed: int, draws: int) -> dict[str, Any]:
    names = ["log_peak", "full", "m5", "permuted"]
    data = outcome_table(records, "D2", names)
    if any(not r.get("frozen") for r in records):
        raise ValueError("Development must be closed before the locked comparison")
    if any(len({r["seed"], r["m5_seed"], r["permuted_seed"]}) != 1 for r in records):
        raise ValueError("Control initialization differs")
    if len({r["protocol"] for r in records}) != 1:
        raise ValueError("Mixed development protocols")
    result = h1(data["log_peak"], data["full"], data["m5"], data["permuted"], seed, draws)
    result["availability"] = sum(r["measured"] is True for r in records)
    return result


def temporal_evidence(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    names = ["log_peak", "registered", "shuffled", "static", "real_retrieval", "shuffled_retrieval"]
    values = outcome_table(records, "D1", names)
    if any(r["fold"] != r["held_out"] or r["steps"] != r["control_steps"] for r in records):
        raise ValueError("Temporal evidence requires matched held-out folds and budgets")
    true = values["log_peak"]
    loss = {
        key: float(np.mean(np.abs(values[key] - true)))
        for key in ("registered", "shuffled", "static")
    }
    retrieval = float(np.mean(values["real_retrieval"] - values["shuffled_retrieval"]))
    return {
        "mae": loss,
        "retrieval_difference": retrieval,
        "criterion": loss["registered"] < min(loss["shuffled"], loss["static"]) and retrieval > 0,
    }


def participant_differences(
    records: Sequence[dict[str, Any]], comparisons: Sequence[tuple[str, str]]
) -> dict[str, Array]:
    seen = set()
    differences: dict[str, dict[str, list[float]]] = {}
    for record in records:
        key = (record["person"], record["week"])
        if key in seen or record["week"] != record["comparison_week"]:
            raise ValueError("Unmatched or duplicated targets")
        seen.add(key)
        for first, other in comparisons:
            delta = float(record[first]) - float(record[other])
            if not np.isfinite(delta):
                raise ValueError("Invalid paired score")
            differences.setdefault(first, {}).setdefault(key[0], []).append(delta)
    if len({person for person, week in seen}) < 2:
        raise ValueError("Insufficient distinct participants")
    return {
        metric: np.array([np.mean(g) for g in groups.values()])
        for metric, groups in differences.items()
    }


def coupling_evidence(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    names = [("energy", "uncoupled_energy"), ("ventilation_mae", "uncoupled_ventilation_mae")]
    paired = participant_differences(records, names)
    delta = float(paired["energy"].mean())
    ventilation = float(paired["ventilation_mae"].mean())
    return {
        "energy_difference": delta,
        "ventilation_difference": ventilation,
        "criterion": delta < 0 and ventilation <= 0,
    }


def update_evidence(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    names = [("error", "no_update_error"), ("interval", "no_update_interval")]
    comparison = participant_differences(records, names)
    improvements = {}
    for endpoint, values in comparison.items():
        omitted = (values.sum() - values) / (len(values) - 1)
        improvements[endpoint] = {
            "mean": float(np.mean(values)),
            "maximum_leave_one_out": float(omitted.max()),
        }
    return {
        "differences": improvements,
        "criterion": all(
            x["mean"] < 0 and x["maximum_leave_one_out"] < 0 for x in improvements.values()
        ),
    }


def coupling_coverage(matrix: Array, seed: int) -> dict[str, Any]:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not 1 <= len(matrix) <= 9:
        raise ValueError("Exhaustive coverage requires a small square test matrix")
    n = len(matrix)
    limits = fixed_marginals(matrix, seed)
    rng = np.random.default_rng(seed)
    permuted = matrix[rng.permutation(n)][:, rng.permutation(n)]
    changed = fixed_marginals(permuted, seed)
    deviation = max(abs(limits[k] - changed[k]) for k in ("min", "max"))
    values = [float(matrix[np.arange(n), list(p)].mean()) for p in permutations(range(n))]
    covered = sum(limits["min"] - 1e-10 <= v <= limits["max"] + 1e-10 for v in values)
    return {
        **limits,
        "coverage": covered / len(values),
        "constructions": len(values),
        "permutation_error": deviation,
        "criterion": covered == len(values) and deviation < 1e-10,
    }


def secondary_family(raw: Mapping[str, float]) -> dict[str, float]:
    hypotheses = ["H2", "H3", "H4", "H5"]
    if set(raw) != set(hypotheses):
        raise ValueError("Incomplete secondary family")
    corrected = holm(np.asarray([raw[h] for h in hypotheses], dtype=float))
    return {h: float(p) for h, p in zip(hypotheses, corrected, strict=True)}


def evaluate(data: dict[str, Any], seed: int) -> dict[str, Any]:
    result = {}
    for key, rows in data.items():
        if key == "H1":
            value = locked_primary(rows, seed, 10000)
        elif key == "H2":
            value = temporal_evidence(rows)
        elif key == "H3":
            value = coupling_evidence(rows)
        elif key == "H4":
            value = update_evidence(rows)
        elif key == "H5":
            value = coupling_coverage(np.asarray(rows, dtype=float), seed)
        elif key == "secondary":
            value = secondary_family(rows)
        else:
            raise ValueError("Unknown validation question")
        result[key] = value
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute aggregate endpoints from matched evaluation records"
    )
    parser.add_argument("scores", type=Path)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("--seed", type=int, default=7421)
    args = parser.parse_args()
    data = json.loads(args.scores.read_text(encoding="utf8"))
    save_json(args.aggregate, evaluate(data, args.seed))


if __name__ == "__main__":
    main()
