from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .comparisons import (
    ContinuousRecurrent,
    compare_updates,
    individual_features,
    local_linear,
    simple_history,
    wrong_airway,
)
from .contours import structure_reviews, weekly_pairs
from .endpoints import coupling_evidence, update_evidence
from .folds import relative_file
from .gas import Array
from .records import load_series
from .respiratory import from_visits
from .scores import patient_equal
from .sources import inputs, save_json
from .training import set_seed
from .weekly import Gaussian, Physiology, Trajectory, fit_dynamics, physical


@dataclass(frozen=True)
class Baseline:
    trajectory: Trajectory
    image: Array
    phase: Array

    def __post_init__(self) -> None:
        for vector in (self.image, self.phase):
            if vector.ndim != 1 or not len(vector) or not np.isfinite(vector).all():
                raise ValueError("Require finite baseline-only feature vectors")


def baseline_from_paths(paths: Sequence[Path], days: Sequence[int] | None = None) -> Baseline:
    track = from_visits(paths, torch.empty(0, dtype=torch.float64), days)
    with np.load(paths[0], allow_pickle=False) as data:
        ct = np.asarray(data["ct_features"], dtype=float)
        phase = np.asarray(data["phase_features"], dtype=float)
    return Baseline(track, ct, phase)


def link_phases(
    folder: Path, index: dict[tuple[str, str], tuple[str, int, bool]]
) -> list[list[tuple[int, Path]]]:
    remaining = dict(index)
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for file in sorted(folder.glob("*.npz")):
        if file.is_symlink():
            raise ValueError("Unexpected visit link")
        with np.load(file, allow_pickle=False) as data:
            phases = str(data["ct_0_uid"].item()), str(data["ct_50_uid"].item())
            if phases not in remaining:
                raise ValueError("Unrecognized, reversed or duplicated respiratory pair")
            person, day, gap = remaining.pop(phases)
            if gap and ("gap_reviewed" not in data or data["gap_reviewed"].item() is not True):
                raise ValueError("Review flagged contour gap before weekly fitting")
            if "day" in data:
                raise ValueError("Indexed timing is derived from the referenced CT pair")
            groups[person].append((day, file))
    if remaining or not groups:
        raise ValueError("The complete reviewed 4D-Lung cohort is required")
    return [sorted(groups[person]) for person in sorted(groups)]


def indexed_cohort(folder: Path, root: Path) -> list[Baseline]:
    inputs(root, False, True)
    reviewed = structure_reviews(root / "rt", load_series(root, "4d_lung"))
    groups = link_phases(folder, weekly_pairs(reviewed))
    records = []
    for visits in groups:
        days, paths = zip(*visits, strict=True)
        records.append(baseline_from_paths(paths, days))
    return records


def cohort(manifest: Path) -> list[Baseline]:
    rows = json.loads(manifest.read_text())
    people = set()
    records = []
    seen: set[Path] = set()
    for row in rows:
        if row["collection"] != "4D-Lung" or not row["phase_reviewed"]:
            raise ValueError("Only reviewed repeated 4D-Lung series are eligible")
        if row["person"] in people:
            raise ValueError("Repeated participant")
        people.add(row["person"])
        paths = [relative_file(manifest.parent, value) for value in row["visits"]]
        if seen.intersection(paths):
            raise ValueError("A visit belongs to two participants")
        seen.update(paths)
        records.append(baseline_from_paths(paths))
    return records


def heldout_person(
    records: Sequence[Baseline], i: int, mode: str
) -> tuple[list[Trajectory], Trajectory]:
    if len(records) < 3 or not 0 <= i < len(records):
        raise ValueError("Need two or more training participants and one test participant")
    training = [r for j, r in enumerate(records) if j != i]
    ct = np.stack([r.image for r in training])
    phase = np.stack([r.phase for r in training])
    hold = records[i]
    n = min(2, ct.shape[1], len(training) - 1)
    fit, test = individual_features(ct, hold.image[None], phase, hold.phase[None], mode, n)

    def attach(r: Baseline, values: Array) -> Trajectory:
        x = torch.as_tensor(values, dtype=r.trajectory.measurements.dtype)
        return replace(r.trajectory, covariates=x)

    return [attach(r, v) for r, v in zip(training, fit, strict=True)], attach(hold, test[0])


def fit_recurrent(series: Sequence[Trajectory], epochs: int, rate: float) -> ContinuousRecurrent:
    model = ContinuousRecurrent().to(series[0].measurements)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    for _ in range(epochs):
        losses = torch.stack([model.loss(row) for row in series])
        if not torch.isfinite(losses).all():
            raise ArithmeticError("Nonfinite recurrent objective")
        optimizer.zero_grad(set_to_none=True)
        torch.autograd.backward(losses.mean())
        optimizer.step()
    return model.eval()


def training_residuals(series: Sequence[Trajectory], linear: bool) -> Tensor:
    people = []
    for row in series:
        errors = []
        for i in range(1, len(row.weeks)):
            actual = row.measurements[i]
            if actual.isfinite().all():
                errors.append(actual - simple_history(row, i, linear))
        if errors:
            residuals = torch.stack(errors)
            people.append(residuals.mT @ residuals / len(errors))
    if not people:
        raise ValueError("No complete innovations to estimate comparator uncertainty")
    moments = torch.stack(people).mean(0)
    return moments + torch.eye(2, dtype=moments.dtype, device=moments.device) * 1e-6


def baseline_distributions(
    training: Sequence[Trajectory], test: Trajectory, recurrent: ContinuousRecurrent
) -> dict[str, Gaussian]:
    index = len(test.weeks) - 1
    values = {}
    for method, linear in (("A0", False), ("A1", True)):
        mean = simple_history(test, index, linear)
        values[method] = Gaussian(mean, training_residuals(training, linear))
    values["A2"] = local_linear(test, index)
    values["A3"] = recurrent.forward(test, index)
    return values


def fit_coupling(
    training: Sequence[Trajectory], row: Trajectory, mode: str, epochs: int, rate: float, seed: int
) -> Physiology:
    set_seed(seed)
    if mode == "wrong":
        data = wrong_airway(training, seed)
        mode = "anatomical"
    else:
        data = list(training)
    model = Physiology(row.covariates.numel(), mode).to(row.measurements)
    fit_dynamics(model, data, epochs, rate)
    return model.eval()


@dataclass(frozen=True)
class Schedule:
    epochs: int
    learning_rate: float
    draws: int
    seed: int

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.learning_rate <= 0 or self.draws < 2:
            raise ValueError("Invalid weekly experiment budget")


def target_metrics(gaussian: Gaussian, row: Trajectory, plan: Schedule) -> dict[str, float]:
    from .comparisons import sample_scores

    truth = physical(row.measurements[-1].detach().numpy(), row.baseline_share)
    normal = np.random.default_rng(plan.seed).standard_normal((plan.draws, 2))
    return sample_scores(gaussian, normal, row.baseline_share, truth)


def weekly_fold(
    records: Sequence[Baseline], index: int, plan: Schedule
) -> dict[str, dict[str, float]]:
    training, test = heldout_person(records, index, "full")
    set_seed(plan.seed)
    recurrent = fit_recurrent(training, plan.epochs, plan.learning_rate)
    estimates = baseline_distributions(training, test, recurrent)
    scores = {name: target_metrics(value, test, plan) for name, value in estimates.items()}
    for control in (
        "anatomical",
        "none",
        "distance",
        "wrong",
        "reverse",
        "global",
        "no_ct",
        "no_phase",
    ):
        if control in ("global", "no_ct", "no_phase"):
            fit, case = heldout_person(records, index, control)
            mode = "anatomical"
        else:
            fit, case = training, test
            mode = control
        if control == "wrong":
            donor = training[np.random.default_rng(plan.seed).integers(len(training))]
            case = replace(case, distance=donor.distance, overlap=donor.overlap)
        model = fit_coupling(fit, case, mode, plan.epochs, plan.learning_rate, plan.seed)
        with torch.no_grad():
            if control == "anatomical":
                updates = compare_updates(model, [case], plan.draws, plan.seed)
                scores.update(updates)
            else:
                prediction, _ = model.forward(case, len(case.weeks) - 1)
                scores[control] = target_metrics(prediction, case, plan)
    return scores


def evaluate_weekly(records: Sequence[Baseline], plan: Schedule) -> dict[str, Any]:
    results = []
    contrasts = []
    for index, record in enumerate(records):
        scores = weekly_fold(records, index, replace(plan, seed=plan.seed + index))
        results.append(scores)
        full = scores["joint-1"]
        no_beta = scores["none"]
        no_update = scores["none-1"]
        week = record.trajectory.weeks[-1]
        contrasts.append(
            {
                "person": index,
                "week": week,
                "comparison_week": week,
                "energy": full["energy"],
                "uncoupled_energy": no_beta["energy"],
                "ventilation_mae": full["ventilation_mae"],
                "uncoupled_ventilation_mae": no_beta["ventilation_mae"],
                "error": (full["volume_mae"] + full["ventilation_mae"]) / 2,
                "no_update_error": (no_update["volume_mae"] + no_update["ventilation_mae"]) / 2,
                "interval": full["interval_score"],
                "no_update_interval": no_update["interval_score"],
            }
        )
    if not results:
        raise ValueError("No trajectory folds")
    means = {key: patient_equal([[person[key]] for person in results]) for key in results[0]}
    return {
        "participants": len(records),
        "seed": plan.seed,
        "scores": means,
        "H3": coupling_evidence(contrasts),
        "H4": update_evidence(contrasts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Weekly leave-one-participant-out comparisons")
    parser.add_argument("visits", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--rate", type=float, default=0.001)
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7421)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    schedule = Schedule(args.epochs, args.rate, args.draws, args.seed)
    records = (
        cohort(args.visits) if args.archive is None else indexed_cohort(args.visits, args.archive)
    )
    save_json(args.results, evaluate_weekly(records, schedule))


if __name__ == "__main__":
    main()
