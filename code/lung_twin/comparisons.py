from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import ceil
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from torch import Tensor, nn

from .gas import Array
from .scores import joint_metrics, patient_equal
from .volumes import VolumeSet
from .weekly import Gaussian, Physiology, Trajectory, advance, assimilate, exact_step, physical


def texture(volume: Array, inside: np.ndarray[Any, Any]) -> list[float]:
    lo, hi = np.percentile(volume[inside], [1, 99])
    normalized = (volume - lo) / max(hi - lo, 1e-12)
    bins = np.floor(16 * normalized).clip(0, 15).astype(int)
    matrix = np.zeros((16, 16))
    for axis in range(3):
        labels = np.moveaxis(bins, axis, 0)
        mask = np.moveaxis(inside, axis, 0)
        both = mask[:-1] & mask[1:]
        left = labels[:-1][both]
        right = labels[1:][both]
        np.add.at(matrix, (left, right), 1)
        np.add.at(matrix, (right, left), 1)
    if not matrix.sum():
        raise ValueError("ROI too small for texture")
    matrix /= matrix.sum()
    p = matrix[matrix > 0]
    i, j = np.indices(matrix.shape)
    return [
        float(-p @ np.log(p)),
        float(p @ p),
        float((matrix * (i - j) ** 2).sum()),
        float((matrix / (1 + abs(i - j))).sum()),
    ]


def roi_features(images: VolumeSet, spacing: float = 4.0) -> Array:
    if not images.localized or images.pet is None or spacing <= 0:
        raise ValueError("Fixed region requires both images and a baseline lesion")
    weights = images.masks[0].double().numpy()
    include = weights >= 0.5
    values = [float(weights.sum() * spacing**3)]
    for tensor in (images.ct, images.pet):
        x = tensor.double().numpy()
        region = x[include]
        if len(region) < 2:
            raise ValueError("Insufficient lesion voxels")
        values.extend([float(region.mean()), float(region.std()), float(region.max())])
        values.extend(np.percentile(region, [10, 50, 90]).tolist())
        values.extend(texture(x, include))
    return np.asarray(values)


@dataclass(frozen=True)
class Features:
    verified: Array
    region: Array | None
    log_target: Array
    groups: tuple[str, ...]

    def __post_init__(self) -> None:
        n = len(self.groups)
        if self.log_target.shape != (n,) or self.verified.ndim != 2:
            raise ValueError("Invalid comparator dimensions")
        if self.region is not None and self.region.ndim != 2:
            raise ValueError("Expected a regional feature matrix")
        for matrix in (self.verified, self.region, self.log_target):
            if matrix is None:
                continue
            if len(matrix) != n or not np.isfinite(matrix).all():
                raise ValueError("Unmatched comparator cohorts")


def tabular_controls(training: Features, holdout: Features, seed: int) -> dict[str, float]:
    ids = set(training.groups)
    if ids.intersection(holdout.groups) or len(ids) < 2:
        raise ValueError("Invalid outer split")
    inner = GroupKFold(n_splits=min(5, len(ids)))
    choices = {
        "M0-ridge": (Ridge(), {"fit__alpha": [0.1, 1.0, 10.0]}),
        "M1a": (
            ElasticNet(max_iter=5000),
            {"fit__l1_ratio": [0.25, 0.5, 0.75], "fit__alpha": [0.01, 0.1, 1.0]},
        ),
        "M1b": (
            DecisionTreeRegressor(random_state=seed),
            {"fit__max_depth": [1, 2, 3], "fit__min_samples_leaf": [2, 4]},
        ),
    }
    if (training.region is None) != (holdout.region is None):
        raise ValueError("Inconsistent regional coverage")
    baseline = np.median(training.log_target)
    result = {"M0-median": float(np.mean(abs(holdout.log_target - baseline)))}
    for key, (estimator, grid) in choices.items():
        x = training.verified if key == "M0-ridge" else training.region
        test = holdout.verified if key == "M0-ridge" else holdout.region
        if x is None or test is None:
            continue
        steps = Pipeline([("scale", StandardScaler()), ("fit", estimator)])
        search = GridSearchCV(
            steps, grid, scoring="neg_mean_absolute_error", cv=inner, error_score="raise"
        )
        search.fit(x, training.log_target, groups=training.groups)
        result[key] = float(np.mean(abs(search.predict(test) - holdout.log_target)))
    return result


def individual_features(
    fit_ct: Array,
    eval_ct: Array,
    fit_phase: Array,
    eval_phase: Array,
    mode: str,
    components: int = 2,
) -> tuple[Array, Array]:
    if mode not in {"full", "global", "no_ct", "no_phase"}:
        raise ValueError("Invalid patient feature set")
    if len(fit_phase) != len(fit_ct) or len(eval_phase) != len(eval_ct):
        raise ValueError("Unmatched phase and CT rows")
    train = [np.empty((len(fit_ct), 0))]
    test = [np.empty((len(eval_ct), 0))]
    if mode in {"full", "no_phase"}:
        pipeline = Pipeline(
            [
                ("standardize", StandardScaler()),
                ("components", PCA(n_components=components, svd_solver="full")),
            ]
        )
        train.append(pipeline.fit_transform(fit_ct))
        test.append(pipeline.transform(eval_ct))
    if mode in {"full", "no_ct"}:
        scaler = StandardScaler()
        train.append(scaler.fit_transform(fit_phase))
        test.append(scaler.transform(eval_phase))
    return np.column_stack(train), np.column_stack(test)


def wrong_airway(rows: Sequence[Trajectory], seed: int) -> list[Trajectory]:
    if len(rows) < 2:
        raise ValueError("At least two airway observations required")
    order = np.random.default_rng(seed).permutation(len(rows))
    targets = np.empty_like(order)
    targets[order] = np.roll(order, 1)
    return [
        replace(r, overlap=rows[j].overlap, distance=rows[j].distance)
        for r, j in zip(rows, targets, strict=True)
    ]


def simple_history(row: Trajectory, index: int, linear: bool) -> Tensor:
    if not 0 < index < len(row.weeks):
        raise ValueError("Missing held-out visit")
    output = []
    for states in row.measurements[:index].T:
        seen = torch.where(torch.isfinite(states))[0].tolist()
        last = seen[-1]
        estimate = states[last]
        if linear and len(seen) > 1:
            previous = seen[-2]
            slope = (estimate - states[previous]) / (row.weeks[last] - row.weeks[previous])
            estimate = estimate + slope * (row.weeks[index] - row.weeks[last])
        output.append(estimate)
    return torch.stack(output)


def local_linear(
    row: Trajectory, index: int, acceleration: float = 0.05, observation: float = 0.1
) -> Gaussian:
    if observation <= 0 or acceleration <= 0 or not 1 <= index < len(row.weeks):
        raise ValueError("Invalid local linear design")
    reference = row.measurements
    unit = torch.eye(4, device=reference.device, dtype=reference.dtype)
    system = reference.new_zeros(4, 4)
    system[:2, 2:] = unit[:2, :2]
    state = Gaussian(reference.new_zeros(4), torch.diag(reference.new_tensor([0.0, 0.0, 1.0, 1.0])))
    for i in range(1, index + 1):
        h = row.weeks[i] - row.weeks[i - 1]
        interval = exact_step(system, reference.new_zeros(4), unit[:, 2:] * acceleration, h)
        state = advance(state, interval)
        if i < index:
            y = reference[i]
            valid = torch.isfinite(y)
            if valid.any():
                design = unit[:2][valid]
                noise = observation**2 * design @ design.T
                state, _ = assimilate(state, y[valid], design, noise)
    return Gaussian(state.center[:2], state.covariance[:2, :2])


class ContinuousRecurrent(nn.Module):
    def __init__(self, width: int = 16, max_gap: float = 0.25):
        super().__init__()
        if max_gap <= 0:
            raise ValueError("Integration step must be positive")
        self.evolve = nn.GRUCell(1, width)
        self.assimilate = nn.GRUCell(4, width)
        self.read = nn.Linear(width, 4)
        self.width = width
        self.max_gap = max_gap

    def vector(self, hidden: Tensor) -> Tensor:
        result: Tensor = self.evolve(hidden.new_zeros(1), hidden)
        return result - hidden

    def integrate(self, hidden: Tensor, dt: float) -> Tensor:
        intervals = max(1, ceil(dt / self.max_gap))
        h = dt / intervals
        for _ in range(intervals):
            left = self.vector(hidden)
            middle = self.vector(hidden + left * h / 2)
            right = self.vector(hidden + middle * h / 2)
            end = self.vector(hidden + h * right)
            hidden = hidden + (h / 6) * (left + 2 * middle + 2 * right + end)
        return hidden

    def forward(self, row: Trajectory, index: int) -> Gaussian:
        state = row.measurements.new_zeros(self.width)
        if not 0 < index < len(row.weeks):
            raise ValueError("Target outside observed time grid")
        for t in range(index):
            value = row.measurements[t]
            seen = torch.isfinite(value)
            if seen.any():
                observed = torch.cat([torch.where(seen, value, 0.0), seen.to(value.dtype)])
                state = self.assimilate(observed, state)
            state = self.integrate(state, row.weeks[t + 1] - row.weeks[t])
        mean, scale = self.read(state).chunk(2)
        return Gaussian(mean, torch.diag((0.05 + nn.functional.softplus(scale)) ** 2))

    def loss(self, row: Trajectory) -> Tensor:
        losses = []
        for i in range(1, len(row.weeks)):
            y = row.measurements[i]
            valid = y.isfinite()
            if valid.any():
                mean, covariance = self.forward(row, i)
                losses.append(
                    nn.functional.gaussian_nll_loss(
                        mean[valid], y[valid], covariance.diag()[valid], full=True
                    )
                )
        if not losses:
            raise ValueError("No target observations")
        return torch.stack(losses).mean()


def sample_scores(
    prior: Gaussian, normals: Array, baseline_share: float, truth: Array
) -> dict[str, float]:
    root = np.linalg.cholesky(prior.covariance.detach().cpu().numpy())
    draws = prior.center.detach().cpu().numpy() + normals @ root.T
    return joint_metrics(physical(draws, baseline_share), truth)


def compare_updates(
    model: Physiology, rows: Sequence[Trajectory], samples: int, seed: int
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    by_mode: dict[str, list[list[dict[str, float]]]] = {}
    for row in rows:
        index = len(row.weeks) - 1
        truth = physical(row.measurements[index].detach().cpu().numpy(), row.baseline_share)
        if not np.isfinite(truth).all():
            raise ValueError("Update comparison needs paired target states")
        normals = rng.normal(size=(samples, 2))
        candidates = [
            ("none", 1.0),
            ("volume", 1.0),
            ("ventilation", 1.0),
            ("joint", 1.0),
            ("joint", 0.5),
            ("joint", 2.0),
        ]
        for mode, scale in candidates:
            prior, _ = model.forward(row, index, mode, scale)
            target = row.measurements[index]
            noise = torch.diag(nn.functional.softplus(model.errors).square())
            design = torch.eye(2, dtype=target.dtype, device=target.device)
            _, score = assimilate(prior, target, design, noise, False)
            metrics = sample_scores(prior, normals, row.baseline_share, truth)
            metrics["innovation_nll"] = float(score.detach())
            by_mode.setdefault(f"{mode}-{scale:g}", []).append([metrics])
    return {key: patient_equal(persons) for key, persons in by_mode.items()}


def control_settings() -> dict[str, list[str]]:
    matrix = {
        "M2a-CT": ["engineering.fusion=ct"],
        "M2a-PET": ["engineering.fusion=pet"],
        "M2b-early": ["engineering.fusion=early"],
        "M2b-late": ["engineering.fusion=late"],
        "M3": ["engineering.future=static"],
        "M4": ["engineering.graph=absent"],
        "M5": ["reported.alpha=0"],
        "spatial-without-C": ["engineering.include_c=false"],
        "random-encoder": ["engineering.initialize_only=true"],
        "mask-only": ["reported.contrast_weight=0"],
        "contrast-only": ["engineering.reconstruct=false"],
        "without-peak": ["engineering.include_suv=false"],
        "without-pet-peak": ["engineering.fusion=ct", "engineering.include_suv=false"],
        "shuffle-reserve": ["engineering.supervision=permuted"],
    }
    for mode, rate in product(("lobar", "uniform"), (0.4, 0.6, 0.8)):
        matrix[f"mask-{mode}-{rate}"] = [
            f"engineering.mask_placement={mode}",
            f"reported.mask_fraction={rate}",
        ]
    for key, values in {
        "graph": ["identity", "rewire", "no_lung"],
        "localization": ["fixed", "ct"],
        "future": ["no_loss", "shuffle", "no_ema"],
        "dependence": ["independent", "zero", "shared"],
    }.items():
        for value in values:
            matrix[f"{key}-{value}"] = [f"engineering.{key}={value}"]
    for weight in (0.1, 0.25, 0.5):
        matrix[f"alpha-{weight}"] = [f"reported.alpha={weight}"]
    return matrix
