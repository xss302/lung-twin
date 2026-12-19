from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, log, pi
from typing import NamedTuple

import numpy as np
import torch
from scipy.special import expit, logit
from torch import Tensor, nn
from torch.nn import functional as F

from .gas import Array


def expansion(displacement: Array, spacing: Sequence[float]) -> Array:
    if displacement.ndim != 4 or displacement.shape[-1] != 3:
        raise ValueError("Expected a physical displacement on the expiration lattice")
    if len(spacing) != 3 or min(spacing) <= 0 or not np.isfinite(displacement).all():
        raise ValueError("Invalid displacement or spacing")
    gradients = [np.gradient(displacement, step, axis=axis) for axis, step in enumerate(spacing)]
    determinant = np.linalg.det(np.stack(gradients, axis=-1) + np.eye(3))
    if np.any(determinant <= 0):
        raise ValueError("Folding registration")
    return np.asarray(np.maximum(determinant - 1, 0), dtype=np.float64)


def measured_state(
    lesion: Array, region: Array, lung: Array, ventilation: Array, spacing: Sequence[float]
) -> tuple[float, float]:
    if len(spacing) != 3 or min(spacing) <= 0 or ventilation.ndim != 3:
        raise ValueError("Invalid voxel grid")
    for volume in (region, lung, lesion):
        if volume.shape != ventilation.shape or not ((volume >= 0) & (volume <= 1)).all():
            raise ValueError("Mask outside the registered grid")
    if np.any(region > lung) or np.any(ventilation < 0):
        raise ValueError("Invalid share inputs")
    total = float((lung * ventilation).sum())
    size = float(lesion.sum() * np.prod(spacing))
    if not np.isfinite(total + size) or min(total, size) <= 0:
        raise ValueError("Empty expansion or lesion")
    return size, float((region * ventilation).sum() / total)


def coordinates(volume: Array, share: Array) -> Array:
    if volume.shape != share.shape or volume.ndim != 1 or not volume.size:
        raise ValueError("Require aligned observations including baseline")
    if (
        not np.isfinite([volume, share]).all()
        or np.any(volume <= 0)
        or np.any((share < 0) | (share > 1))
    ):
        raise ValueError("Invalid physiological observation")
    odds = logit(share.clip(0.001, 0.999))
    return np.column_stack([np.log(volume / volume[0]), odds - odds[0]])


def physical(state: Array, baseline: float) -> Array:
    if state.shape[-1] != 2 or not 0 <= baseline <= 1:
        raise ValueError("Invalid weekly latent state")
    start = np.clip(baseline, 0.001, 0.999)
    return np.stack((np.exp(state[..., 0]), expit(state[..., 1] + logit(start)) - start), axis=-1)


def coupling(overlap: float, distance: float, mode: str = "anatomical") -> float:
    if not (0 <= overlap <= 1 and 0 <= distance and np.isfinite(distance)):
        raise ValueError("Invalid airway measurement")
    if mode == "none":
        return 0.0
    if mode == "distance":
        overlap = 1.0
    elif mode not in ("anatomical", "reverse"):
        raise ValueError("Unknown coupling")
    return overlap * exp(-distance / 20)


class Gaussian(NamedTuple):
    center: Tensor
    covariance: Tensor


class Interval(NamedTuple):
    transition: Tensor
    offset: Tensor
    diffusion: Tensor


def symmetric(matrix: Tensor) -> Tensor:
    return (matrix + matrix.mT) / 2


def exact_step(drift: Tensor, intercept: Tensor, loading: Tensor, h: float) -> Interval:
    n = drift.size(0)
    if (
        h < 0
        or not np.isfinite(h)
        or drift.shape != (n, n)
        or intercept.shape != (n,)
        or loading.shape[0] != n
    ):
        raise ValueError("Invalid propagation interval or incompatible dimensions")
    augmented = drift.new_zeros(2 * n + 1, 2 * n + 1)
    augmented[:n, :n] = drift
    augmented[:n, n : 2 * n] = loading @ loading.mT
    augmented[n : 2 * n, n : 2 * n] = -drift.mT
    augmented[:n, -1] = intercept
    flow = torch.matrix_exp(augmented * h)
    transition = flow[:n, :n]
    noise = flow[:n, n : 2 * n] @ transition.mT
    return Interval(transition, flow[:n, -1], symmetric(noise))


def advance(prior: Gaussian, interval: Interval) -> Gaussian:
    t, b, q = interval
    return Gaussian(t @ prior.center + b, symmetric(t @ prior.covariance @ t.mT + q))


def assimilate(
    prior: Gaussian, observed: Tensor, design: Tensor, noise: Tensor, enabled: bool = True
) -> tuple[Gaussian, Tensor]:
    x, p = prior
    if (
        not observed.numel()
        or design.shape != (len(observed), len(x))
        or noise.shape != (len(observed), len(observed))
    ):
        raise ValueError("Invalid observation design")
    innovation = observed - design @ x
    variance = design @ p @ design.mT + noise
    root = torch.linalg.cholesky(variance)
    gain = torch.cholesky_solve(design @ p, root).mT
    z = torch.linalg.solve_triangular(root, innovation[:, None], upper=False)
    nll = (len(observed) * log(2 * pi) + z.square().sum()) / 2 + torch.log(torch.diag(root)).sum()
    if not enabled:
        return prior, nll
    residual = torch.eye(len(x), dtype=x.dtype, device=x.device) - gain @ design
    covariance = residual @ p @ residual.mT + gain @ noise @ gain.mT
    return Gaussian(x + gain @ innovation, symmetric(covariance)), nll


def observe(
    prior: Gaussian, values: Tensor, noise: Tensor, mode: str = "joint", scale: float = 1
) -> tuple[Gaussian, Tensor | None]:
    modes = {
        "joint": (True, True),
        "volume": (True, False),
        "ventilation": (False, True),
        "none": (True, True),
    }
    if mode not in modes or scale <= 0 or values.shape != (2,):
        raise ValueError("Unknown update or invalid noise")
    include = torch.isfinite(values) & torch.tensor(modes[mode], device=values.device)
    if not include.any():
        return prior, None
    design = torch.eye(2, dtype=values.dtype, device=values.device)[include]
    return assimilate(
        prior, values[include], design, noise[include][:, include] * scale, mode != "none"
    )


@dataclass(frozen=True)
class Trajectory:
    weeks: tuple[float, ...]
    measurements: Tensor
    covariates: Tensor
    overlap: float
    distance: float
    baseline_share: float

    def __post_init__(self) -> None:
        if (
            len(self.weeks) < 2
            or self.weeks[0] != 0
            or any(t <= s for s, t in zip(self.weeks, self.weeks[1:]))
        ):
            raise ValueError("Need increasing weeks from baseline")
        if self.measurements.shape != (len(self.weeks), 2) or not (self.measurements[0] == 0).all():
            raise ValueError("Weekly state must start at its origin")
        if not 0 <= self.baseline_share <= 1 or not torch.isfinite(self.covariates).all():
            raise ValueError("Invalid baseline features")


class Physiology(nn.Module):
    def __init__(self, features: int, mode: str = "anatomical"):
        super().__init__()
        self.mode = mode
        self.rates = nn.Parameter(torch.full((2,), -2.0))
        self.beta = nn.Parameter(torch.zeros(()), requires_grad=mode != "none")
        self.base = nn.Parameter(torch.zeros(2))
        self.heterogeneity = nn.Linear(features, 2, bias=False) if features else None
        self.scale = nn.Parameter(torch.full((2,), -2.5))
        self.cross = nn.Parameter(torch.zeros(()))
        self.errors = nn.Parameter(torch.full((2,), -3.0))

    def coefficients(self, subject: Trajectory) -> tuple[Tensor, Tensor, Tensor]:
        drift = -torch.diag(F.softplus(self.rates))
        weight = coupling(subject.overlap, subject.distance, self.mode)
        i, j = (0, 1) if self.mode == "reverse" else (1, 0)
        drift[i, j] = weight * self.beta
        offset = self.base
        if self.heterogeneity is not None:
            offset = offset + self.heterogeneity(subject.covariates)
        loading = torch.diag(F.softplus(self.scale))
        loading[1, 0] = self.cross
        return drift, offset, loading

    def forward(
        self,
        subject: Trajectory,
        until: int,
        mode: str = "joint",
        scale: float = 1.0,
        include_target: bool = False,
    ) -> tuple[Gaussian, Tensor]:
        if not 1 <= until < len(subject.weeks):
            raise ValueError("Missing target visit")
        params = self.coefficients(subject)
        noise = torch.diag(F.softplus(self.errors).square())
        state = Gaussian(self.base.new_zeros(2), self.base.new_zeros((2, 2)))
        scores: list[Tensor] = []
        for i in range(1, until + 1):
            gap = subject.weeks[i] - subject.weeks[i - 1]
            state = advance(state, exact_step(*params, gap))
            if i < until or include_target:
                state, score = observe(state, subject.measurements[i], noise, mode, scale)
                if score is not None:
                    scores.append(score)
        if include_target and not scores:
            raise ValueError("No measurements for dynamics fitting")
        return state, torch.stack(scores).mean() if scores else self.base.new_zeros(())


def fit_dynamics(
    model: Physiology, series: Sequence[Trajectory], epochs: int, rate: float
) -> list[float]:
    if not series or epochs < 1 or rate <= 0:
        raise ValueError("Empty dynamics experiment")
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    history = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        objective = torch.stack(
            [model.forward(row, len(row.weeks) - 1, include_target=True)[1] for row in series]
        ).mean()
        if not objective.isfinite():
            raise ArithmeticError("Nonfinite trajectory loss")
        torch.autograd.backward(objective)
        optimizer.step()
        history.append(float(objective.detach()))
    return history
