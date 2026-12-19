from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import exp, isfinite
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron, vstack

Array = NDArray[np.float64]


def series_conductance(membrane: float, blood: float) -> float:
    if min(membrane, blood) <= 0 or not isfinite(membrane + blood):
        raise ValueError("Conductances must be positive and finite")
    return 1 / (1 / membrane + 1 / blood)


@dataclass(frozen=True)
class Resistance:
    r: float
    kappa: float
    delta: float
    blood: float

    def __post_init__(self) -> None:
        if (
            not 0 < self.r < 1
            or self.blood <= 0
            or not isfinite(self.blood + self.kappa + self.delta)
        ):
            raise ValueError("Invalid physiological parameters")

    def membrane(self, change: float) -> float:
        if not -1 <= change <= 1:
            raise ValueError("Ventilation change must use share units")
        return exp(self.kappa * change - self.delta)

    def crossing(self, change: float) -> float | None:
        m = self.membrane(change)
        return (1 - self.r) / (1 - self.r / m) if m > self.r else None

    def ratio(self, change: float) -> float:
        return series_conductance(self.membrane(change) / self.r, self.blood / (1 - self.r))


@dataclass(frozen=True)
class StressBox:
    membrane_share: tuple[float, ...] = (0.25, 0.75)
    slope: tuple[float, ...] = (0, 1)
    penalty: tuple[float, ...] = (0, 0.10)
    blood: tuple[float, ...] = (0.85, 1.15)

    def vertices(self) -> list[Resistance]:
        return [
            Resistance(*values)
            for values in product(self.membrane_share, self.slope, self.penalty, self.blood)
        ]

    def limits(self, epsilon: float) -> tuple[float, float]:
        if not 0 <= epsilon <= 1:
            raise ValueError("Invalid change bound")
        values = [v.ratio(s) for v in self.vertices() for s in (-epsilon, epsilon)]
        return min(values), max(values)

    def directions(self, change: float) -> str:
        v = [corner.ratio(change) for corner in self.vertices()]
        if min(v) > 1:
            return "increase"
        if max(v) < 1:
            return "decrease"
        return "unresolved"


def physiological_controls() -> dict[str, StressBox]:
    return {
        "box": StressBox(),
        "no_slope": StressBox(slope=(0,)),
        "constant_blood": StressBox(blood=(1,)),
        "no_penalty": StressBox(penalty=(0,)),
        "signed": StressBox(slope=(-1, 1)),
    }


@dataclass(frozen=True)
class Coupling:
    probability: float
    dual_gap: float
    marginal_error: float
    plan: Array


def distribution(values: ArrayLike, n: int) -> Array:
    p = np.asarray(values, dtype=float)
    if (
        p.shape != (n,)
        or n == 0
        or not np.isfinite(p).all()
        or min(p) < 0
        or abs(sum(p) - 1) > 1e-10
    ):
        raise ValueError("Expected a normalized marginal")
    return p


def extremum(cost: Array, left: Array, right: Array, sense: Literal["min", "max"]) -> Coupling:
    n, m = cost.shape
    row = distribution(left, n)
    column = distribution(right, m)
    if not np.isfinite(cost).all():
        raise ValueError("Nonfinite event matrix")
    sign = 1 if sense == "min" else -1
    constraints = vstack(
        [kron(eye(n), csr_matrix(np.ones((1, m)))), kron(csr_matrix(np.ones((1, n))), eye(m))],
        format="csr",
    )
    target = np.r_[row, column]
    fit = linprog(
        sign * cost.ravel(), A_eq=constraints, b_eq=target, bounds=(0, None), method="highs"
    )
    if not fit.success:
        raise ArithmeticError("No feasible transport plan")
    dual = float(fit.eqlin.marginals @ target)
    residual = float(abs(constraints @ fit.x - target).max())
    return Coupling(sign * float(fit.fun), abs(fit.fun - dual), residual, fit.x.reshape(n, m))


def event_matrix(volume_ratio: Array, change: Array, reserve: Array, theta: Resistance) -> Array:
    if volume_ratio.ndim != 1 or reserve.ndim != 1 or change.shape != volume_ratio.shape:
        raise ValueError("Each volume trajectory needs its own ventilation change")
    if (
        min(volume_ratio) <= 0
        or min(reserve) <= 0
        or not np.isfinite(np.r_[volume_ratio, reserve]).all()
    ):
        raise ValueError("Nonpositive or invalid physical observations")
    multipliers = np.asarray([theta.ratio(ds) for ds in change])
    return (
        (volume_ratio[:, None] <= 0.70) & (multipliers[:, None] * reserve[None, :] <= 60)
    ).astype(float)


def fixed_marginals(cost: Array, seed: int) -> dict[str, float]:
    n, m = cost.shape
    left, right = np.full(n, 1 / n), np.full(m, 1 / m)
    lo = extremum(cost, left, right, "min")
    hi = extremum(cost, left, right, "max")
    independent = float(left @ cost @ right)
    rng = np.random.default_rng(seed)
    a, b = rng.permutation(n), rng.permutation(m)
    cdf_a = np.arange(n + 1) / n
    cdf_b = np.arange(m + 1) / m
    overlap = np.minimum(cdf_a[1:, None], cdf_b[None, 1:]) - np.maximum(
        cdf_a[:-1, None], cdf_b[None, :-1]
    )
    arbitrary = float((overlap.clip(min=0) * cost[np.ix_(a, b)]).sum())
    return {
        "min": lo.probability,
        "max": hi.probability,
        "width": hi.probability - lo.probability,
        "primal_dual_gap": max(lo.dual_gap, hi.dual_gap),
        "marginal_error": max(lo.marginal_error, hi.marginal_error),
        "independent": independent,
        "arbitrary": arbitrary,
    }


def joint_stress(
    volume: Array, changes: Array, reserve: Array, box: StressBox, seed: int
) -> dict[str, float]:
    costs = np.stack([event_matrix(volume, changes, reserve, t) for t in box.vertices()])
    shared = [fixed_marginals(cost, seed) for cost in costs]
    lo = fixed_marginals(costs.min(axis=0), seed)["min"]
    hi = fixed_marginals(costs.max(axis=0), seed)["max"]
    broken = np.random.default_rng(seed).permutation(changes)
    shuffled = [
        fixed_marginals(event_matrix(volume, broken, reserve, t), seed) for t in box.vertices()
    ]
    return {
        "individual_min": lo,
        "individual_max": hi,
        "width": hi - lo,
        "shared_corner_min": min(v["min"] for v in shared),
        "shared_corner_max": max(v["max"] for v in shared),
        "broken_min": min(v["min"] for v in shuffled),
        "broken_max": max(v["max"] for v in shuffled),
        "max_gap": max(v["primal_dual_gap"] for v in shared),
    }
