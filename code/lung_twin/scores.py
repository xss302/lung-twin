from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from .courses import percentile
from .gas import Array


def aligned(*arrays: Array) -> None:
    if (
        not arrays
        or not arrays[0].size
        or any(x.shape != arrays[0].shape or not np.isfinite(x).all() for x in arrays)
    ):
        raise ValueError("Expected paired finite observations")


def h1(
    y: Array, full: Array, m5: Array, permuted: Array, seed: int, draws: int = 10000
) -> dict[str, Any]:
    aligned(y, full, m5, permuted)
    control = abs(y - m5)
    difference = abs(y - full) - control
    ci = percentile(difference, draws, seed)
    perm = float(np.mean(abs(y - permuted) - control))
    return {
        "difference": float(np.mean(difference)),
        "interval": ci,
        "permuted": perm,
        "criterion": ci[1] < 0 and perm >= 0,
        "n": len(y),
    }


def interval_score(y: Array, lo: Array, hi: Array, alpha: float) -> tuple[Array, float]:
    aligned(y, lo, hi)
    if not 0 < alpha < 1 or (lo > hi).any():
        raise ValueError("Invalid probability interval")
    penalty = np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
    return hi - lo + 2 * penalty / alpha, float(((lo <= y) & (y <= hi)).mean())


def energy(draws: Array, truth: Array) -> float:
    if draws.ndim != 2 or truth.shape != (draws.shape[1],) or len(draws) < 2:
        raise ValueError("Expected multivariate samples")
    return float(
        np.linalg.norm(draws - truth, axis=1).mean() - pdist(draws).sum() / len(draws) ** 2
    )


def variogram(draws: Array, truth: Array, power: float = 0.5) -> float:
    if not 0 < power < 2 or draws.shape[1:] != truth.shape or truth.ndim != 1:
        raise ValueError("Invalid variogram design")
    i, j = np.triu_indices(len(truth), 1)
    observed = abs(truth[i] - truth[j]) ** power
    predicted = (abs(draws[:, i] - draws[:, j]) ** power).mean(axis=0)
    return float(np.square(observed - predicted).sum())


def joint_metrics(draws: Array, truth: Array, alpha: float = 0.05) -> dict[str, float]:
    if truth.shape != (2,) or not np.isfinite(draws).all():
        raise ValueError("Invalid weekly draws")
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
    scores, coverage = interval_score(truth, lo, hi, alpha)
    mae = abs(truth - draws.mean(0))
    return {
        "energy": energy(draws, truth),
        "variogram": variogram(draws, truth),
        "volume_mae": float(mae[0]),
        "ventilation_mae": float(mae[1]),
        "interval_score": float(scores.mean()),
        "coverage": coverage,
    }


def patient_equal(series: Sequence[Sequence[dict[str, float]]]) -> dict[str, float]:
    if not series or not all(series):
        raise ValueError("Each participant needs an evaluable visit")
    keys = set(series[0][0])
    if any(set(row) != keys for person in series for row in person):
        raise ValueError("Unmatched score definitions")
    return {
        key: float(np.mean([np.mean([row[key] for row in person]) for person in series]))
        for key in sorted(keys)
    }


def holm(p_values: Array) -> Array:
    if p_values.ndim != 1 or not np.all((p_values >= 0) & (p_values <= 1)):
        raise ValueError("Invalid p values")
    order = np.argsort(p_values)
    sorted_p = p_values[order] * np.arange(len(order), 0, -1)
    corrected = np.empty_like(p_values, dtype=float)
    corrected[order] = np.minimum(1, np.maximum.accumulate(sorted_p))
    return corrected


def retrieval(a: Array, b: Array) -> float:
    aligned(a, b)
    if a.ndim != 2:
        raise ValueError("Expected feature matrices")
    match = np.arange(len(a))
    scores = a @ b.T
    return float(((scores.argmax(0) == match).mean() + (scores.argmax(1) == match).mean()) / 2)


def effective_rank(features: Array) -> float:
    singular = np.linalg.svd(features, compute_uv=False)
    s = singular[singular > 0]
    if not len(s):
        return 0.0
    p = s / s.sum()
    return float(np.exp(-p @ np.log(p)))


def repeatability(samples: Sequence[Array]) -> dict[str, float]:
    n = len(samples)
    if n < 2 or any(len(x) < 2 or x.ndim != 1 or not np.isfinite(x).all() for x in samples):
        raise ValueError("Each individual needs at least two repeats")
    sizes = np.array([len(x) for x in samples])
    centers = np.array([x.mean() for x in samples])
    total = int(sizes.sum())
    within = sum(float(((x - x.mean()) ** 2).sum()) for x in samples) / (total - n)
    between = float(sizes @ ((centers - np.average(centers, weights=sizes)) ** 2)) / (n - 1)
    k = (total - float(sizes @ sizes) / total) / (n - 1)
    denom = between + (k - 1) * within
    if denom <= 0:
        raise ValueError("ICC undefined without variation")
    return {"within_sd": float(np.sqrt(within)), "icc": (between - within) / denom}


def reference_scores(
    estimated: Array, tracer: Array, lobes: Array, low: float = 0.25
) -> dict[str, float]:
    aligned(estimated, tracer)
    if lobes.shape[1:] != estimated.shape or not 0 < low < 1 or (lobes < 0).any():
        raise ValueError("Invalid ventilation regions")
    lung = lobes.sum(axis=0) > 0
    a = estimated[lung]
    b = tracer[lung]
    if not len(a) or np.ptp(a) == 0 or np.ptp(b) == 0 or min(a.min(), b.min()) < 0:
        raise ValueError("Uninformative or negative ventilation")
    poor_a = a <= np.quantile(a, low)
    poor_b = b <= np.quantile(b, low)
    overlap = 2 * np.sum(poor_a & poor_b) / (poor_a.sum() + poor_b.sum())
    w = lobes[:, lung]
    share = w @ (a / a.sum() - b / b.sum())
    return {
        "spearman": float(spearmanr(a, b).statistic),
        "low_dice": float(overlap),
        "share_mae": float(np.abs(share).mean()),
    }


def ventilation_benchmark(
    fields: Sequence[Array | None],
    density: Sequence[Array],
    tracers: Sequence[Array],
    masks: Sequence[Array],
) -> dict[str, Any]:
    if not fields:
        raise ValueError("No registrations")
    comparisons = []
    for field, change, tracer, regions in zip(fields, density, tracers, masks, strict=True):
        if field is None:
            continue
        row = {}
        for name, x in (
            ("jacobian", field),
            ("density", change),
            ("misregistered", np.roll(field, 1, axis=0)),
        ):
            row[name] = reference_scores(x, tracer, regions)
        lung = regions.sum(axis=0) > 0
        uniform = regions[:, lung].mean(axis=1)
        actual = regions[:, lung] @ tracer[lung] / tracer[lung].sum()
        row["uniform"] = {"share_mae": float(np.abs(uniform - actual).mean())}
        comparisons.append(row)
    return {
        "failure_rate": 1 - len(comparisons) / len(fields),
        "mean": (
            {key: patient_equal([[x[key]] for x in comparisons]) for key in comparisons[0]}
            if comparisons
            else {}
        ),
    }
