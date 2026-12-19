from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import Tensor

from .gas import Array
from .weekly import Trajectory, coordinates, expansion, measured_state


def map_region(mask: Array, coordinates_mm: Array, spacing: Array) -> Array:
    if mask.ndim != 3 or coordinates_mm.ndim != 4 or coordinates_mm.shape[-1] != 3:
        raise ValueError("Expected baseline mask and visit-to-baseline coordinates")
    if spacing.shape != (3,) or not np.all(spacing > 0) or not np.isfinite(coordinates_mm).all():
        raise ValueError("Invalid resampling coordinates")
    points = (coordinates_mm / spacing).transpose(3, 0, 1, 2)
    mapped = ndimage.map_coordinates(
        mask, points, order=1, mode="constant", cval=0.0, prefilter=False
    )
    return np.asarray(mapped, dtype=float)


def select_lobe(lobes: Array, lesion: Array) -> Array:
    if lobes.shape != (5, *lesion.shape) or lesion.ndim != 3:
        raise ValueError("Require five baseline lobes")
    intersection = (lobes * lesion).sum(axis=(1, 2, 3))
    if (
        not np.isfinite(intersection).all()
        or max(intersection) <= 0
        or np.sum(intersection == max(intersection)) != 1
    ):
        raise ValueError("Missing or ambiguous lesion-containing lobe")
    return np.asarray(lobes[int(np.argmax(intersection))], dtype=float)


def nearest_airway(region: Array, branches: Array, spacing: Array) -> tuple[float, float]:
    if (
        branches.ndim != 4
        or not len(branches)
        or branches.shape[1:] != region.shape
        or spacing.shape != (3,)
    ):
        raise ValueError("Airway masks must share the initial grid")
    if not (region > 0).any() or not (spacing > 0).all():
        raise ValueError("Region or spacing unavailable")
    distance = ndimage.distance_transform_edt(region <= 0, sampling=spacing)
    options = []
    for branch in branches:
        if not np.any(branch > 0):
            continue
        if not np.all((branch >= 0) & (branch <= 1)):
            raise ValueError("Invalid bronchial occupancy")
        d = float(distance[branch > 0].min())
        fraction = float(np.sum(branch * region) / branch.sum())
        options.append((d, -fraction))
    if not options:
        raise ValueError("No visible bronchial mask")
    mm, negative = min(options)
    return -negative, mm


def density_change(expiration: Array, warped_inspiration: Array) -> Array:
    if expiration.shape != warped_inspiration.shape or expiration.ndim != 3:
        raise ValueError("Density comparison requires corresponding voxels")
    if not np.isfinite([expiration, warped_inspiration]).all():
        raise ValueError("Invalid CT intensities")
    return np.maximum(expiration - warped_inspiration, 0.0)


@dataclass(frozen=True)
class Visit:
    day: float
    lesion: Array
    lung: Array
    spacing: Array
    displacement: Array
    baseline_points: Array | None

    @classmethod
    def read(cls, path: Path, day: int | None = None) -> Visit:
        with np.load(path, allow_pickle=False) as src:
            mapping = src.get("baseline_points")
            required = ["lesion", "lung", "spacing", "displacement"]
            arrays = [np.asarray(src[name], dtype=float) for name in required]
            return cls(
                float(src["day"].item()) if day is None else float(day),
                arrays[0],
                arrays[1],
                arrays[2],
                arrays[3],
                mapping,
            )

    def observation(self, region: Array, initial_spacing: Array) -> tuple[float, float]:
        if self.spacing.shape != (3,) or self.lesion.shape != self.lung.shape:
            raise ValueError("Invalid respiratory geometry")
        if self.baseline_points is not None:
            registered = map_region(region, self.baseline_points, initial_spacing)
        else:
            registered = region
        field = expansion(self.displacement, self.spacing.tolist())
        return measured_state(
            self.lesion, np.minimum(registered, self.lung), self.lung, field, self.spacing.tolist()
        )


def from_visits(
    paths: Sequence[Path], covariates: Tensor, days: Sequence[int] | None = None
) -> Trajectory:
    if len(paths) < 3 or len(paths) != len(set(paths)):
        raise ValueError("Expected three or more distinct phase-resolved visits")
    if days is not None and (
        len(days) != len(paths) or any(b <= a for a, b in zip(days, days[1:]))
    ):
        raise ValueError("Invalid reviewed visit dates")
    visits = [Visit.read(file, None if days is None else days[i]) for i, file in enumerate(paths)]
    first = visits[0]
    if first.baseline_points is not None or any(v.baseline_points is None for v in visits[1:]):
        raise ValueError("Invalid baseline and follow-up mapping roles")
    with np.load(paths[0], allow_pickle=False) as initial:
        region = select_lobe(initial["lobes"], first.lesion)
        overlap, distance = nearest_airway(region, initial["branches"], first.spacing)
    weeks = tuple((v.day - first.day) / 7 for v in visits)
    values = np.array([v.observation(region, first.spacing) for v in visits])
    states = coordinates(values[:, 0], values[:, 1])
    observations = torch.as_tensor(states, dtype=covariates.dtype, device=covariates.device)
    return Trajectory(weeks, observations, covariates, overlap, distance, float(values[0, 1]))
