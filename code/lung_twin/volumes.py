from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import ndimage
from torch import Tensor
from torch.nn import functional as F

from .anatomy import Scan

Volume = NDArray[np.float32]


@dataclass(frozen=True)
class Lattice:
    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    center: tuple[float, float, float]
    nominal: int = 96
    millimeters: float = 4.0

    def __post_init__(self) -> None:
        if (
            min(self.shape) < 1
            or min(self.spacing) <= 0
            or self.nominal % 16
            or self.nominal <= 0
            or self.millimeters <= 0
        ):
            raise ValueError("Invalid image geometry")
        if not np.isfinite([self.spacing, self.center]).all() or not all(
            0 <= x < s for x, s in zip(self.center, self.shape, strict=True)
        ):
            raise ValueError("Invalid thoracic center")

    @property
    def edge(self) -> int:
        extent = max(
            max(2 * c + 1, 2 * (n - c) - 1) * mm
            for c, n, mm in zip(self.center, self.shape, self.spacing, strict=True)
        )
        return max(self.nominal, 16 * ceil(extent / (16 * self.millimeters)))

    @property
    def scale(self) -> float:
        return self.edge / self.nominal

    def apply(self, source: Volume, outside: float = 0.0) -> Volume:
        if source.shape != self.shape or not np.isfinite(source).all():
            raise ValueError("Image and mask geometry must agree")
        factor = self.millimeters / np.asarray(self.spacing)
        offset = np.asarray(self.center) - factor * ((self.edge - 1) / 2)
        transformed = ndimage.affine_transform(
            source,
            np.diag(factor),
            offset=offset,
            order=1,
            output_shape=(self.edge,) * 3,
            mode="constant",
            cval=outside,
            prefilter=False,
        )
        return np.asarray(transformed, dtype=np.float32)


def segment_lung(ct: Volume) -> Volume:
    if ct.ndim != 3 or not np.isfinite(ct).all():
        raise ValueError("Expected a finite CT volume")
    air = ct < -400
    exterior = np.zeros_like(air)
    exterior[:, 0, :] = air[:, 0, :]
    exterior[:, -1, :] = air[:, -1, :]
    exterior[:, :, 0] = air[:, :, 0]
    exterior[:, :, -1] = air[:, :, -1]
    background = np.empty_like(air)
    for z, plane in enumerate(air):
        ndimage.binary_propagation(exterior[z], mask=plane, output=background[z])
    internal = air & ~background & (ct >= -1000)
    components, n = ndimage.label(ndimage.binary_opening(internal))
    if n == 0:
        raise ValueError("No internal lung candidate")
    sizes = np.bincount(components.ravel())[1:]
    bounds = ndimage.find_objects(components)
    candidates = []
    for index, (depth, rows, columns) in enumerate(bounds):
        if depth.stop - depth.start > 0.9 * len(ct):
            continue
        if any(
            axis.start >= 0.7 * length or axis.stop <= 0.3 * length
            for axis, length in zip((rows, columns), ct.shape[1:], strict=True)
        ):
            continue
        candidates.append(index)
    if not candidates:
        raise ValueError("No central thoracic air region")
    ranked = sorted(candidates, key=lambda i: sizes[i], reverse=True)
    chosen = [i + 1 for i in ranked[:2] if sizes[i] >= 0.1 * sizes[ranked[0]]]
    joined = ndimage.binary_closing(np.isin(components, chosen), iterations=2)
    areas = joined.sum(axis=(1, 2))
    extent = np.flatnonzero(areas >= 0.05 * areas.max())
    joined[: extent[0]] = False
    joined[extent[-1] + 1 :] = False
    slices = [ndimage.binary_fill_holes(layer) for layer in joined]
    return np.asarray(slices, dtype=np.float32)


def lateral_partition(lung: Volume) -> Volume:
    occupied = np.nonzero(lung)
    if not occupied[0].size:
        raise ValueError("Empty lung mask")
    split = float(np.median(occupied[2]))
    x = np.arange(lung.shape[2])[None, None, :]
    lobes = []
    for side, count in ((x <= split, 3), (x > split, 2)):
        part = lung * side
        distribution = part.sum(axis=(1, 2)).cumsum()
        if distribution[-1] <= 0:
            raise ValueError("Lateral partition needs both sides")
        borders = np.searchsorted(distribution, np.arange(1, count) * distribution[-1] / count) + 1
        groups = np.searchsorted(borders, np.arange(len(lung)), side="right")
        for i in range(count):
            lobes.append(part * (groups == i)[:, None, None])
    return np.asarray(lobes, dtype=np.float32)


def localize(ct: Volume, box: NDArray[Any], mode: str, manual: Volume | None) -> Volume:
    if (
        box.shape != (2, 3)
        or np.any(box[0] < 0)
        or np.any(box[1] > ct.shape)
        or np.any(box[1] <= box[0])
        or not np.all(box == box.astype(int))
    ):
        raise ValueError("Invalid baseline lesion extent")
    crop = tuple(slice(int(start), int(stop)) for start, stop in zip(box[0], box[1], strict=True))
    selected = np.zeros_like(ct)
    if mode == "fixed":
        selected[crop] = 1
    elif mode == "read" and manual is not None:
        if manual.shape != ct.shape:
            raise ValueError("Lesion grid mismatch")
        selected[crop] = manual[crop]
    elif mode in ("read", "ct"):
        tissue = ct[crop] > -300
        regions, n = ndimage.label(tissue)
        if n:
            center = (np.asarray(regions.shape) - 1) / 2
            centroids = np.asarray(ndimage.center_of_mass(tissue, regions, np.arange(1, n + 1)))
            nearest = int(np.argmin(np.linalg.norm(centroids - center, axis=1))) + 1
            selected[crop] = regions == nearest
    else:
        raise ValueError("Unknown localization rule")
    return selected


def log_suv(suv: Volume) -> Volume:
    if not np.isfinite(suv).all() or suv.min() < 0:
        raise ValueError("PET input must be calibrated nonnegative SUV")
    return np.asarray(np.log1p(suv), dtype=np.float32)


def fit_quantiles(paths: Sequence[Path], quantiles: Sequence[float]) -> tuple[float, float]:
    if len(quantiles) != 2 or not 0 <= quantiles[0] < quantiles[1] <= 1:
        raise ValueError("Invalid PET quantiles")
    if len(paths) != len(set(paths)):
        raise ValueError("Each study may contribute once")
    with TemporaryFile() as storage:
        for file in paths:
            with np.load(file, allow_pickle=False) as source:
                if "pet" in source:
                    log_suv(source["pet"]).tofile(storage)
        if not storage.tell():
            raise ValueError("No training PET to estimate clipping limits")
        storage.flush()
        samples = np.memmap(storage, mode="r+", dtype=np.float32)
        lo, hi = np.quantile(samples, quantiles, overwrite_input=True)
        del samples
    if hi <= lo:
        raise ValueError("Constant PET training range")
    return float(lo), float(hi)


@dataclass(frozen=True)
class VolumeSet:
    ct: Tensor
    pet: Tensor | None
    masks: Tensor
    scale: float
    lateral: bool

    @property
    def localized(self) -> bool:
        return bool(self.masks[0].sum() > 0)


@dataclass(frozen=True)
class Processor:
    bounds: tuple[float, float] | None
    localization: str = "read"
    edge: int = 96
    spacing: float = 4.0

    def read(self, path: Path) -> VolumeSet:
        with np.load(path, allow_pickle=False) as source:
            ct = np.asarray(source["ct"], dtype=np.float32)
            if ct.ndim != 3 or len(source["spacing"]) != 3:
                raise ValueError("Require three voxel axes")
            spacing = tuple(float(v) for v in source["spacing"])
            center = source.get("center", (np.asarray(ct.shape) - 1) / 2)
            lattice = Lattice(
                ct.shape,
                (spacing[0], spacing[1], spacing[2]),
                (float(center[0]), float(center[1]), float(center[2])),
                self.edge,
                self.spacing,
            )
            scaled = lattice.apply(ct, -1000)
            normalized = (scaled.clip(-1000, 400) + 1000) / 1400
            pet = None
            if "pet" in source and self.bounds is not None:
                x = log_suv(source["pet"]).clip(*self.bounds)
                pet = torch.from_numpy(lattice.apply(x))
            lung = source["lung"].astype(np.float32) if "lung" in source else segment_lung(ct)
            if not np.any(lung):
                raise ValueError("No lung region")
            lateral = "lobes" not in source
            whole = lattice.apply(lung)
            if not whole.any():
                raise ValueError("Lung absent after resampling")
            if "box" not in source:
                masks = torch.zeros((7, *whole.shape), dtype=torch.float32)
                masks[-1] = torch.from_numpy(whole)
                return VolumeSet(torch.from_numpy(normalized), pet, masks, lattice.scale, lateral)
            lesion = localize(ct, source["box"], self.localization, source.get("lesion"))
            lobes = lateral_partition(lung) if lateral else source["lobes"].astype(np.float32)
            if lobes.shape != (5, *ct.shape):
                raise ValueError("Five lobe masks are required")
            if np.any(lobes.sum(0) > lung + 1e-4):
                raise ValueError("Lobar masks overlap or extend beyond the lung")
            pools = [lattice.apply(lesion)]
            pools.extend(lattice.apply(region) for region in lobes)
            pools.append(whole)
            if not pools[0].any():
                pools = [np.zeros_like(pools[-1]) for _ in range(6)] + [pools[-1]]
            masks = torch.from_numpy(np.stack(pools))
            return VolumeSet(torch.from_numpy(normalized), pet, masks, lattice.scale, lateral)


def center_pad(tensor: Tensor, edge: int) -> Tensor:
    sides = []
    for length in reversed(tensor.shape[-3:]):
        extra = edge - length
        if extra < 0:
            raise ValueError("Cannot truncate thoracic grid")
        sides.extend([extra // 2, extra - extra // 2])
    return F.pad(tensor, sides)


def stack_scans(items: Sequence[VolumeSet]) -> Scan:
    edge = max(item.ct.size(-1) for item in items)
    ct = torch.stack([center_pad(item.ct, edge) for item in items])[:, None]
    pet = torch.stack(
        [
            center_pad(item.pet if item.pet is not None else torch.zeros_like(item.ct), edge)
            for item in items
        ]
    )[:, None]
    masks = torch.stack([center_pad(item.masks, edge) for item in items])
    scan = Scan(ct, pet, masks, torch.tensor([item.pet is not None for item in items]))
    scan.validate()
    return scan


def uniform_batches(
    size: int, batch: int, seed: int, steps: int, rank: int = 0, world: int = 1
) -> Iterator[list[int]]:
    if batch < world or batch % world or size < batch or not 0 <= rank < world:
        raise ValueError("Batch must divide evenly across ranks and fit the roster")
    rng = np.random.default_rng(seed)
    queue: list[int] = []
    for _ in range(steps):
        if len(queue) < batch:
            remaining = set(queue)
            order = rng.permutation(size).tolist()
            queue.extend(i for i in order if i not in remaining)
            queue.extend(i for i in order if i in remaining)
        selected = queue[:batch]
        del queue[:batch]
        yield selected[rank::world]
