from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Scan:
    ct: Tensor
    pet: Tensor
    regions: Tensor
    available: Tensor

    def validate(self) -> None:
        n = len(self.ct)
        if self.ct.ndim != 5 or self.ct.shape[1] != 1 or self.pet.shape != self.ct.shape:
            raise ValueError("Expected paired single-channel volumes")
        if (
            self.regions.shape != (n, 7, *self.ct.shape[2:])
            or self.available.shape != (n,)
            or self.available.dtype != torch.bool
        ):
            raise ValueError("Expected seven masks and PET availability")
        if any(d % 16 for d in self.ct.shape[2:]):
            raise ValueError("Spatial dimensions must contain complete blocks")
        if not torch.isfinite(self.ct).all() or not torch.isfinite(self.pet[self.available]).all():
            raise ValueError("Nonfinite image")
        if not ((self.regions >= 0) & (self.regions <= 1)).all():
            raise ValueError("Invalid regional occupancy")

    def to(self, device: torch.device) -> Scan:
        return Scan(*(t.to(device) for t in (self.ct, self.pet, self.regions, self.available)))


class Encoded(NamedTuple):
    state: Tensor
    next_state: Tensor
    ct_nodes: Tensor
    pet_nodes: Tensor
    ct_mean: Tensor | None
    pet_mean: Tensor | None
    valid: Tensor
    pet_present: Tensor


class Outcome(NamedTuple):
    y: Tensor
    sy: Tensor
    d: Tensor
    sd: Tensor
    rho: Tensor


def branch(input_channels: int) -> nn.Sequential:
    layers = []
    previous = input_channels
    for width in (16, 32, 64, 96):
        layers.append(
            nn.Sequential(
                nn.Conv3d(previous, width, 3, 2, 1, bias=False), nn.GroupNorm(8, width), nn.SiLU()
            )
        )
        previous = width
    return nn.Sequential(*layers)


def occupancy(regions: Tensor) -> tuple[Tensor, Tensor]:
    lesion, lobes, lung = regions[:, :1], regions[:, 1:6], regions[:, 6:]
    overlap = (lesion * lobes).flatten(2).sum(-1)
    areas = torch.cat([lesion, lobes * (1 - lesion), lung], 1)
    weights = F.avg_pool3d(areas, 16, 16).flatten(2)
    return weights, overlap / overlap.sum(1, keepdim=True).clamp_min(1e-12)


def pool(grid: Tensor, weights: Tensor) -> Tensor:
    volume = weights.sum(-1, keepdim=True)
    fractions = weights / volume.clamp_min(1e-12)
    return fractions.to(grid.dtype) @ grid.flatten(2).transpose(1, 2)


def graph(overlap: Tensor, valid: Tensor, mode: str) -> Tensor:
    n = len(overlap)
    matrix = torch.eye(7, device=overlap.device, dtype=overlap.dtype).repeat(n, 1, 1)
    if mode == "identity":
        return matrix
    if mode == "rewire":
        overlap = overlap.roll(1, 1)
    if mode != "no_lung":
        matrix[:, 6, :] = 1
        matrix[:, :, 6] = 1
    matrix[:, 0, 1:6] = overlap
    matrix[:, 1:6, 0] = overlap
    matrix *= valid[:, None, :] * valid[:, :, None]
    return matrix / matrix.sum(2, keepdim=True).clamp_min(1)


class Readout(nn.Module):
    def __init__(self, dependence: str = "shared", include_suv: bool = True):
        super().__init__()
        if dependence not in ("shared", "independent", "zero"):
            raise ValueError("Unknown residual dependence")
        self.reduce = nn.Linear(96, 8)
        self.separate = nn.Linear(96, 8) if dependence == "independent" else None
        self.metabolic = nn.Linear(17 if include_suv else 16, 2)
        self.diffusion = nn.Linear(8, 2)
        self.include_suv = include_suv
        self.eta = nn.Parameter(torch.zeros(()), requires_grad=dependence == "shared")

    def forward(self, features: Encoded, log_peak: Tensor) -> Outcome:
        z = features.state
        lesion = self.reduce(features.next_state[:, 0])
        lobes = self.reduce(z[:, 1:6]).mean(1)
        lung = (
            z[:, 6]
            if features.valid[:, 6].all()
            else torch.where(features.valid[:, 6, None], z[:, 6], z[:, 1:6].mean(1))
        )
        reserve = self.reduce(lung) if self.separate is None else self.separate(lung)
        inputs = [lesion, lobes]
        if self.include_suv:
            inputs.append(log_peak.reshape(-1, 1))
        y, ay = self.metabolic(torch.cat(inputs, 1)).unbind(1)
        d, ad = self.diffusion(reserve).unbind(1)
        return Outcome(y, 0.05 + F.softplus(ay), d, 0.05 + F.softplus(ad), 0.95 * self.eta.tanh())


class World(nn.Module):
    def __init__(
        self,
        fusion: str = "gated",
        assignment: str = "anatomy",
        dependence: str = "shared",
        include_suv: bool = True,
        static: bool = False,
    ):
        super().__init__()
        if fusion not in ("gated", "ct", "pet", "early", "late"):
            raise ValueError("Unknown image branch")
        if assignment not in ("anatomy", "identity", "rewire", "no_lung", "absent"):
            raise ValueError("Unknown graph")
        self.fusion = fusion
        self.assignment = assignment
        self.ct = branch(2 if fusion == "early" else 1) if fusion != "pet" else None
        self.pet = branch(1) if fusion not in ("ct", "early") else None
        self.ct_recon = nn.Conv3d(96, 1, 1) if self.ct is not None else None
        self.pet_recon = nn.Conv3d(96, 1, 1) if fusion != "ct" else None
        self.gate = nn.Linear(192, 96) if fusion == "gated" else None
        self.late = nn.Linear(192, 96) if fusion == "late" else None
        self.message = nn.Linear(96, 96, bias=False) if assignment != "absent" else None
        self.norm = nn.LayerNorm(96)
        self.transition = (
            None
            if static
            else nn.Sequential(
                nn.Linear(96 if assignment == "absent" else 192, 32), nn.SiLU(), nn.Linear(32, 96)
            )
        )
        self.head = Readout(dependence, include_suv)

    def encode(self, scan: Scan) -> Encoded:
        weights, overlap = occupancy(scan.regions)
        valid = weights.sum(2) > 0
        if self.assignment == "no_lung":
            valid[:, 6] = False
        present = scan.available if self.fusion != "ct" else torch.zeros_like(scan.available)
        if self.fusion == "pet" and not present.all():
            raise ValueError("PET-only comparator requires PET")
        selector = present.view(-1, 1, 1, 1, 1)
        pet = torch.where(selector, scan.pet, 0.0)
        inputs = torch.cat([scan.ct, pet], 1) if self.fusion == "early" else scan.ct
        cgrid = self.ct(inputs) if self.ct is not None else None
        pgrid = self.pet(pet) if self.pet is not None else None
        if self.fusion == "early":
            pgrid = cgrid
        zero = weights.new_zeros(len(weights), 7, 96)
        c = pool(cgrid, weights) if cgrid is not None else zero
        p = pool(pgrid, weights) * present[:, None, None] if pgrid is not None else zero
        if self.gate is not None:
            fused = c + torch.sigmoid(self.gate(torch.cat((c, p), 2))) * p
        elif self.late is not None:
            fused = torch.where(present[:, None, None], self.late(torch.cat((c, p), 2)), c)
        else:
            fused = p if self.fusion == "pet" else c
        if self.message is not None:
            edges = graph(overlap, valid, self.assignment)
            fused = fused + self.message(edges @ fused)
        state = self.norm(fused) * valid.unsqueeze(-1)
        future = state
        if self.transition is not None:
            dynamic = torch.cat([state, edges @ state], 2) if self.message is not None else state
            future = state + self.transition(dynamic) * valid.unsqueeze(-1)
        cx = self.ct_recon(cgrid) if self.ct_recon is not None else None
        px = self.pet_recon(pgrid) if self.pet_recon is not None else None
        return Encoded(state, future, c, p, cx, px, valid, present)

    def forward(self, scan: Scan, log_peak: Tensor) -> tuple[Encoded, Outcome]:
        encoded = self.encode(scan)
        return encoded, self.head(encoded, log_peak)


def teacher_copy(student: World) -> World:
    return deepcopy(student).eval().requires_grad_(False)


@torch.no_grad()
def update_teacher(teacher: World, student: World, decay: float) -> None:
    if teacher is student or not 0 <= decay < 1:
        raise ValueError("Invalid teacher update")
    for fixed, learning in zip(teacher.parameters(), student.parameters(), strict=True):
        if fixed.requires_grad or fixed.grad is not None:
            raise ValueError("Teacher must be detached")
        fixed.lerp_(learning.detach(), 1 - decay)


def masked_scan(scan: Scan, mask: Tensor) -> Scan:
    voxel = mask
    for dim in (2, 3, 4):
        voxel = voxel.repeat_interleave(16, dim)
    return replace(scan, ct=scan.ct.masked_fill(voxel, 0), pet=scan.pet.masked_fill(voxel, 0))
