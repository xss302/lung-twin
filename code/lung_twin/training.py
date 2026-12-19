from __future__ import annotations

import argparse
import hashlib
import logging
import math
import os
import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch import distributed as dist
from torch import nn
from torch.amp.grad_scaler import GradScaler
from torch.nn.parallel import DistributedDataParallel

from . import PROTOCOL
from .anatomy import Readout, World, teacher_copy, update_teacher
from .comparisons import control_settings
from .development import validation
from .folds import (
    Batch,
    Split,
    Study,
    assemble,
    balanced_folds,
    load_roster,
    permute_reserve,
    shuffle_future,
)
from .objectives import latent_loss, likelihood, spatial
from .sources import atomic, digest, save_json
from .volumes import Processor, fit_quantiles, uniform_batches

LOG = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def settings(overrides: Sequence[str] = ()) -> DictConfig:
    base = OmegaConf.load(PROTOCOL)
    if not isinstance(base, DictConfig):
        raise TypeError("Configuration must be a mapping")
    OmegaConf.set_struct(base, True)
    base.merge_with_dotlist(list(overrides))
    e = base.engineering
    p = base.reported
    if p.spatial_batch < 1 or min(e.temporal_batch, e.head_batch) < 1:
        raise ValueError("Batch sizes must be positive")
    if e.future not in {"registered", "shuffle", "static", "no_loss", "no_ema"}:
        raise ValueError("Unknown temporal objective")
    if e.supervision not in {"paired", "permuted"}:
        raise ValueError("Unknown label control")
    if p.block != 16 or p.reference_edge % 16 or not 0 < p.mask_fraction < 1:
        raise ValueError("Invalid patch geometry")
    if (
        min(p.head_epochs, p.spatial_epochs, p.temporal_epochs, p.initializations) < 1
        or not 0 <= p.warmup < p.spatial_epochs
    ):
        raise ValueError("Invalid stage duration")
    if not e.reconstruct and (not p.contrast_weight or e.fusion not in {"gated", "late"}):
        raise ValueError("No spatial objective")
    return base


def create_world(config: DictConfig) -> World:
    e = config.engineering
    return World(e.fusion, e.graph, e.dependence, e.include_suv, e.future in {"static", "no_loss"})


@dataclass(frozen=True)
class Worker:
    device: torch.device
    rank: int = 0
    count: int = 1

    def synchronize(self) -> None:
        if self.count > 1:
            dist.barrier()

    def average(self, loss: Tensor) -> float:
        value = loss.detach().float().clone()
        if self.count > 1:
            dist.all_reduce(value)
            value /= self.count
        return float(value)


@contextmanager
def workers() -> Iterator[Worker]:
    n = int(os.getenv("WORLD_SIZE", "1"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if n > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        yield Worker(device, dist.get_rank() if n > 1 else 0, n)
    finally:
        if n > 1:
            dist.destroy_process_group()


@dataclass(frozen=True)
class Phase:
    name: str
    epochs: int
    batch: int
    rate: float
    decay: float
    seed: int
    repeat: int = 0

    @property
    def label(self) -> str:
        return f"{self.name}-{self.repeat}"

    def lr(self, epoch: int, warmup: int) -> float:
        if not 0 <= epoch < self.epochs:
            raise ValueError("Epoch outside stage")
        if self.name != "spatial":
            return self.rate
        if epoch < warmup:
            return self.rate * (epoch + 1) / warmup
        progress = (epoch - warmup) / max(self.epochs - warmup - 1, 1)
        return self.rate * (1 + math.cos(math.pi * progress)) / 2


def curriculum(config: DictConfig) -> list[Phase]:
    p = config.reported
    e = config.engineering
    stages = []
    if not e.initialize_only:
        stages.append(
            Phase(
                "spatial", p.spatial_epochs, p.spatial_batch, p.spatial_lr, p.spatial_decay, e.seed
            )
        )
        if e.future != "static":
            stages.append(
                Phase(
                    "temporal",
                    p.temporal_epochs,
                    e.temporal_batch,
                    p.temporal_lr,
                    e.later_decay,
                    e.seed + 1,
                )
            )
    for i in range(p.initializations):
        stages.append(
            Phase("head", p.head_epochs, e.head_batch, p.head_lr, e.later_decay, e.seed + i + 2, i)
        )
    return stages


class StageObjective(nn.Module):
    def __init__(self, world: World, phase: Phase, config: DictConfig):
        super().__init__()
        self.world = world
        self.phase = phase
        self.config = config
        self.teacher = (
            teacher_copy(world)
            if phase.name == "temporal" and config.engineering.future != "no_loss"
            else None
        )
        if phase.name == "head":
            world.requires_grad_(False)
            world.head = Readout(config.engineering.dependence, config.engineering.include_suv).to(
                next(world.parameters()).device
            )
        else:
            world.head.requires_grad_(False)
            for module in (world.gate, world.message, world.norm, world.transition, world.late):
                if module is not None:
                    module.requires_grad_(
                        phase.name == "temporal" and config.engineering.future != "no_loss"
                    )

    def forward(self, batch: Batch) -> Tensor:
        e = self.config.engineering
        p = self.config.reported
        if self.phase.name == "head":
            with torch.no_grad():
                frozen = self.world.encode(batch.baseline)
            out = self.world.head(frozen, batch.start)
            return likelihood(out, batch.target, batch.reserve, batch.measured, p.alpha)
        space = spatial(
            self.world,
            batch.baseline,
            p.mask_fraction,
            e.mask_placement,
            e.reconstruct,
            p.contrast_weight,
            p.temperature,
        )
        if self.phase.name == "spatial":
            return space
        loss = space * float(p.spatial_retention)
        if self.teacher is not None:
            if batch.followup is None:
                raise ValueError("Missing temporal target")
            with torch.no_grad():
                truth = self.teacher.encode(batch.followup)
            prediction = self.world.encode(batch.baseline)
            loss = loss + latent_loss(prediction, truth, batch.registered)
        return loss

    def update(self) -> None:
        if self.teacher is not None:
            decay = (
                0 if self.config.engineering.future == "no_ema" else self.config.reported.momentum
            )
            update_teacher(self.teacher, self.world, decay)


class Engine:
    def __init__(self, objective: StageObjective, worker: Worker):
        self.objective = objective
        self.worker = worker
        self.phase = objective.phase
        self.module: nn.Module = objective
        if worker.count > 1:
            devices = [worker.device.index] if worker.device.type == "cuda" else None
            self.module = DistributedDataParallel(
                objective, device_ids=devices, find_unused_parameters=True
            )
        self.variables = [p for p in objective.world.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            self.variables, lr=self.phase.rate, weight_decay=self.phase.decay
        )
        self.amp = bool(objective.config.engineering.mixed_precision)
        self.scaler = GradScaler(
            worker.device.type, enabled=self.amp and worker.device.type == "cuda"
        )
        self.steps = 0

    def train_batch(self, batch: Batch) -> tuple[float, float]:
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.worker.device.type, enabled=self.amp):
            loss = self.module(batch)
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite stage loss")
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        clip = (
            self.objective.config.reported.clip_norm if self.phase.name == "temporal" else math.inf
        )
        norm = nn.utils.clip_grad_norm_(self.variables, clip, error_if_nonfinite=True)
        if not any(p.grad is not None for p in self.variables):
            raise ArithmeticError("No active objective")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.objective.update()
        self.steps += 1
        return self.worker.average(loss), float(norm)

    def store(self, path: Path, epoch: int, signature: str, history: list[float]) -> None:
        if self.worker.rank == 0:
            state = {
                "stage": self.phase.label,
                "epoch": epoch,
                "steps": self.steps,
                "seed": self.phase.seed,
                "signature": signature,
                "objective": self.objective.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "amp": self.scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "history": history,
                "device_rng": (
                    torch.cuda.get_rng_state() if self.worker.device.type == "cuda" else None
                ),
            }
            with atomic(path) as tmp:
                torch.save(state, tmp)
        self.worker.synchronize()

    def restore(self, path: Path, signature: str) -> tuple[int, list[float]]:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (
            data["signature"] != signature
            or data["stage"] != self.phase.label
            or data["seed"] != self.phase.seed
        ):
            raise ValueError("State does not match experiment")
        set_seed(data["seed"])
        self.objective.load_state_dict(data["objective"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.scaler.load_state_dict(data["amp"])
        self.steps = data["steps"]
        torch.set_rng_state(data["torch_rng"])
        if self.worker.device.type == "cuda" and data["device_rng"] is not None:
            torch.cuda.set_rng_state(data["device_rng"])
        return int(data["epoch"]), list(data["history"])


def schedule_rows(
    split: Split, phase: Phase, config: DictConfig, processor: Processor
) -> tuple[list[Study], int]:
    rows = list(split.training)
    e = config.engineering
    if phase.name == "spatial":
        maximum = len(rows) + len(split.spatial_only)
        if e.include_c:
            rows.extend(split.spatial_only)
    else:
        rows = [row for row in rows if processor.read(row.baseline).localized]
        if phase.name == "temporal":
            rows = [row for row in rows if row.future is not None]
            if e.future == "shuffle":
                rows = shuffle_future(rows, phase.seed)
        elif e.supervision == "permuted":
            rows = permute_reserve(rows, e.seed)
        maximum = len(rows)
    if len(rows) < phase.batch:
        raise ValueError("Insufficient distinct participants for a full batch")
    return rows, math.ceil(maximum / phase.batch)


def run_phase(
    world: World,
    phase: Phase,
    rows: list[Study],
    steps: int,
    config: DictConfig,
    processor: Processor,
    worker: Worker,
    destination: Path,
    signature: str,
    resume: bool,
) -> list[float]:
    set_seed(phase.seed)
    engine = Engine(StageObjective(world, phase, config), worker)
    path = destination / (phase.label + ".pt")
    history: list[float] = []
    start = 0
    if path.exists():
        if not resume:
            raise FileExistsError("Existing training state. Choose a new run or resume.")
        start, history = engine.restore(path, signature)
    for epoch in range(start, phase.epochs):
        seed = phase.seed + epoch * 1009
        set_seed(seed + worker.rank)
        for group in engine.optimizer.param_groups:
            group["lr"] = phase.lr(epoch, config.reported.warmup)
        batches = uniform_batches(len(rows), phase.batch, seed, steps, worker.rank, worker.count)
        losses = []
        scale_max = 0.0
        for selected in batches:
            batch = assemble([rows[i] for i in selected], processor, phase.name, worker.device)
            scale_max = max(scale_max, float(batch.scale.max()))
            loss, _ = engine.train_batch(batch)
            losses.append(loss)
        history.append(sum(losses) / len(losses))
        engine.store(path, epoch + 1, signature, history)
        if not worker.rank:
            LOG.info(
                "%s epoch %d loss %.6g maximum local grid scale %.3f",
                phase.label,
                epoch + 1,
                history[-1],
                scale_max,
            )
    return history


def train_fold(
    config: DictConfig, roster: Path, index: int, output: Path, worker: Worker, resume: bool = False
) -> dict[str, Any]:
    e = config.engineering
    p = config.reported
    if not 0 <= index < p.folds:
        raise ValueError("Unknown fold")
    split = balanced_folds(load_roster(roster), p.folds, e.seed)[index]
    spatial_source = split.training + (split.spatial_only if e.include_c else ())
    bounds = (
        None
        if e.fusion == "ct"
        else fit_quantiles([x.baseline for x in spatial_source], e.pet_quantiles)
    )
    process = Processor(bounds, e.localization, p.reference_edge, p.grid_mm)
    set_seed(e.seed)
    world = create_world(config).to(worker.device)
    run = output / f"fold-{index}"
    signature = hashlib.sha256(
        (digest(roster) + str(index) + OmegaConf.to_yaml(config) + str(worker.count)).encode()
    ).hexdigest()
    record: dict[str, Any] = {
        "fold": index,
        "seed": e.seed,
        "signature": signature,
        "limits": bounds,
        "phases": {},
    }
    for phase in curriculum(config):
        rows, steps = schedule_rows(split, phase, config, process)
        values = run_phase(
            world, phase, rows, steps, config, process, worker, run, signature, resume
        )
        report: dict[str, Any] = {
            "epochs": len(values),
            "steps_per_epoch": steps,
            "final_objective": values[-1],
            "seed": phase.seed,
        }
        if phase.name == "head":
            set_seed(e.seed)
            report["validation"] = validation(
                world, split.validation, process, config, worker.device
            )
        record["phases"][phase.label] = report
        worker.synchronize()
    if worker.rank == 0:
        save_json(run / "fold.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Three-stage training with D1 development folds")
    parser.add_argument("roster", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--control", choices=list(control_settings()))
    args = parser.parse_args()
    config = settings(control_settings().get(args.control, []) + args.set)
    logging.basicConfig(level=logging.INFO)
    indices = [args.fold] if args.fold is not None else list(range(config.reported.folds))
    with workers() as worker:
        for index in indices:
            train_fold(config, args.roster, index, args.output, worker, args.resume)


if __name__ == "__main__":
    main()
