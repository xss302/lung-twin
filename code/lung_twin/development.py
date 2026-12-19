from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import log
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor

from . import PROTOCOL
from .anatomy import Encoded, Outcome, World, masked_scan
from .comparisons import Features, roi_features, tabular_controls
from .folds import Study, balanced_folds, load_roster
from .objectives import conditional_moments, likelihood, mask_blocks, reconstruction
from .scores import effective_rank, retrieval
from .sources import save_json
from .volumes import Processor, fit_quantiles, stack_scans


def features(rows: Sequence[Study], processor: Processor) -> Features:
    clinical = []
    regions = []
    observed = []
    groups = []
    for row in rows:
        if row.partition != "D1" or row.peak is None or row.outcome is None:
            raise ValueError("Tabular development requires paired D1 measurements")
        image = processor.read(row.baseline)
        if not image.localized:
            continue
        clinical.append([log(row.peak)])
        regions.append(roi_features(image, processor.spacing))
        observed.append(log(row.outcome))
        groups.append(row.person)
    if not regions:
        raise ValueError("No eligible ROI")
    return Features(np.asarray(clinical), np.stack(regions), np.asarray(observed), tuple(groups))


def comparator_folds(roster: Path, protocol: DictConfig) -> dict[str, Any]:
    p = protocol.reported
    e = protocol.engineering
    splits = balanced_folds(load_roster(roster), p.folds, e.seed)
    totals: dict[str, float] = {}
    results = []
    n = 0
    for split in splits:
        spatial = split.training + (split.spatial_only if e.include_c else ())
        limits = fit_quantiles([row.baseline for row in spatial], e.pet_quantiles)
        prepare = Processor(limits, e.localization, p.reference_edge, p.grid_mm)
        development = features(split.training, prepare)
        validation = features(split.validation, prepare)
        errors = tabular_controls(development, validation, e.seed)
        count = len(validation.groups)
        n += count
        for key, value in errors.items():
            totals[key] = totals.get(key, 0.0) + count * value
        results.append({"n": count, "mae": errors})
    return {"folds": results, "n": n, "mae": {k: v / n for k, v in totals.items()}}


@dataclass
class CrossModal:
    ct: list[Tensor] = field(default_factory=list)
    pet: list[Tensor] = field(default_factory=list)
    valid: list[Tensor] = field(default_factory=list)
    states: list[Tensor] = field(default_factory=list)

    def add(self, encoded: Encoded) -> None:
        self.ct.append(encoded.ct_nodes.cpu())
        self.pet.append(encoded.pet_nodes.cpu())
        self.valid.append((encoded.valid & encoded.pet_present[:, None]).cpu())
        self.states.append(encoded.state[encoded.valid].cpu())

    def summary(self, dual: bool) -> dict[str, float]:
        if not self.states:
            raise ValueError("Missing feature observations")
        all_states = torch.cat(self.states).numpy()
        report = {"effective_rank": effective_rank(all_states)}
        if dual:
            c = torch.cat(self.ct).numpy()
            p = torch.cat(self.pet).numpy()
            valid = torch.cat(self.valid).numpy()
            weights = []
            scores = []
            for node in range(valid.shape[1]):
                include = valid[:, node]
                if include.sum() >= 2:
                    scores.append(retrieval(c[include, node], p[include, node]))
                    weights.append(include.sum())
            if weights:
                report["retrieval"] = float(np.average(scores, weights=weights))
        return report


def merge_outcomes(rows: Sequence[Outcome]) -> Outcome:
    if not rows:
        raise ValueError("No held-out labels")
    y = torch.cat([r.y for r in rows])
    sy = torch.cat([r.sy for r in rows])
    d = torch.cat([r.d for r in rows])
    sd = torch.cat([r.sd for r in rows])
    if not all(torch.equal(row.rho, rows[0].rho) for row in rows):
        raise ValueError("Mixed observation heads")
    return Outcome(y, sy, d, sd, rows[0].rho)


def outcome_metrics(
    rows: Sequence[Outcome], labels: list[float], reserve: list[float], alpha: float
) -> dict[str, float]:
    moments = merge_outcomes(rows)
    target = moments.y.new_tensor(labels)
    gas = moments.d.new_tensor(reserve)
    seen = torch.isfinite(gas)
    objective = likelihood(moments, target, gas, seen, alpha)
    metrics = {
        "n": len(labels),
        "mae": float((target - moments.y).abs().mean()),
        "masked_objective": float(objective),
        "measured": int(seen.sum()),
    }
    if seen.any():
        mean, var = conditional_moments(moments, gas, seen)
        metrics["observed_only_marginal_mae"] = float((target[seen] - moments.y[seen]).abs().mean())
        metrics["observed_only_conditional_mae"] = float((target[seen] - mean).abs().mean())
        metrics["conditional_variance"] = float(var.mean())
    return metrics


@torch.no_grad()
def validation(
    world: World,
    rows: Sequence[Study],
    processor: Processor,
    config: DictConfig,
    device: torch.device,
) -> dict[str, float]:
    response = []
    y = []
    gas = []
    reconstructions = []
    scales = []
    lateral = 0
    nodes = CrossModal()
    p = config.reported
    e = config.engineering
    for row in rows:
        if row.partition != "D1" or row.peak is None or row.outcome is None:
            raise ValueError("Only D1 held-out development rows are allowed")
        volume = processor.read(row.baseline)
        scales.append(volume.scale)
        lateral += int(volume.lateral)
        scan = stack_scans([volume]).to(device)
        encoded = world.encode(scan)
        nodes.add(encoded)
        if e.reconstruct:
            hidden = mask_blocks(scan, p.mask_fraction, e.mask_placement)
            masked = world.encode(masked_scan(scan, hidden))
            reconstructions.append(float(reconstruction(masked, scan, hidden)))
        if volume.localized:
            response.append(world.head(encoded, scan.ct.new_tensor([log(row.peak)])))
            y.append(log(row.outcome))
            gas.append(float("nan") if row.reserve is None else row.reserve)
    report = outcome_metrics(response, y, gas, p.alpha)
    report.update(nodes.summary(world.fusion in ("gated", "late")))
    if reconstructions:
        report["masked_l1"] = float(np.mean(reconstructions))
    report["maximum_scale"] = max(scales)
    report["lateral_count"] = lateral
    report["spatial_only"] = len(rows) - len(response)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate inner-tuned baseline regressors on D1 folds"
    )
    parser.add_argument("roster", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocol = OmegaConf.load(PROTOCOL)
    if not isinstance(protocol, DictConfig):
        raise TypeError("Invalid protocol mapping")
    save_json(args.output, comparator_folds(args.roster, protocol))


if __name__ == "__main__":
    main()
