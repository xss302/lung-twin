from __future__ import annotations

from collections.abc import Callable

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.nn.functional import all_gather
from torch.nn import functional as F

from .anatomy import Encoded, Outcome, Scan, World, masked_scan


def global_batch(values: Tensor) -> Tensor:
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return values
    if values.requires_grad:
        gather: Callable[[Tensor], tuple[Tensor, ...]] = all_gather
        return torch.cat(gather(values.contiguous()), dim=0)
    output = [torch.empty_like(values) for _ in range(dist.get_world_size())]
    dist.all_gather(output, values.contiguous())
    return torch.cat(output, dim=0)


def weighted_mean(values: Tensor) -> Tensor | None:
    if not dist.is_initialized():
        return values.mean() if values.numel() else None
    stats = values.to(torch.float64 if values.dtype == torch.float64 else torch.float32)
    totals = torch.stack((stats.sum(), stats.new_tensor(stats.numel())))
    aggregate = global_batch(totals.unsqueeze(0)).sum(0)
    if aggregate[1] == 0:
        return None
    return aggregate[0] / aggregate[1]


def mask_blocks(scan: Scan, fraction: float, mode: str) -> Tensor:
    if not 0 < fraction < 1 or mode not in ("uniform", "lobar"):
        raise ValueError("Invalid masking scheme")
    shape = tuple(d // 16 for d in scan.ct.shape[-3:])
    noise = torch.rand((len(scan.ct), 1, *shape), device=scan.ct.device)
    if mode == "lobar":
        weight = F.avg_pool3d(scan.regions[:, 1:6], 16)
        order = torch.rand((len(noise), 5), device=noise.device).argsort(1)
        label = weight.argmax(1).flatten(1)
        rank = order.gather(1, label).reshape_as(noise)
        noise = noise + torch.where(weight.amax(1, keepdim=True) > 0, rank, 5)
    flat = noise.flatten(1)
    k = round(fraction * flat.shape[1])
    if k < 1 or k >= flat.shape[1]:
        raise ValueError("Mask must leave at least one visible and one hidden block")
    idx = flat.topk(k, largest=False).indices
    return torch.zeros_like(flat, dtype=torch.bool).scatter_(1, idx, True).view_as(noise)


def reconstruction(encoded: Encoded, scan: Scan, mask: Tensor) -> Tensor:
    errors = []
    if encoded.ct_mean is not None:
        target = F.avg_pool3d(scan.ct, 16)
        ct_error = weighted_mean((encoded.ct_mean[mask] - target[mask]).abs())
        if ct_error is not None:
            errors.append(ct_error)
    if encoded.pet_mean is not None:
        valid = mask & encoded.pet_present[:, None, None, None, None]
        reference = F.avg_pool3d(scan.pet, 16)
        pet_error = weighted_mean((encoded.pet_mean[valid] - reference[valid]).abs())
        if pet_error is not None:
            errors.append(pet_error)
    if not errors:
        raise ValueError("No observed modality")
    return torch.stack(errors).mean()


def contrast(encoded: Encoded, temperature: float) -> Tensor:
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    losses = []
    both = global_batch(encoded.valid & encoded.pet_present[:, None])
    ct = global_batch(encoded.ct_nodes)
    pet = global_batch(encoded.pet_nodes)
    for node in range(encoded.valid.shape[1]):
        keep = both[:, node]
        if not keep.any():
            continue
        c = ct[keep, node].float()
        p = pet[keep, node].float()
        logits = (c @ p.T) / temperature
        label = torch.arange(len(c), device=c.device)
        rows = F.cross_entropy(logits, label, reduction="none")
        columns = F.cross_entropy(logits.T, label, reduction="none")
        losses.append(0.5 * (rows + columns))
    return torch.cat(losses).mean() if losses else encoded.state.sum() * 0


def spatial(
    world: World,
    scan: Scan,
    fraction: float,
    placement: str,
    reconstruct: bool,
    weight: float,
    temperature: float,
) -> Tensor:
    independent = world.fusion in ("gated", "late")
    if not reconstruct and (weight <= 0 or not independent):
        raise ValueError("No spatial task remains")
    parts = []
    if reconstruct:
        hidden = mask_blocks(scan, fraction, placement)
        parts.append(reconstruction(world.encode(masked_scan(scan, hidden)), scan, hidden))
    if weight and independent:
        parts.append(weight * contrast(world.encode(scan), temperature))
    return torch.stack(parts).sum()


def latent_loss(student: Encoded, teacher: Encoded, registered: Tensor) -> Tensor:
    if registered.shape != student.valid.shape or registered.dtype != torch.bool:
        raise ValueError("Expected a per-node registration mask")
    usable = registered & student.valid & teacher.valid
    prediction = student.next_state[usable]
    truth = teacher.state.detach()[usable]
    mean = weighted_mean(1 - F.cosine_similarity(prediction, truth, dim=1))
    return prediction.sum() if mean is None else mean


def likelihood(out: Outcome, y: Tensor, dlco: Tensor, observed: Tensor, alpha: float) -> Tensor:
    if (
        alpha < 0
        or observed.dtype != torch.bool
        or observed.shape != dlco.shape
        or y.shape != out.y.shape
        or y.shape != dlco.shape
    ):
        raise ValueError("Invalid label mask, shape or weight")
    if not torch.isfinite(y).all() or not torch.isfinite(dlco[observed]).all():
        raise ValueError("Nonfinite observed target")
    u = (y - out.y) / out.sy
    metabolic = (out.sy.log() + 0.5 * u.square()).mean()
    if not alpha:
        return metabolic
    sd = out.sd[observed]
    conditional = sd * torch.sqrt(1 - out.rho.square())
    residual = (dlco[observed] - out.d[observed] - out.rho * sd * u[observed]) / conditional
    term = weighted_mean(conditional.log() + 0.5 * residual.square())
    if term is None:
        return metabolic
    return metabolic + alpha * (term + 0.02 * out.rho.square())


def conditional_moments(out: Outcome, dlco: Tensor, measured: Tensor) -> tuple[Tensor, Tensor]:
    if not measured.any() or not torch.isfinite(dlco[measured]).all():
        raise ValueError("Conditional comparison requires real DLCO")
    u = (dlco[measured] - out.d[measured]) / out.sd[measured]
    return out.y[measured] + out.rho * out.sy[measured] * u, out.sy[measured].square() * (
        1 - out.rho.square()
    )
