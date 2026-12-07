# SPDX-License-Identifier: MIT
"""Formal Setting-1 heatmap objective.

Paper mapping: Main Sec. 4.6 and Supplement Sec. E.2.

The implementation contains exactly the four terms reported in the
supplement: focal Tversky, region-balanced BCE, local Smooth-L1, and area
calibration. It never reads a 2D mask or an evaluation metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class HeatmapLossConfig:
    """Coefficients of the Setting-1 heatmap loss in Supplement Sec. E.2."""

    region_threshold: float = 0.1
    tversky_weight: float = 1.0
    tversky_alpha: float = 0.75
    tversky_beta: float = 0.25
    tversky_gamma: float = 1.0
    region_bce_weight: float = 0.35
    soft_reg_weight: float = 0.20
    soft_reg_threshold: float = 0.02
    area_weight: float = 0.15
    eps: float = 1e-6


def _valid_mask_like(
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    if valid_mask is None:
        return torch.ones_like(target, dtype=torch.float32)
    if valid_mask.shape != target.shape:
        raise ValueError("valid_mask must have the same shape as target")
    return valid_mask.float()


def soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Soft Dice loss used by the CSB supervision term."""

    prediction = torch.sigmoid(logits).float()
    target = target.float().clamp(0.0, 1.0)
    mask = _valid_mask_like(target, valid_mask)
    prediction = prediction * mask
    target = target * mask
    dimensions = tuple(range(1, prediction.ndim))
    intersection = (prediction * target).sum(dim=dimensions)
    denominator = prediction.sum(dim=dimensions) + target.sum(dim=dimensions)
    return 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()


def focal_tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    alpha: float,
    beta: float,
    gamma: float,
    eps: float,
) -> torch.Tensor:
    prediction = torch.sigmoid(logits).float()
    target = target.float().clamp(0.0, 1.0)
    mask = _valid_mask_like(target, valid_mask)
    prediction = prediction * mask
    target = target * mask
    dimensions = tuple(range(1, prediction.ndim))
    true_positive = (prediction * target).sum(dim=dimensions)
    false_positive = (prediction * (1.0 - target) * mask).sum(dim=dimensions)
    false_negative = ((1.0 - prediction) * target).sum(dim=dimensions)
    score = (true_positive + eps) / (
        true_positive
        + float(alpha) * false_positive
        + float(beta) * false_negative
        + eps
    )
    return (1.0 - score).clamp_min(0.0).pow(float(gamma)).mean()


def balanced_region_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    eps: float,
) -> torch.Tensor:
    target = target.float().clamp(0.0, 1.0)
    mask = _valid_mask_like(target, valid_mask)
    dimensions = tuple(range(1, target.ndim))
    positive = (target * mask).sum(dim=dimensions, keepdim=True)
    negative = ((1.0 - target) * mask).sum(dim=dimensions, keepdim=True)
    total = (positive + negative).clamp_min(eps)
    positive_weight = (negative / total).clamp_min(0.05)
    negative_weight = (positive / total).clamp_min(0.05)
    weights = (target * positive_weight + (1.0 - target) * negative_weight) * mask
    pointwise = F.binary_cross_entropy_with_logits(
        logits,
        target,
        reduction="none",
    )
    return (pointwise * weights).sum() / weights.sum().clamp_min(eps)


def local_soft_regression_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    threshold: float,
    eps: float,
) -> torch.Tensor:
    prediction = torch.sigmoid(logits).float()
    target = target.float().clamp(0.0, 1.0)
    mask = _valid_mask_like(target, valid_mask)
    local_mask = (target > float(threshold)).float() * mask
    pointwise = F.smooth_l1_loss(
        prediction,
        target,
        reduction="none",
    )
    return (pointwise * local_mask).sum() / local_mask.sum().clamp_min(eps)


def area_calibration_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    eps: float,
) -> torch.Tensor:
    prediction = torch.sigmoid(logits).float()
    target = target.float().clamp(0.0, 1.0)
    mask = _valid_mask_like(target, valid_mask)
    dimensions = tuple(range(1, prediction.ndim))
    denominator = mask.sum(dim=dimensions).clamp_min(eps)
    prediction_area = (prediction * mask).sum(dim=dimensions) / denominator
    target_area = (target * mask).sum(dim=dimensions) / denominator
    return F.smooth_l1_loss(prediction_area, target_area)


def point_heatmap_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    cfg: HeatmapLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the exact Setting-1 heatmap objective."""

    cfg = cfg or HeatmapLossConfig()
    target = target.float().clamp(0.0, 1.0)
    target_region = (target >= float(cfg.region_threshold)).float()
    tversky = focal_tversky_loss(
        logits,
        target_region,
        valid_mask,
        alpha=cfg.tversky_alpha,
        beta=cfg.tversky_beta,
        gamma=cfg.tversky_gamma,
        eps=cfg.eps,
    )
    region_bce = balanced_region_bce_loss(
        logits,
        target_region,
        valid_mask,
        eps=cfg.eps,
    )
    local = local_soft_regression_loss(
        logits,
        target,
        valid_mask,
        threshold=cfg.soft_reg_threshold,
        eps=cfg.eps,
    )
    area = area_calibration_loss(
        logits,
        target_region,
        valid_mask,
        eps=cfg.eps,
    )
    total = (
        cfg.tversky_weight * tversky
        + cfg.region_bce_weight * region_bce
        + cfg.soft_reg_weight * local
        + cfg.area_weight * area
    )
    return total, {
        "loss_total": total.detach(),
        "loss_tversky": tversky.detach(),
        "loss_region_bce": region_bce.detach(),
        "loss_soft_reg": local.detach(),
        "loss_area": area.detach(),
    }

def surface_target(
    point_xyz: torch.Tensor,
    surface_xyz: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        nearest = torch.cdist(
            surface_xyz.float(),
            point_xyz.float(),
        ).argmin(dim=-1)
        return torch.gather(target, 1, nearest)


def router_supervision_loss(
    output: dict[str, torch.Tensor],
    scores: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    gate_weight: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Contact-distribution cross-entropy plus soft gate BCE."""

    attention = output["aff_attention"].float()
    gates = output["patch_gate"].float()
    count = min(attention.shape[1], scores.shape[1])
    attention = attention[:, :count]
    gates = gates[:, :count]
    scores = scores[:, :count].float().detach().clamp(0.0, 1.0)
    valid = valid_mask[:, :count].bool()
    empty = ~valid.any(dim=1)
    if empty.any():
        valid = valid.clone()
        valid[empty] = True
    scores = scores.masked_fill(~valid, 0.0)
    mass = scores.sum(dim=1, keepdim=True)
    uniform = valid.float() / valid.float().sum(
        dim=1,
        keepdim=True,
    ).clamp_min(1.0)
    target_distribution = torch.where(
        mass > eps,
        scores / mass.clamp_min(eps),
        uniform,
    )
    attention = attention.masked_fill(~valid, 0.0)
    attention = attention / attention.sum(
        dim=1,
        keepdim=True,
    ).clamp_min(eps)
    distribution_loss = (
        -(target_distribution * attention.clamp_min(eps).log()).sum(dim=1).mean()
    )
    gate_loss = F.binary_cross_entropy(
        gates[valid].clamp(eps, 1.0 - eps),
        scores[valid],
    )
    total = distribution_loss + float(gate_weight) * gate_loss
    return total, {
        "route_distribution": distribution_loss.detach(),
        "route_gate": gate_loss.detach(),
    }


def auxiliary_and_binding_losses(
    output: dict[str, Any],
    xyz: torch.Tensor,
    target: torch.Tensor,
    loss_config: HeatmapLossConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    p2_target = surface_target(
        xyz,
        output["points"]["p2"],
        target,
    )
    p3_target = surface_target(
        xyz,
        output["points"]["p3"],
        target,
    )
    auxiliary = target.new_zeros(())
    if "aux_logits" in output:
        p2_loss, _ = point_heatmap_loss(
            output["aux_logits"]["p2"],
            p2_target,
            cfg=loss_config,
        )
        p3_loss, _ = point_heatmap_loss(
            output["aux_logits"]["p3"],
            p3_target,
            cfg=loss_config,
        )
        auxiliary = p2_loss + p3_loss
    binding = target.new_zeros(())
    if "binding" in output:
        p2_logits = output["binding"]["p2_surface_logits"]
        p3_logits = output["binding"]["p3_surface_logits"]
        binding = (
            F.binary_cross_entropy_with_logits(
                p2_logits,
                p2_target,
            )
            + F.binary_cross_entropy_with_logits(
                p3_logits,
                p3_target,
            )
            + soft_dice_loss(p2_logits, p2_target)
        )
    return auxiliary, binding



def setting1_loss(output, batch):
    """Supplement E.2: final heatmap, router, auxiliary anchors, and surface binding."""
    target = batch["target"]
    config = HeatmapLossConfig()
    heat, _ = point_heatmap_loss(output["logits"].float(), target, cfg=config)
    route, _ = router_supervision_loss(
        output["aff_patch_router"], batch["image_patch_scores"],
        batch["image_patch_valid_mask"], gate_weight=0.25,
    )
    aux, bind = auxiliary_and_binding_losses(output, batch["xyz"], target, config)
    return heat + 0.05 * route + 0.20 * aux + 0.50 * bind
