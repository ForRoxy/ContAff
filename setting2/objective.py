# SPDX-License-Identifier: MIT
"""Continuous supervision for the shared Setting-2 response adapter.

Paper mapping: Main Secs. 4.5--4.6 and Supplement Secs. E.2--E.3.

All supervision terms are continuous and threshold-free. Optional
target-energy normalization balances sparse response values against static
points while preserving equal object-group aggregation.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch.nn import functional as F


def _equal_group_mean(
    per_pair: torch.Tensor, group_codes: torch.Tensor
) -> torch.Tensor:
    groups = torch.unique(group_codes, sorted=True)
    if groups.numel() == 0:
        raise ValueError("at least one group is required")
    return torch.stack(
        tuple(per_pair[group_codes == group].mean() for group in groups)
    ).mean()


def _group_point_mean(
    pointwise: torch.Tensor, group_codes: torch.Tensor
) -> torch.Tensor:
    if pointwise.ndim != 2 or pointwise.shape[0] != group_codes.shape[0]:
        raise ValueError("pointwise values must have shape [B,N]")
    return _equal_group_mean(pointwise.mean(dim=1), group_codes)


def continuous_response_loss(
    prediction_a: torch.Tensor,
    prediction_b: torch.Tensor,
    target_a: torch.Tensor,
    target_b: torch.Tensor,
    adapter_state: Dict[str, torch.Tensor],
    group_codes: torch.Tensor,
    *,
    endpoint_weight: float,
    endpoint_bce_weight: float,
    delta_weight: float,
    target_energy_weight: float,
    target_energy_mode: str,
    target_energy_floor: float,
    target_energy_cap: float,
    delta_regression: str,
    identity_weight: float,
    gain_regularization_weight: float,
    residual_regularization_weight: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    values = (prediction_a, prediction_b, target_a, target_b)
    if len({tuple(value.shape) for value in values}) != 1:
        raise ValueError("predictions and targets must share shape")
    if prediction_a.ndim != 2:
        raise ValueError("predictions must have shape [B,N]")
    if group_codes.shape != (prediction_a.shape[0],):
        raise ValueError("group codes must have shape [B]")
    if any(not bool(value.isfinite().all()) for value in values):
        raise ValueError("non-finite prediction or target")

    endpoint_pointwise = 0.5 * (
        F.mse_loss(prediction_a, target_a, reduction="none")
        + F.mse_loss(prediction_b, target_b, reduction="none")
    )
    endpoint = _group_point_mean(endpoint_pointwise, group_codes)
    endpoint_bce_pointwise = 0.5 * (
        F.binary_cross_entropy(
            prediction_a.clamp(1e-6, 1.0 - 1e-6),
            target_a,
            reduction="none",
        )
        + F.binary_cross_entropy(
            prediction_b.clamp(1e-6, 1.0 - 1e-6),
            target_b,
            reduction="none",
        )
    )
    endpoint_bce = _group_point_mean(endpoint_bce_pointwise, group_codes)

    target_delta = target_a - target_b
    predicted_delta = prediction_a - prediction_b
    target_energy = target_delta.abs()
    if target_energy_mode == "linear":
        continuous_weight = (
            float(target_energy_floor) + float(target_energy_weight) * target_energy
        )
    elif target_energy_mode == "pair_normalized":
        pair_energy = target_energy.mean(dim=1, keepdim=True)
        normalized_energy = target_energy / (pair_energy + 1e-3)
        continuous_weight = float(target_energy_floor) + float(
            target_energy_weight
        ) * normalized_energy.clamp(max=float(target_energy_cap))
    else:
        raise ValueError(f"unknown target energy mode: {target_energy_mode}")

    if delta_regression == "smooth_l1":
        delta_error = F.smooth_l1_loss(
            predicted_delta,
            target_delta,
            reduction="none",
            beta=0.03,
        )
    elif delta_regression == "mse":
        delta_error = F.mse_loss(
            predicted_delta,
            target_delta,
            reduction="none",
        )
    else:
        raise ValueError(f"unknown delta regression: {delta_regression}")
    delta_pointwise = continuous_weight * delta_error
    delta = _group_point_mean(delta_pointwise, group_codes)

    identity_pointwise = 0.5 * (
        F.mse_loss(
            prediction_a,
            adapter_state["prediction_a_base"],
            reduction="none",
        )
        + F.mse_loss(
            prediction_b,
            adapter_state["prediction_b_base"],
            reduction="none",
        )
    )
    identity = _group_point_mean(identity_pointwise, group_codes)
    gain_regularizer = adapter_state["log_gain"].square().mean()
    residual_regularizer = adapter_state["signed_residual"].square().mean()
    total = (
        float(endpoint_weight) * endpoint
        + float(endpoint_bce_weight) * endpoint_bce
        + float(delta_weight) * delta
        + float(identity_weight) * identity
        + float(gain_regularization_weight) * gain_regularizer
        + float(residual_regularization_weight) * residual_regularizer
    )
    return total, {
        "total": total,
        "endpoint": endpoint,
        "endpoint_bce": endpoint_bce,
        "delta": delta,
        "identity": identity,
        "gain_regularizer": gain_regularizer,
        "residual_regularizer": residual_regularizer,
        "gain_mean": adapter_state["gain"].mean(),
        "gain_std": adapter_state["gain"].std(unbiased=False),
        "signed_residual_rms": adapter_state["signed_residual"].square().mean().sqrt(),
        "probability_residual_rms": adapter_state["probability_residual"]
        .square()
        .mean()
        .sqrt(),
    }
