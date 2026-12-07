# SPDX-License-Identifier: MIT
"""Setting-1 localization metrics.

Paper mapping: Main Sec. 3.4 and Supplement Sec. D.2.
"""

from __future__ import annotations

import math

import torch


DEFAULT_THRESHOLDS = (
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.60,
)


def _binary_iou(
    scores: torch.Tensor,
    labels: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    prediction = scores >= float(threshold)
    intersection = (prediction & labels).sum().float()
    union = (prediction | labels).sum().float()
    return intersection / union.clamp_min(1.0)


def average_iou(
    scores: torch.Tensor,
    target: torch.Tensor,
    *,
    target_threshold: float = 0.1,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> float:
    labels = target >= float(target_threshold)
    values = tuple(_binary_iou(scores, labels, threshold) for threshold in thresholds)
    return float(torch.stack(values).mean().cpu())


def roc_auc(
    scores: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    scores = scores.reshape(-1).float()
    labels = labels.reshape(-1).bool()
    positives = int(labels.sum().item())
    negatives = int((~labels).sum().item())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = torch.argsort(scores, descending=True)
    ordered_labels = labels[order].float()
    true_positive_rate = torch.cumsum(
        ordered_labels,
        dim=0,
    ) / float(positives)
    false_positive_rate = torch.cumsum(
        1.0 - ordered_labels,
        dim=0,
    ) / float(negatives)
    true_positive_rate = torch.cat([torch.zeros(1), true_positive_rate])
    false_positive_rate = torch.cat([torch.zeros(1), false_positive_rate])
    return float(
        torch.trapz(
            true_positive_rate,
            false_positive_rate,
        ).cpu()
    )


def average_precision(
    scores: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    scores = scores.reshape(-1).float()
    labels = labels.reshape(-1).bool()
    positives = int(labels.sum().item())
    if positives == 0:
        return float("nan")
    order = torch.argsort(scores, descending=True)
    ordered_labels = labels[order].float()
    true_positive = torch.cumsum(ordered_labels, dim=0)
    precision = true_positive / torch.arange(
        1,
        ordered_labels.numel() + 1,
        dtype=torch.float32,
    )
    return float((precision * ordered_labels).sum().div(float(positives)).cpu())


def normalized_similarity(
    scores: torch.Tensor,
    target: torch.Tensor,
) -> float:
    scores = scores.float().clamp(0.0, 1.0)
    target = target.float().clamp(0.0, 1.0)
    scores = scores / scores.sum(
        dim=1,
        keepdim=True,
    ).clamp_min(1e-6)
    target = target / target.sum(
        dim=1,
        keepdim=True,
    ).clamp_min(1e-6)
    return float(torch.minimum(scores, target).sum(dim=1).mean().cpu())


def setting1_metrics(
    scores: torch.Tensor,
    target: torch.Tensor,
    *,
    target_threshold: float = 0.1,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> dict[str, float]:
    """Compute all four metrics from one aligned prediction matrix."""

    if scores.shape != target.shape or scores.ndim != 2:
        raise ValueError("scores and targets must share shape [samples,points]")
    if not bool(scores.isfinite().all()):
        raise ValueError("scores contain non-finite values")
    if not bool(target.isfinite().all()):
        raise ValueError("targets contain non-finite values")
    labels = target >= float(target_threshold)
    metrics = {
        "aIoU": average_iou(
            scores,
            target,
            target_threshold=target_threshold,
            thresholds=thresholds,
        ),
        "AP": average_precision(scores, labels),
        "AUC": roc_auc(scores, labels),
        "SIM": normalized_similarity(scores, target),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("all four metrics require both target classes")
    return metrics
