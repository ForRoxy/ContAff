# SPDX-License-Identifier: MIT
"""Locked Setting-2 response metrics with object-group aggregation.

Paper mapping: Main Sec. 3.4 and Supplement Sec. D.3. These metrics are
evaluation-only and are not imported by the adapter objective.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


DIFF_THRESHOLD = 0.08
STABLE_THRESHOLD = 0.03
PREDICTED_DELTA_THRESHOLD = 0.03
METRIC_KEYS = ("change_iou", "direction", "magnitude", "stable")
PRIMARY_METRIC_KEYS = METRIC_KEYS
STAT_KEYS = (
    "points",
    "tp",
    "fp",
    "fn",
    "changed",
    "sign_correct",
    "sign_wrong",
    "sign_unresolved",
    "abs_gt_changed",
    "abs_pred_changed",
    "stable",
    "stable_correct",
    "stable_abs_pred",
    "stable_sq_pred",
)


def empty_stats() -> Dict[str, float]:
    return {key: 0.0 for key in STAT_KEYS}


def add_stats(
    destination: Dict[str, float],
    source: Dict[str, float],
    scale: float = 1.0,
) -> None:
    for key in STAT_KEYS:
        destination[key] += float(source[key]) * float(scale)


def direction_stats(
    delta_gt: np.ndarray,
    delta_pred: np.ndarray,
) -> Dict[str, float]:
    target = np.asarray(delta_gt, dtype=np.float64).reshape(-1)
    prediction = np.asarray(delta_pred, dtype=np.float64).reshape(-1)
    if target.shape != prediction.shape:
        raise ValueError("target and predicted response shapes differ")
    if not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError("response arrays contain non-finite values")
    changed = np.abs(target) >= DIFF_THRESHOLD
    predicted_changed = np.abs(prediction) >= PREDICTED_DELTA_THRESHOLD
    stable = np.abs(target) <= STABLE_THRESHOLD
    product = target[changed] * prediction[changed]
    stable_prediction = prediction[stable]
    return {
        "points": float(target.size),
        "tp": float(np.count_nonzero(changed & predicted_changed)),
        "fp": float(np.count_nonzero(~changed & predicted_changed)),
        "fn": float(np.count_nonzero(changed & ~predicted_changed)),
        "changed": float(np.count_nonzero(changed)),
        "sign_correct": float(np.count_nonzero(product > 0.0)),
        "sign_wrong": float(np.count_nonzero(product < 0.0)),
        "sign_unresolved": float(np.count_nonzero(product == 0.0)),
        "abs_gt_changed": float(np.abs(target[changed]).sum(dtype=np.float64)),
        "abs_pred_changed": float(np.abs(prediction[changed]).sum(dtype=np.float64)),
        "stable": float(np.count_nonzero(stable)),
        "stable_correct": float(
            np.count_nonzero(np.abs(stable_prediction) <= PREDICTED_DELTA_THRESHOLD)
        ),
        "stable_abs_pred": float(np.abs(stable_prediction).sum(dtype=np.float64)),
        "stable_sq_pred": float(np.square(stable_prediction).sum(dtype=np.float64)),
    }


def metrics_from_stats(stats: Dict[str, float]) -> Dict[str, float]:
    eps = 1e-12
    union = stats["tp"] + stats["fp"] + stats["fn"]
    magnitude_ratio = stats["abs_pred_changed"] / max(stats["abs_gt_changed"], eps)
    magnitude = (
        min(magnitude_ratio, 1.0 / max(magnitude_ratio, eps))
        if magnitude_ratio > 0.0
        else 0.0
    )
    return {
        "change_iou": stats["tp"] / max(union, 1.0),
        "direction": stats["sign_correct"] / max(stats["changed"], 1.0),
        "magnitude": magnitude,
        "stable": stats["stable_correct"] / max(stats["stable"], 1.0),
        "magnitude_ratio": magnitude_ratio,
    }


def selector_score(group_macro: Dict[str, float]) -> float:
    values = np.asarray(
        [max(float(group_macro[key]), 1e-8) for key in PRIMARY_METRIC_KEYS]
    )
    return float(np.exp(np.log(values).mean()))


def aggregate_pairs(
    pair_ids: Tuple[str, ...],
    group_ids: Tuple[str, ...],
    pair_indices: np.ndarray,
    target_a: np.ndarray,
    target_b: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    group_stats: Dict[str, Dict[str, float]],
    global_stats: Dict[str, float],
    pair_rows: List[Dict[str, Any]] | None = None,
) -> None:
    for offset, pair_index in enumerate(np.asarray(pair_indices, dtype=np.int64)):
        stats = direction_stats(
            target_a[offset] - target_b[offset],
            pred_a[offset] - pred_b[offset],
        )
        # Each unordered pair represents both A->B and B->A exactly once.
        add_stats(global_stats, stats, scale=2.0)
        group_id = group_ids[int(pair_index)]
        if group_id not in group_stats:
            group_stats[group_id] = empty_stats()
        add_stats(group_stats[group_id], stats, scale=2.0)
        if pair_rows is not None:
            doubled = {key: 2.0 * float(value) for key, value in stats.items()}
            pair_rows.append(
                {
                    "pair_id": pair_ids[int(pair_index)],
                    "group_id": group_id,
                    "directions": 2,
                    "sufficient_statistics": doubled,
                    "metrics": metrics_from_stats(doubled),
                }
            )


def finalize_aggregation(
    global_stats: Dict[str, float],
    group_stats: Dict[str, Dict[str, float]],
) -> Dict[str, Any]:
    if not group_stats:
        raise ValueError("cannot finalize an empty group collection")
    group_metrics = {
        group: metrics_from_stats(stats) for group, stats in sorted(group_stats.items())
    }
    group_macro = {
        key: float(np.mean([metrics[key] for metrics in group_metrics.values()]))
        for key in METRIC_KEYS
    }
    return {
        "global_micro": metrics_from_stats(global_stats),
        "group_macro": group_macro,
        "selector_score": selector_score(group_macro),
        "group_metrics": group_metrics,
        "group_sufficient_statistics": {
            group: group_stats[group] for group in sorted(group_stats)
        },
    }
