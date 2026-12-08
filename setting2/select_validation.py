# SPDX-License-Identifier: MIT
"""Validation-only maximin selection across fixed-run checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


METRICS = ("change_iou", "direction", "magnitude", "stable")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def metric_vector(payload: dict[str, Any]) -> dict[str, float]:
    metrics = payload.get("metrics") or {}
    result = {name: float(metrics[name]) for name in METRICS}
    if any(not math.isfinite(value) for value in result.values()):
        raise ValueError("non-finite validation metric")
    return result


def geometric_mean(values: dict[str, float]) -> float:
    return math.exp(
        sum(math.log(max(float(value), 1e-8)) for value in values.values())
        / len(values)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-completion",
        required=True,
        type=Path,
        help="complete.json produced by the fixed Setting-2 training run",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    completion = json.loads(args.run_completion.read_text(encoding="utf-8"))
    if completion.get("status") != "complete_train_validation_only":
        raise ValueError("Setting-2 run is incomplete")
    if completion.get("test_access") is not False:
        raise ValueError("Setting-2 run accessed test data")
    rows: list[dict[str, Any]] = []
    checkpoint_sha256 = str(completion["checkpoint_sha256"])
    identity_metrics = metric_vector(completion["identity"])
    for checkpoint in completion["validation_checkpoints"]:
        rows.append(
            {
                "step": int(checkpoint["step"]),
                "metrics": metric_vector(checkpoint),
                "rho_rms": float(checkpoint["rho_rms"]),
                "checkpoint_ref": checkpoint["checkpoint_ref"],
                "checkpoint_sha256": checkpoint["checkpoint_sha256"],
                "completion_ref": args.run_completion.name,
                "completion_sha256": sha256(args.run_completion),
            }
        )
    envelope = {
        metric: max(row["metrics"][metric] for row in rows) for metric in METRICS
    }
    for row in rows:
        normalized = {
            metric: row["metrics"][metric] / max(envelope[metric], 1e-8)
            for metric in METRICS
        }
        row["normalized_to_validation_envelope"] = normalized
        row["maximin"] = min(normalized.values())
        row["normalized_geometric_mean"] = geometric_mean(normalized)
        row["absolute_geometric_mean"] = geometric_mean(row["metrics"])
    selected = max(
        rows,
        key=lambda row: (
            row["maximin"],
            row["normalized_geometric_mean"],
            row["absolute_geometric_mean"],
            -row["step"],
        ),
    )
    decision = {
        "schema_version": "contaff_primary4_validation_selection_v1",
        "primary_metrics": list(METRICS),
        "selector": (
            "maximize the minimum metric normalized by its "
            "within-run validation envelope"
        ),
        "tie_breakers": [
            "normalized geometric mean",
            "absolute geometric mean",
            "earlier checkpoint",
        ],
        "setting1_checkpoint_sha256": checkpoint_sha256,
        "identity_metrics": identity_metrics,
        "validation_envelope": envelope,
        "selected": selected,
        "rows": rows,
        "test_access": False,
    }
    encoded = json.dumps(decision, sort_keys=True, separators=(",", ":")).encode()
    decision["decision_fingerprint"] = hashlib.sha256(encoded).hexdigest()
    atomic_json(args.output, decision)
    print(json.dumps(selected, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
