# SPDX-License-Identifier: MIT
"""Train the fixed Setting-2 shared response adapter.

Optimization uses only endpoint regression, continuous signed pair-delta
regression, and identity/gain/residual regularization. Evaluation metrics and
their thresholds are never available to the objective.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model import SharedResponseAdapter
from .cache import FrozenPairCache, sha256_file
from .metrics import (
    aggregate_pairs,
    empty_stats,
    finalize_aggregation,
)
from .objective import continuous_response_loss


PRIMARY_METRICS = ("change_iou", "direction", "magnitude", "stable")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_torch(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def configure_reproducibility(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def tensor_batch(
    cache: FrozenPairCache,
    pair_indices: np.ndarray,
    device: torch.device,
    *,
    point_indices: np.ndarray | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]:
    raw = cache.numpy_batch(pair_indices, point_indices=point_indices)
    tensors = {
        key: torch.from_numpy(np.ascontiguousarray(value)).to(
            device=device, dtype=torch.float32
        )
        for key, value in raw.items()
        if key != "pair_index"
    }
    return tensors, raw


def load_schedule(
    root: Path,
    train_cache: FrozenPairCache,
    *,
    steps: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    manifest_path = root / "schedule_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("training schedule is incomplete")
    if manifest.get("train_pair_index_sha256") != train_cache.audit["pairs_sha256"]:
        raise ValueError("schedule belongs to another train pair index")
    pair_path = root / "pair_indices.i32.npy"
    group_path = root / "group_codes.i16.npy"
    expected_hashes = manifest.get("arrays_sha256") or {}
    for path in (pair_path, group_path):
        if sha256_file(path) != expected_hashes.get(path.name):
            raise ValueError(f"training schedule hash mismatch: {path.name}")
    pair_indices = np.load(pair_path, mmap_mode="r", allow_pickle=False)
    group_codes = np.load(group_path, mmap_mode="r", allow_pickle=False)
    if pair_indices.shape[0] < steps or pair_indices.shape[1] != batch_size:
        raise ValueError("training schedule has the wrong shape")
    if group_codes.shape != pair_indices.shape:
        raise ValueError("schedule group-code shape mismatch")
    if int(pair_indices.min()) < 0 or int(pair_indices.max()) >= len(train_cache):
        raise ValueError("schedule references a pair outside the train cache")
    return pair_indices, group_codes, manifest


@torch.no_grad()
def evaluate(
    model: SharedResponseAdapter,
    cache: FrozenPairCache,
    device: torch.device,
    *,
    batch_size: int,
    identity: bool,
) -> dict[str, Any]:
    model.eval()
    global_stats = empty_stats()
    group_stats: dict[str, dict[str, float]] = {}
    pair_rows: list[dict[str, Any]] = []
    residual_square_sum = 0.0
    residual_count = 0
    for start in range(0, len(cache), batch_size):
        indices = np.arange(start, min(start + batch_size, len(cache)))
        batch, raw = tensor_batch(cache, indices, device)
        output_a, output_b, adapter_state = model(
            batch["pred_a"],
            batch["pred_b"],
            batch["latent_a"],
            batch["latent_b"],
            batch["xyz"],
            bypass=identity,
        )
        pred_a = output_a.float().cpu().numpy()
        pred_b = output_b.float().cpu().numpy()
        aggregate_pairs(
            cache.pairs.pair_ids,
            cache.pairs.group_ids,
            indices,
            raw["target_a"],
            raw["target_b"],
            pred_a,
            pred_b,
            group_stats,
            global_stats,
            pair_rows,
        )
        if not identity:
            residual = adapter_state["probability_residual"].detach().float()
            residual_square_sum += float(residual.square().sum().cpu())
            residual_count += int(residual.numel())
    finalized = finalize_aggregation(global_stats, group_stats)
    return {
        "identity": identity,
        "metrics": finalized["group_macro"],
        "global_micro": finalized["global_micro"],
        "selector_score": finalized["selector_score"],
        "group_sufficient_statistics": finalized["group_sufficient_statistics"],
        "pair_sufficient_statistics": pair_rows,
        "rho_rms": (
            0.0 if identity else math.sqrt(residual_square_sum / max(residual_count, 1))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-cache", required=True, type=Path)
    parser.add_argument("--val-cache", required=True, type=Path)
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-cache-hashes", action="store_true")
    args = parser.parse_args()

    started = time.time()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != "contaff_shared_response_config_v1":
        raise ValueError("unsupported Setting-2 configuration schema")
    optimization = config.get("optimization")
    if not isinstance(optimization, dict):
        raise ValueError("Setting-2 configuration lacks optimization parameters")
    steps = int(config.get("steps", 1200))
    checkpoint_steps = tuple(
        int(value) for value in config.get("checkpoint_steps", [300, 600, 900, 1200])
    )
    batch_size = int(config.get("batch_size", 32))
    train_points = int(config.get("train_points_per_pair", 256))
    eval_batch_size = int(config.get("validation_batch_size", 8))
    seed = int(config.get("seed", 20260719))
    weight_decay = float(config.get("weight_decay", 5e-4))
    gradient_clip = float(config.get("gradient_clip", 5.0))
    configure_reproducibility(seed)
    device = torch.device(args.device)

    train_cache = FrozenPairCache(
        args.train_cache, verify_hashes=args.verify_cache_hashes
    )
    val_cache = FrozenPairCache(args.val_cache, verify_hashes=args.verify_cache_hashes)
    if train_cache.manifest.get("split") != "train":
        raise ValueError("train cache does not declare split=train")
    if val_cache.manifest.get("split") != "val":
        raise ValueError("validation cache does not declare split=val")
    if train_cache.manifest.get("checkpoint_sha256") != val_cache.manifest.get(
        "checkpoint_sha256"
    ):
        raise ValueError("train/validation caches use different frozen checkpoints")
    for cache in (train_cache, val_cache):
        if cache.manifest["regime"] != config["split"]:
            raise ValueError("Config and cache regimes differ")
    if train_cache.manifest["projector_sha256"] != val_cache.manifest["projector_sha256"]:
        raise ValueError("Train and validation projections differ")
    if train_cache.sample_ids & val_cache.sample_ids:
        raise ValueError("Train and validation share endpoint IDs")
    if train_cache.point_count != val_cache.point_count:
        raise ValueError("train/validation point counts differ")
    schedule_pairs, schedule_groups, schedule_manifest = load_schedule(
        args.schedule,
        train_cache,
        steps=steps,
        batch_size=batch_size,
    )

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_root = args.output / "checkpoints"
    checkpoint_root.mkdir()
    model = SharedResponseAdapter().to(device)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count != config["adapter_parameter_count"]:
        raise ValueError("Adapter parameter count differs from config")
    binding = {
        "schema_version": "contaff_shared_response_run_v1",
        "configuration_schema": config["schema_version"],
        "split": config["split"],
        "optimization": optimization,
        "steps": steps,
        "checkpoint_steps": list(checkpoint_steps),
        "batch_size": batch_size,
        "train_points_per_pair": train_points,
        "seed": seed,
        "optimizer": "AdamW",
        "weight_decay": weight_decay,
        "gradient_clip": gradient_clip,
        "parameter_count": count,
        "train_cache": train_cache.audit,
        "val_cache": val_cache.audit,
        "schedule_manifest_sha256": sha256_file(
            args.schedule / "schedule_manifest.json"
        ),
        "schedule_fingerprint": schedule_manifest["schedule_fingerprint"],
        "objective_has_metric_or_threshold_input": False,
        "selection_split": "validation",
    }
    atomic_json(args.output / "run_binding.json", binding)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optimization["learning_rate"]),
        weight_decay=weight_decay,
    )
    point_rng = np.random.default_rng(seed)
    atomic_torch(
        checkpoint_root / "step_0000.pt",
        {"step": 0, "model": model.state_dict(), "binding": binding},
    )
    recent: list[dict[str, float]] = []
    for step in range(1, steps + 1):
        pair_indices = np.asarray(schedule_pairs[step - 1], dtype=np.int64)
        group_codes = torch.from_numpy(
            np.asarray(schedule_groups[step - 1], dtype=np.int64)
        ).to(device)
        point_indices = point_rng.choice(
            train_cache.point_count,
            size=train_points,
            replace=False,
        ).astype(np.int64)
        batch, _ = tensor_batch(
            train_cache,
            pair_indices,
            device,
            point_indices=point_indices,
        )
        model.train()
        output_a, output_b, adapter_state = model(
            batch["pred_a"],
            batch["pred_b"],
            batch["latent_a"],
            batch["latent_b"],
            batch["xyz"],
        )
        loss, parts = continuous_response_loss(
            output_a,
            output_b,
            batch["target_a"],
            batch["target_b"],
            adapter_state,
            group_codes,
            endpoint_weight=float(optimization["endpoint_weight"]),
            endpoint_bce_weight=float(optimization["endpoint_bce_weight"]),
            delta_weight=float(optimization["delta_weight"]),
            target_energy_weight=float(optimization["target_energy_weight"]),
            target_energy_mode=str(optimization["target_energy_mode"]),
            target_energy_floor=float(optimization["target_energy_floor"]),
            target_energy_cap=float(optimization["target_energy_cap"]),
            delta_regression=str(optimization["delta_regression"]),
            identity_weight=float(optimization["identity_weight"]),
            gain_regularization_weight=float(
                optimization["gain_regularization_weight"]
            ),
            residual_regularization_weight=float(
                optimization["residual_regularization_weight"]
            ),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        ):
            raise RuntimeError(f"non-finite gradient at step {step}")
        preclip = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        )
        optimizer.step()
        recent.append(
            {
                "step": step,
                "loss": float(loss.detach()),
                "endpoint": float(parts["endpoint"].detach()),
                "endpoint_bce": float(parts["endpoint_bce"].detach()),
                "delta": float(parts["delta"].detach()),
                "identity": float(parts["identity"].detach()),
                "preclip_norm": preclip,
            }
        )
        recent = recent[-25:]
        if step % 25 == 0:
            atomic_json(
                args.output / "progress.json",
                {"status": "training", "step": step, "recent": recent},
            )
        if step in checkpoint_steps:
            atomic_torch(
                checkpoint_root / f"step_{step:04d}.pt",
                {"step": step, "model": model.state_dict(), "binding": binding},
            )

    identity = evaluate(
        model, val_cache, device, batch_size=eval_batch_size, identity=True
    )
    checkpoint_records = []
    for step in checkpoint_steps:
        state = torch.load(
            checkpoint_root / f"step_{step:04d}.pt",
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state["model"], strict=True)
        row = evaluate(
            model, val_cache, device, batch_size=eval_batch_size, identity=False
        )
        checkpoint_path = checkpoint_root / f"step_{step:04d}.pt"
        row.update(
            {
                "step": step,
                "checkpoint_ref": checkpoint_path.relative_to(args.output).as_posix(),
                "checkpoint_sha256": sha256_file(checkpoint_path),
            }
        )
        checkpoint_records.append(row)
    atomic_json(
        args.output / "complete.json",
        {
            "schema_version": "contaff_shared_response_validation_complete_v1",
            "status": "complete_train_validation_only",
            "checkpoint_sha256": train_cache.manifest.get("checkpoint_sha256"),
            "identity": identity,
            "validation_checkpoints": checkpoint_records,
            "binding": binding,
            "elapsed_seconds": time.time() - started,
            "test_access": False,
        },
    )


if __name__ == "__main__":
    main()
