# SPDX-License-Identifier: MIT
"""Evaluate one Validation-selected response adapter on a frozen pair cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from model import SharedResponseAdapter
from .cache import FrozenPairCache, sha256_file
from .train import atomic_json, configure_reproducibility, evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path, help="Validation selection.json next to complete.json")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--identity", action="store_true")
    parser.add_argument("--test-release-lock", type=Path)
    parser.add_argument("--verify-cache-hashes", action="store_true")
    args = parser.parse_args()

    configure_reproducibility(args.seed)
    device = torch.device(args.device)
    cache = FrozenPairCache(args.cache, verify_hashes=args.verify_cache_hashes)
    if cache.manifest.get("split") == "test":
        if args.test_release_lock is None:
            raise ValueError("test evaluation requires --test-release-lock")
        release_sha256 = sha256_file(args.test_release_lock)
        if release_sha256 != cache.manifest.get("test_release_sha256"):
            raise ValueError("test cache and release lock do not match")
        release = json.loads(args.test_release_lock.read_text(encoding="utf-8"))
        if release.get("no_retuning_after_release") is not True:
            raise ValueError("test release does not prohibit retuning")
    else:
        release = None
    model = SharedResponseAdapter().to(device)
    decision = json.loads(args.selection.read_text())
    selected = decision["selected"]
    checkpoint = args.selection.parent / selected["checkpoint_ref"]
    if (sha256_file(checkpoint) != selected["checkpoint_sha256"]
            or decision["setting1_checkpoint_sha256"] != cache.manifest["checkpoint_sha256"]
            or decision["test_access"] is not False):
        raise ValueError("Validation selection, checkpoint and cache do not match")
    if release is not None and release["validation_decision_sha256"] != sha256_file(args.selection):
        raise ValueError("Selection differs from the release lock")
    checkpoint_sha256 = None
    if not args.identity:
        state = torch.load(
            checkpoint,
            map_location=device,
            weights_only=True,
        )
        binding = state["binding"]
        if (binding["split"] != cache.manifest["regime"]
                or binding["train_cache"]["projector_sha256"] != cache.manifest["projector_sha256"]):
            raise ValueError("Regime or projection differs from training")
        model.load_state_dict(state["model"], strict=True)
        checkpoint_sha256 = sha256_file(checkpoint)
        if release is not None and checkpoint_sha256 != release.get(
            "selected_adapter_checkpoint_sha256"
        ):
            raise ValueError("adapter checkpoint differs from the validation selection")
    result = evaluate(
        model,
        cache,
        device,
        batch_size=args.batch_size,
        identity=args.identity,
    )
    result.update(
        {
            "schema_version": "contaff_setting2_evaluation_v1",
            "cache_manifest_sha256": cache.audit["manifest_sha256"],
            "adapter_checkpoint_sha256": checkpoint_sha256,
            "split": cache.manifest.get("split"),
            "selection_performed": False,
        }
    )
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite evaluation: {args.output.name}")
    atomic_json(args.output, result)
    print(json.dumps(result["metrics"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
