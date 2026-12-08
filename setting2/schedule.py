# SPDX-License-Identifier: MIT
"""Build a target-blind, group-balanced Setting-2 training schedule."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .cache import FrozenPairCache, sha256_file


def sample_group_coherent(
    pairs_by_group: tuple[np.ndarray, ...],
    rng: np.random.Generator,
    *,
    groups_per_batch: int,
    pairs_per_group: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(pairs_by_group) < groups_per_batch:
        raise ValueError("too few groups for one group-balanced batch")
    selected = rng.choice(
        len(pairs_by_group), size=groups_per_batch, replace=False
    ).astype(np.int64)
    pair_indices = np.empty(groups_per_batch * pairs_per_group, dtype=np.int32)
    group_codes = np.repeat(selected, pairs_per_group).astype(np.int16)
    for offset, group_code in enumerate(selected):
        group_pairs = pairs_by_group[int(group_code)]
        start = offset * pairs_per_group
        stop = start + pairs_per_group
        pair_indices[start:stop] = rng.choice(
            group_pairs,
            size=pairs_per_group,
            replace=len(group_pairs) < pairs_per_group,
        )
    return pair_indices, group_codes


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--groups-per-batch", type=int, default=8)
    parser.add_argument("--pairs-per-group", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260719)
    args = parser.parse_args()

    data = FrozenPairCache(args.train_cache)
    if data.manifest.get("split") != "train":
        raise ValueError("schedule construction accepts only a train cache")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    batch_size = args.groups_per_batch * args.pairs_per_group
    pair_indices = np.empty((args.steps, batch_size), dtype=np.int32)
    group_codes = np.empty((args.steps, batch_size), dtype=np.int16)
    for step in range(args.steps):
        pair_indices[step], group_codes[step] = sample_group_coherent(
            data.pairs.pairs_by_group,
            rng,
            groups_per_batch=args.groups_per_batch,
            pairs_per_group=args.pairs_per_group,
        )
    pair_path = args.output / "pair_indices.i32.npy"
    group_path = args.output / "group_codes.i16.npy"
    np.save(pair_path, pair_indices, allow_pickle=False)
    np.save(group_path, group_codes, allow_pickle=False)
    fingerprint = hashlib.sha256(
        pair_indices.tobytes() + group_codes.tobytes()
    ).hexdigest()
    atomic_json(
        args.output / "schedule_manifest.json",
        {
            "schema_version": "contaff_group_balanced_schedule_v1",
            "status": "complete",
            "seed": args.seed,
            "steps": args.steps,
            "groups_per_batch": args.groups_per_batch,
            "pairs_per_group": args.pairs_per_group,
            "batch_size": batch_size,
            "train_pair_index_sha256": data.audit["pairs_sha256"],
            "arrays_sha256": {
                pair_path.name: sha256_file(pair_path),
                group_path.name: sha256_file(group_path),
            },
            "schedule_fingerprint": fingerprint,
            "construction_inputs": "pair/group indices only; no predictions, targets, features, metrics, or held-out split",
        },
    )


if __name__ == "__main__":
    main()
