# SPDX-License-Identifier: MIT
"""Export ContAff endpoint predictions and frozen pre-head features.

Paper mapping: Main Sec. 4.5 and Supplement Sec. E.3.

The hook is read-only and fires at the input to the complete scalar head.
Each endpoint is forwarded independently. A point-cloud-derived seed gives
same-object endpoints the same FPS sequence without exposing pair identity
to the frozen Setting-1 model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model import ContAffBind
from training.frames import FIELDS, normalize_xyz
from .cache import (
    CACHE_SCHEMA,
    PREDICTION_SCHEMA,
    sha256_array,
    sha256_file,
)
from .projection import matrix


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def parse_pair_manifest(path: Path) -> list[dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_pairs = payload.get("pairs") if isinstance(payload, dict) else payload
    if not isinstance(raw_pairs, list) or not raw_pairs:
        raise ValueError("pair manifest contains no pairs")
    rows, seen = [], set()
    for ordinal, raw in enumerate(raw_pairs):
        a = raw.get("a") if isinstance(raw.get("a"), dict) else {}
        b = raw.get("b") if isinstance(raw.get("b"), dict) else {}
        a_id = str(raw.get("a_sample_id") or a.get("sample_id") or "")
        b_id = str(raw.get("b_sample_id") or b.get("sample_id") or "")
        group_id = str(raw.get("group_id") or "")
        pair_id = str(raw.get("pair_id") or f"{group_id}:{ordinal}")
        unordered = tuple(sorted((a_id, b_id)))
        if not a_id or not b_id or a_id == b_id or not group_id or unordered in seen:
            raise ValueError(f"invalid unordered pair at row {ordinal}")
        seen.add(unordered)
        rows.append(
            {
                "pair_id": pair_id,
                "group_id": group_id,
                "a_sample_id": a_id,
                "b_sample_id": b_id,
            }
        )
    return rows


def verify_test_release(
    lock_path: Path,
    *,
    checkpoint: Path,
    records: Path,
    pair_manifest: Path,
    seed: int,
    ablation: str,
) -> dict[str, Any]:
    """Verify the immutable one-shot release declaration for test export."""

    if not lock_path.is_file():
        raise FileNotFoundError("test export requires a release lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    expected = {
        "schema": "contaff-setting2-test-release-v1",
        "selection_finalized": True,
        "one_shot": True,
        "checkpoint_sha256": sha256_file(checkpoint),
        "records_sha256": sha256_file(records),
        "pair_manifest_sha256": sha256_file(pair_manifest),
        "seed": int(seed),
        "representation_ablation": ablation,
    }
    for key, value in expected.items():
        if lock.get(key) != value:
            raise ValueError(f"test release lock mismatch: {key}")
    for key in (
        "validation_decision_sha256",
        "selected_adapter_checkpoint_sha256",
    ):
        value = str(lock.get(key) or "")
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError(f"invalid test release digest: {key}")
    if lock.get("no_retuning_after_release") is not True:
        raise ValueError("test release does not prohibit retuning")
    return lock


class HeadInputCapture:
    def __init__(self, model: torch.nn.Module) -> None:
        self.head = getattr(model, "head", None)
        if not isinstance(self.head, torch.nn.Sequential):
            raise TypeError("ContAff scalar head must be an nn.Sequential")
        self.value: torch.Tensor | None = None
        self.calls = 0
        self.handle = self.head.register_forward_pre_hook(self._hook)

    def _hook(self, _module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        self.calls += 1
        if self.calls != 1 or len(inputs) != 1:
            raise RuntimeError("scalar-head input hook must fire exactly once")
        self.value = inputs[0].detach()

    def take(self) -> torch.Tensor:
        if self.calls != 1 or self.value is None:
            raise RuntimeError("scalar-head input was not captured")
        value = self.value
        self.value = None
        self.calls = 0
        return value

    def replay(self, captured: torch.Tensor) -> torch.Tensor:
        self.handle.remove()
        try:
            return torch.sigmoid(self.head(captured)).squeeze(-1)
        finally:
            self.handle = self.head.register_forward_pre_hook(self._hook)

    def close(self) -> None:
        self.handle.remove()


def point_seed(xyz: np.ndarray, base_seed: int) -> tuple[int, str]:
    point_hash = sha256_array(np.asarray(xyz, dtype=np.float32))
    digest = hashlib.sha256(
        f"contaff-shared-fps-v1:{base_seed}:{point_hash}".encode()
    ).digest()
    return int.from_bytes(digest[:4], "big"), point_hash


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--records-json", required=True, type=Path)
    parser.add_argument("--pair-manifest", required=True, type=Path)
    parser.add_argument("--regime", choices=("seen", "unseen"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("train", "val", "test"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--test-release-lock", type=Path)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)
    release_lock: dict[str, Any] | None = None
    if args.split == "test":
        if args.test_release_lock is None:
            raise ValueError("--test-release-lock is required for test export")
        release_lock = verify_test_release(
            args.test_release_lock,
            checkpoint=args.checkpoint,
            records=args.records_json,
            pair_manifest=args.pair_manifest,
            seed=args.seed,
            ablation="none",
        )
    args.output.mkdir(parents=True)
    device = torch.device(args.device)
    model = ContAffBind()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval().requires_grad_(False)
    projector = torch.from_numpy(matrix()).to(device)
    records = json.loads(args.records_json.read_text())
    record_index = {r["sample_id"]: r for r in records}
    if len(record_index) != len(records):
        raise ValueError("Duplicate frame IDs")
    root = args.records_json.parent
    pairs = parse_pair_manifest(args.pair_manifest)
    endpoint_ids = sorted(
        {
            endpoint
            for pair in pairs
            for endpoint in (pair["a_sample_id"], pair["b_sample_id"])
        }
    )
    missing = sorted(set(endpoint_ids).difference(record_index))
    if missing:
        raise ValueError(f"{len(missing)} pair endpoints are absent from records")

    for pair in pairs:
        if any(record_index[pair[key]]["group_id"] != pair["group_id"] for key in ("a_sample_id", "b_sample_id")):
            raise ValueError(f"Frame group differs from pair group: {pair['pair_id']}")
    if len(set(r["pair_id"] for r in pairs)) != len(pairs):
        raise ValueError("Duplicate pair ID")
    frame_count = len(endpoint_ids)
    pred = np.lib.format.open_memmap(
        args.output / "pred.f32.npy",
        mode="w+",
        dtype=np.float32,
        shape=(frame_count, args.num_points),
    )
    target = (
        np.lib.format.open_memmap(
            args.output / "target.f32.npy",
            mode="w+",
            dtype=np.float32,
            shape=(frame_count, args.num_points),
        )
        if args.split != "test"
        else None
    )
    xyz_out = np.lib.format.open_memmap(
        args.output / "xyz.f32.npy",
        mode="w+",
        dtype=np.float32,
        shape=(frame_count, args.num_points, 3),
    )
    latent = np.lib.format.open_memmap(
        args.output / "latent512.f16.npy",
        mode="w+",
        dtype=np.float16,
        shape=(frame_count, args.num_points, 512),
    )
    records_out: list[dict[str, Any]] = []
    native_feature_dim: int | None = None
    capture = HeadInputCapture(model)
    try:
        for output_row, endpoint_id in enumerate(endpoint_ids):
            record = record_index[endpoint_id]
            cloud = normalize_xyz(np.load(root / record["xyz"], allow_pickle=False))
            if cloud.shape != (args.num_points, 3) or not np.isfinite(cloud).all():
                raise ValueError(f"Invalid point cloud: {endpoint_id}")
            xyz = torch.from_numpy(cloud).unsqueeze(0).to(device)
            model_kwargs = {}
            with np.load(root / record["visual"], allow_pickle=False) as fields:
                for name, shape in FIELDS.items():
                    arr = fields[name]
                    if arr.shape != shape or not np.isfinite(arr).all():
                        raise ValueError(f"Invalid {name} for {endpoint_id}")
                    dtype = np.bool_ if name.endswith("mask") else np.float32
                    model_kwargs[name] = torch.from_numpy(arr.astype(dtype)).unsqueeze(0).to(device)
            seed, point_hash = point_seed(cloud, args.seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            with torch.inference_mode():
                output = model(xyz, **model_kwargs)
                captured = capture.take()
                replay = capture.replay(captured)
            captured_dim = int(captured.shape[-1])
            if captured_dim != 1536:
                raise ValueError(f"unsupported scalar-head input width: {captured_dim}")
            if native_feature_dim is None:
                native_feature_dim = captured_dim
            elif native_feature_dim != captured_dim:
                raise RuntimeError(
                    "scalar-head input width changed within one cache export"
                )
            prediction = output["scores"].detach().float()
            replay_error = float((prediction - replay.float()).abs().max().cpu())
            if not np.isfinite(replay_error) or replay_error > 1e-6:
                raise RuntimeError(
                    f"scalar-head replay failed for {endpoint_id}: {replay_error}"
                )
            projected = (captured.float() @ projector)[0]
            if projected.shape != (args.num_points, 512):
                raise ValueError("projected feature shape mismatch")
            projected_f16 = projected.to(torch.float16)
            if not bool(torch.isfinite(projected_f16).all()):
                raise ValueError(f"Non-finite projected feature: {endpoint_id}")
            pred[output_row] = prediction[0].cpu().numpy()
            if target is not None:
                values = np.load(root / record["target"], allow_pickle=False).reshape(-1)
                if values.shape != (args.num_points,) or not np.all((0 <= values) & (values <= 1)):
                    raise ValueError(f"Invalid endpoint target: {endpoint_id}")
                target[output_row] = values
            xyz_out[output_row] = cloud
            latent[output_row] = projected_f16.cpu().numpy()
            records_out.append(
                {
                    "ordinal": output_row,
                    "sample_id": endpoint_id,
                    "point_array_sha256": point_hash,
                    "inference_seed": seed,
                    "head_replay_max_abs_error": replay_error,
                }
            )
    finally:
        capture.close()
    arrays_to_flush = [pred, xyz_out, latent]
    if target is not None:
        arrays_to_flush.append(target)
    for value in arrays_to_flush:
        value.flush()
    del pred, xyz_out, latent
    if target is not None:
        del target
    if native_feature_dim is None:
        raise RuntimeError("no frozen scalar-head features were exported")

    endpoint_to_row = {row["sample_id"]: row["ordinal"] for row in records_out}
    pair_rows = [
        {
            **pair,
            "ordinal": ordinal,
            "a_row": endpoint_to_row[pair["a_sample_id"]],
            "b_row": endpoint_to_row[pair["b_sample_id"]],
            "alignment": "index",
        }
        for ordinal, pair in enumerate(pairs)
    ]
    for row in pair_rows:
        if records_out[row["a_row"]]["point_array_sha256"] != records_out[row["b_row"]]["point_array_sha256"]:
            raise ValueError(f"Pair is not point-aligned: {row['pair_id']}")
    atomic_jsonl(args.output / "records.jsonl", records_out)
    atomic_jsonl(args.output / "pairs.jsonl", pair_rows)
    array_paths = {
        "pred": args.output / "pred.f32.npy",
        "xyz": args.output / "xyz.f32.npy",
        "latent": args.output / "latent512.f16.npy",
    }
    if args.split != "test":
        array_paths["target"] = args.output / "target.f32.npy"
    arrays = {}
    for name, path in array_paths.items():
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        arrays[name] = {
            "path": path.name,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": sha256_file(path),
        }
    manifest = {
        "schema_version": (PREDICTION_SCHEMA if args.split == "test" else CACHE_SCHEMA),
        "status": (
            "prediction_complete_target_sealed" if args.split == "test" else "complete"
        ),
        "method": "contaff",
        "regime": args.regime,
        "projector_sha256": sha256_array(matrix()),
        "split": args.split,
        "frame_count": frame_count,
        "pair_count": len(pair_rows),
        "point_count": args.num_points,
        "native_feature_dim": native_feature_dim,
        "projected_dim": 512,
        "input_interface": "complete frozen scalar-head input",
        "projection": ("fixed Rademacher-derived semi-orthogonal map; seed 20260719"),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "pair_manifest_sha256": sha256_file(args.pair_manifest),
        "records_index_sha256": sha256_file(args.output / "records.jsonl"),
        "pairs_index_sha256": sha256_file(args.output / "pairs.jsonl"),
        "representation_ablation": "none",
        "same_point_hash_same_fps_seed": True,
        "model_received_pair_identity": False,
        "model_received_target": False,
        "model_received_test_annotation": False,
        "prediction_process_target_access": False if args.split == "test" else None,
        "test_release_sha256": (
            sha256_file(args.test_release_lock) if release_lock is not None else None
        ),
        "arrays": arrays,
    }
    manifest_name = (
        "prediction_manifest.json" if args.split == "test" else "cache_manifest.json"
    )
    atomic_json(args.output / manifest_name, manifest)


if __name__ == "__main__":
    main()
