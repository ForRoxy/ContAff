# SPDX-License-Identifier: MIT
"""Validated cache interface for frozen Setting-1 predictions and features."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


CACHE_SCHEMA = "contaff_frozen_prehead512_cache_v1"
PREDICTION_SCHEMA = "contaff_frozen_prehead512_prediction_v1"
ARRAY_NAMES = ("pred", "target", "xyz", "latent")


def sha256_file(path: Path, chunk_size: int = 4 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"non-object JSONL row: {path}:{line_number}")
            rows.append(value)
    return rows


@dataclass(frozen=True)
class PairIndex:
    pair_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    sample_a: np.ndarray
    sample_b: np.ndarray
    pairs_by_group: tuple[np.ndarray, ...]
    unique_groups: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.pair_ids)


class FrozenPairCache:
    """Memory-mapped cache with exact unordered-pair and point-order checks."""

    def __init__(self, root: str | Path, *, verify_hashes: bool = False) -> None:
        self.root = Path(root).expanduser().resolve()
        manifest_path = self.root / "cache_manifest.json"
        records_path = self.root / "records.jsonl"
        pairs_path = self.root / "pairs.jsonl"
        for path in (manifest_path, records_path, pairs_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != CACHE_SCHEMA:
            raise ValueError("unsupported cache schema")
        if self.manifest.get("status") != "complete":
            raise ValueError("cache is incomplete")
        if int(self.manifest.get("projected_dim", -1)) != 512:
            raise ValueError("cache does not expose the 512-D public interface")
        if self.manifest.get("split") == "test":
            required_test_audit = {
                "prediction_process_target_access": False,
                "target_attached_after_prediction": True,
            }
            for key, expected in required_test_audit.items():
                if self.manifest.get(key) is not expected:
                    raise ValueError(f"invalid test-cache audit field: {key}")

        arrays: dict[str, np.ndarray] = {}
        descriptors = self.manifest.get("arrays")
        if not isinstance(descriptors, dict):
            raise ValueError("cache manifest lacks array descriptors")
        for name in ARRAY_NAMES:
            descriptor = descriptors.get(name)
            if not isinstance(descriptor, dict):
                raise ValueError(f"missing cache array: {name}")
            path = self.root / str(descriptor["path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            if verify_hashes and sha256_file(path) != descriptor.get("sha256"):
                raise ValueError(f"cache array hash mismatch: {name}")
            value = np.load(path, mmap_mode="r", allow_pickle=False)
            if list(value.shape) != descriptor.get("shape"):
                raise ValueError(f"cache array shape mismatch: {name}")
            if str(value.dtype) != str(descriptor.get("dtype")):
                raise ValueError(f"cache array dtype mismatch: {name}")
            arrays[name] = value
        self.predictions = arrays["pred"]
        self.targets = arrays["target"]
        self.xyz = arrays["xyz"]
        self.latents = arrays["latent"]
        frame_count, point_count = self.predictions.shape
        if self.targets.shape != (frame_count, point_count):
            raise ValueError("target shape differs from prediction shape")
        if self.xyz.shape != (frame_count, point_count, 3):
            raise ValueError("XYZ shape mismatch")
        if self.latents.shape != (frame_count, point_count, 512):
            raise ValueError("latent shape mismatch")
        self.point_count = int(point_count)

        if verify_hashes:
            for path, key in ((records_path, "records_index_sha256"), (pairs_path, "pairs_index_sha256")):
                if sha256_file(path) != self.manifest[key]:
                    raise ValueError(f"Cache index hash mismatch: {path.name}")
        records = load_jsonl(records_path)
        if len(records) != frame_count:
            raise ValueError("record count differs from arrays")
        sample_ids = tuple(str(row.get("sample_id") or "") for row in records)
        if any(not value for value in sample_ids) or len(set(sample_ids)) != len(
            sample_ids
        ):
            raise ValueError("record sample IDs are missing or duplicated")
        self.sample_ids = frozenset(sample_ids)
        sample_to_row = {sample_id: row for row, sample_id in enumerate(sample_ids)}

        pair_rows = load_jsonl(pairs_path)
        if len(pair_rows) != int(self.manifest.get("pair_count", -1)):
            raise ValueError("pair count differs from manifest")
        pair_ids: list[str] = []
        group_ids: list[str] = []
        sample_a: list[int] = []
        sample_b: list[int] = []
        groups: dict[str, list[int]] = {}
        seen_pair_ids: set[str] = set()
        seen_unordered: set[tuple[str, str]] = set()
        for ordinal, row in enumerate(pair_rows):
            pair_id = str(row.get("pair_id") or "")
            group_id = str(row.get("group_id") or "")
            a_id = str(row.get("a_sample_id") or "")
            b_id = str(row.get("b_sample_id") or "")
            unordered = tuple(sorted((a_id, b_id)))
            if (
                not pair_id
                or pair_id in seen_pair_ids
                or not group_id
                or a_id not in sample_to_row
                or b_id not in sample_to_row
                or a_id == b_id
                or unordered in seen_unordered
            ):
                raise ValueError(f"invalid pair row {ordinal}")
            a_row, b_row = sample_to_row[a_id], sample_to_row[b_id]
            if not np.array_equal(self.xyz[a_row], self.xyz[b_row]):
                raise ValueError(f"pair is not point-aligned: {pair_id}")
            seen_pair_ids.add(pair_id)
            seen_unordered.add(unordered)
            pair_ids.append(pair_id)
            group_ids.append(group_id)
            sample_a.append(a_row)
            sample_b.append(b_row)
            groups.setdefault(group_id, []).append(ordinal)
        unique_groups = tuple(sorted(groups))
        self.pairs = PairIndex(
            pair_ids=tuple(pair_ids),
            group_ids=tuple(group_ids),
            sample_a=np.asarray(sample_a, dtype=np.int64),
            sample_b=np.asarray(sample_b, dtype=np.int64),
            pairs_by_group=tuple(
                np.asarray(groups[group], dtype=np.int64) for group in unique_groups
            ),
            unique_groups=unique_groups,
        )
        self.audit = {
            "manifest_sha256": sha256_file(manifest_path),
            "records_sha256": sha256_file(records_path),
            "pairs_sha256": sha256_file(pairs_path),
            "split": self.manifest.get("split"),
            "checkpoint_sha256": self.manifest.get("checkpoint_sha256"),
            "pair_manifest_sha256": self.manifest.get("pair_manifest_sha256"),
            "frames": frame_count,
            "projector_sha256": self.manifest["projector_sha256"],
            "pairs": len(self.pairs),
            "groups": len(unique_groups),
            "points": point_count,
        }

    def __len__(self) -> int:
        return len(self.pairs)

    def numpy_batch(
        self,
        pair_indices: Iterable[int],
        *,
        point_indices: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        indices = np.asarray(tuple(pair_indices), dtype=np.int64)
        a_rows = self.pairs.sample_a[indices]
        b_rows = self.pairs.sample_b[indices]
        if point_indices is None:
            points: Any = slice(None)
        else:
            points = np.asarray(point_indices, dtype=np.int64)
            if points.ndim != 1:
                raise ValueError("point indices must be one-dimensional")
        return {
            "pair_index": indices,
            "pred_a": np.asarray(self.predictions[a_rows][:, points]),
            "pred_b": np.asarray(self.predictions[b_rows][:, points]),
            "target_a": np.asarray(self.targets[a_rows][:, points]),
            "target_b": np.asarray(self.targets[b_rows][:, points]),
            "xyz": np.asarray(self.xyz[a_rows][:, points, :]),
            "latent_a": np.asarray(self.latents[a_rows][:, points, :]),
            "latent_b": np.asarray(self.latents[b_rows][:, points, :]),
        }
