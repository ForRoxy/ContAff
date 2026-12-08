# SPDX-License-Identifier: MIT
"""Attach sealed test targets after prediction-only cache export.

Paper mapping: Main Sec. 4.5 and Supplement Sec. E.3.

This process has no model interface and cannot modify predictions, geometry,
or frozen representations. It runs only after their hashes have been fixed by
``prediction_manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .cache import (
    CACHE_SCHEMA,
    PREDICTION_SCHEMA,
    load_jsonl,
    sha256_file,
)


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _validate_prediction_manifest(
    root: Path,
    release_lock: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prediction_path = root / "prediction_manifest.json"
    if not prediction_path.is_file():
        raise FileNotFoundError("prediction-only manifest is absent")
    prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
    expected = {
        "schema_version": PREDICTION_SCHEMA,
        "status": "prediction_complete_target_sealed",
        "split": "test",
        "prediction_process_target_access": False,
        "model_received_target": False,
        "model_received_test_annotation": False,
    }
    for key, value in expected.items():
        if prediction.get(key) != value:
            raise ValueError(f"invalid prediction-only audit field: {key}")
    if sha256_file(root / "records.jsonl") != prediction.get("records_index_sha256"):
        raise ValueError("prediction record index hash mismatch")
    if sha256_file(root / "pairs.jsonl") != prediction.get("pairs_index_sha256"):
        raise ValueError("prediction pair index hash mismatch")
    arrays = prediction.get("arrays")
    if not isinstance(arrays, dict) or "target" in arrays:
        raise ValueError("prediction-only manifest contains a target array")
    for descriptor in arrays.values():
        path = root / str(descriptor["path"])
        if sha256_file(path) != descriptor.get("sha256"):
            raise ValueError(f"prediction array hash mismatch: {path.name}")

    release = json.loads(release_lock.read_text(encoding="utf-8"))
    release_expected = {
        "schema": "contaff-setting2-test-release-v1",
        "selection_finalized": True,
        "one_shot": True,
        "no_retuning_after_release": True,
    }
    for key, value in release_expected.items():
        if release.get(key) != value:
            raise ValueError(f"invalid test-release field: {key}")
    if sha256_file(release_lock) != prediction.get("test_release_sha256"):
        raise ValueError("prediction export and test release do not match")
    if release.get("checkpoint_sha256") != prediction.get("checkpoint_sha256"):
        raise ValueError("prediction checkpoint differs from test release")
    if release.get("pair_manifest_sha256") != prediction.get("pair_manifest_sha256"):
        raise ValueError("prediction pair manifest differs from test release")
    return prediction, release


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-cache", required=True, type=Path)
    parser.add_argument("--records-json", required=True, type=Path)
    parser.add_argument("--test-release-lock", required=True, type=Path)
    args = parser.parse_args()

    root = args.prediction_cache
    final_manifest = root / "cache_manifest.json"
    target_path = root / "target.f32.npy"
    if final_manifest.exists() or target_path.exists():
        raise FileExistsError("test cache has already been finalized")
    prediction, release = _validate_prediction_manifest(
        root,
        args.test_release_lock,
    )
    if sha256_file(args.records_json) != release.get("records_sha256"):
        raise ValueError("target records differ from the test release")

    source_records = json.loads(args.records_json.read_text())
    source_index = {
        record["sample_id"]: record
        for ordinal, record in enumerate(source_records)
    }
    if len(source_index) != len(source_records):
        raise ValueError("target records contain duplicate sample IDs")
    prediction_rows = load_jsonl(root / "records.jsonl")
    frame_count = int(prediction["frame_count"])
    point_count = int(prediction["point_count"])
    if len(prediction_rows) != frame_count:
        raise ValueError("prediction row count differs from its manifest")

    temporary_target = root / f".target.f32.tmp-{os.getpid()}.npy"
    target_completed = False
    try:
        target = np.lib.format.open_memmap(
            temporary_target,
            mode="w+",
            dtype=np.float32,
            shape=(frame_count, point_count),
        )
        try:
            for row_index, row in enumerate(prediction_rows):
                if int(row.get("ordinal", -1)) != row_index:
                    raise ValueError("prediction rows are not canonically ordered")
                sample_id = str(row.get("sample_id") or "")
                if sample_id not in source_index:
                    raise KeyError(
                        f"prediction sample is absent from records: {sample_id}"
                    )
                record = source_index[sample_id]
                heatmap_path = args.records_json.parent / record["target"]
                value = np.asarray(
                    np.load(heatmap_path, allow_pickle=False),
                    dtype=np.float32,
                ).reshape(-1)
                if (
                    value.shape != (point_count,)
                    or not np.isfinite(value).all()
                    or float(value.min(initial=0.0)) < 0.0
                    or float(value.max(initial=0.0)) > 1.0
                ):
                    raise ValueError(f"invalid sealed target for sample {sample_id}")
                target[row_index] = value
            target.flush()
        finally:
            del target
        os.replace(temporary_target, target_path)
        target_completed = True
    finally:
        if not target_completed:
            temporary_target.unlink(missing_ok=True)

    target_descriptor = {
        "path": target_path.name,
        "shape": [frame_count, point_count],
        "dtype": "float32",
        "sha256": sha256_file(target_path),
    }
    arrays = dict(prediction["arrays"])
    arrays["target"] = target_descriptor
    manifest = {
        **prediction,
        "schema_version": CACHE_SCHEMA,
        "status": "complete",
        "prediction_manifest_sha256": sha256_file(root / "prediction_manifest.json"),
        "target_attached_after_prediction": True,
        "target_attachment_process_model_access": False,
        "target_attachment_process_prediction_mutation": False,
        "arrays": arrays,
    }
    _atomic_json(final_manifest, manifest)


if __name__ == "__main__":
    main()
