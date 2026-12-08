# SPDX-License-Identifier: MIT
"""Create the immutable one-shot Setting-2 test-release declaration."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite release lock: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-decision", required=True, type=Path)
    parser.add_argument("--setting1-checkpoint", required=True, type=Path)
    parser.add_argument("--adapter-checkpoint", required=True, type=Path)
    parser.add_argument("--test-records", required=True, type=Path)
    parser.add_argument("--test-pair-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260719)
    args = parser.parse_args()

    decision = json.loads(args.validation_decision.read_text(encoding="utf-8"))
    if decision.get("test_access") is not False:
        raise ValueError("validation decision is not test-sealed")
    selected = decision.get("selected")
    if not isinstance(selected, dict):
        raise ValueError("validation decision has no selected checkpoint")
    adapter_sha256 = _sha256(args.adapter_checkpoint)
    if selected.get("checkpoint_sha256") != adapter_sha256:
        raise ValueError("adapter checkpoint does not match the validation decision")
    if decision["setting1_checkpoint_sha256"] != _sha256(args.setting1_checkpoint):
        raise ValueError("Setting-1 checkpoint differs from validation")
    _atomic_json(
        args.output,
        {
            "schema": "contaff-setting2-test-release-v1",
            "selection_finalized": True,
            "one_shot": True,
            "validation_decision_sha256": _sha256(args.validation_decision),
            "selected_adapter_checkpoint_sha256": adapter_sha256,
            "checkpoint_sha256": _sha256(args.setting1_checkpoint),
            "records_sha256": _sha256(args.test_records),
            "pair_manifest_sha256": _sha256(args.test_pair_manifest),
            "seed": int(args.seed),
            "representation_ablation": "none",
            "no_retuning_after_release": True,
        },
    )


if __name__ == "__main__":
    main()
