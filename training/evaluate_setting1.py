# SPDX-License-Identifier: MIT
"""Evaluate one frozen ContAff-Bind checkpoint on a Setting 1 frame manifest."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model import ContAffBind
from .frames import Frames
from .metrics import DEFAULT_THRESHOLDS
from .setting1 import validate


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Setting 1 final.pt")
    parser.add_argument("--manifest", type=Path, required=True, help="Frame records in evaluation order")
    parser.add_argument("--split", choices=("seen", "unseen"), required=True, help="Evaluation regime")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report")
    parser.add_argument("--seed", type=int, default=20260608)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Use a positive batch size and a nonnegative worker count.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    device = torch.device(args.device)
    dataset = Frames(args.manifest, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, shuffle=False)
    model = ContAffBind()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval().requires_grad_(False)
    metrics = validate(model, loader, device, args.seed)

    report = {
        "split": args.split, "frames": len(dataset), "metrics": metrics,
        "checkpoint_sha256": sha256(args.checkpoint), "manifest_sha256": sha256(args.manifest),
        "prediction_thresholds": list(DEFAULT_THRESHOLDS), "seed": args.seed,
        "batch_size": args.batch_size, "device": str(device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
