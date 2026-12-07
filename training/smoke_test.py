"""Exercise the Setting-1 train/validation/export path with synthetic frames."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch

from model import ContAffBind
from .frames import FIELDS
from .setting1 import select_epoch


def main():
    rng = np.random.default_rng(71)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for part in ("train", "val"):
            xyz = rng.normal(size=(2048, 3)).astype(np.float32)
            target = np.exp(-np.sum(xyz**2, axis=1))
            np.save(root / f"{part}-xyz.npy", xyz)
            np.save(root / f"{part}-target.npy", target)
            fields = {k: rng.random(shape).astype(np.float32) for k, shape in FIELDS.items()}
            fields["image_patch_valid_mask"] = np.ones(256, dtype=bool)
            np.savez_compressed(root / f"{part}.npz", **fields)
            (root / f"{part}.json").write_text(json.dumps([{
                "sample_id": part, "group_id": part, "xyz": f"{part}-xyz.npy",
                "target": f"{part}-target.npy", "visual": f"{part}.npz",
            }]))
        run = root / "run"
        subprocess.run([
            sys.executable, "-m", "training.setting1", "--split", "unseen",
            "--train", str(root / "train.json"), "--val", str(root / "val.json"),
            "--epochs", "2", "--lr", "0.0002", "--batch-size", "1",
            "--device", "cpu", "--output", str(run),
        ], check=True)
        record = json.loads((run / "selection.json").read_text())
        assert len(record["history"]) == 2
        assert record["selected_epoch"] == select_epoch(record["history"])
        assert {p.name for p in run.iterdir()} == {"selection.json", "final.pt"}
        ContAffBind().load_state_dict(torch.load(run / "final.pt", weights_only=True), strict=True)
    print("PASS: two training epochs, validation selection, and strict final weight reload.")


if __name__ == "__main__":
    main()
