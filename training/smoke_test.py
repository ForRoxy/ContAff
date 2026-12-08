"""Exercise the Setting-1 train/validation/export path with synthetic frames."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np

from .frames import FIELDS
from .metrics import DEFAULT_THRESHOLDS
from .setting1 import select_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("seen", "unseen"), default="unseen")
    split = parser.parse_args().split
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
            sys.executable, "-m", "training.setting1", "--split", split,
            "--train", str(root / "train.json"), "--val", str(root / "val.json"),
            "--epochs", "2", "--lr", "0.0002", "--batch-size", "1",
            "--device", "cpu", "--output", str(run),
        ], check=True)
        record = json.loads((run / "selection.json").read_text())
        assert len(record["history"]) == 2
        assert record["selected_epoch"] == select_epoch(record["history"])
        assert {p.name for p in run.iterdir()} == {"selection.json", "final.pt"}
        result = root / "evaluation.json"
        subprocess.run([
            sys.executable, "-m", "training.evaluate_setting1", "--split", split,
            "--manifest", str(root / "val.json"), "--checkpoint", str(run / "final.pt"),
            "--seed", str(record["recipe"]["val_seed"]), "--batch-size", "1",
            "--device", "cpu", "--output", str(result),
        ], check=True)
        report = json.loads(result.read_text())
        selected = next(r for r in record["history"] if r["epoch"] == record["selected_epoch"])
        assert set(report["metrics"]) == {"aIoU", "AP", "AUC", "SIM"}
        assert report["metrics"] == selected["validation"]
        assert report["frames"] == 1 and report["split"] == split
        assert report["manifest_sha256"] == record["recipe"]["val_manifest_sha256"]
        assert report["prediction_thresholds"] == list(DEFAULT_THRESHOLDS)
    print(f"PASS ({split}): standalone scores exactly match validation at the selected epoch.")


if __name__ == "__main__":
    main()
