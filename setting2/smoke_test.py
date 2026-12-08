# SPDX-License-Identifier: MIT
"""Run the frozen-representation pipeline with one generated pair per partition."""

import argparse
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from model import ContAffBind
from training.frames import FIELDS
from .cache import FrozenPairCache, load_jsonl
from .metrics import METRIC_KEYS, direction_stats, metrics_from_stats


def run(module, **kwargs):
    argv = [module]
    for key, value in kwargs.items():
        argv.append("--" + key.replace("_", "-"))
        if value is not True:
            argv.append(str(value))
    with patch.object(sys, "argv", argv):
        importlib.import_module("setting2." + module).main()


def write_json(path, obj):
    path.write_text(json.dumps(obj))


def make_pair(root, split, rng):
    path = root / split
    path.mkdir()
    cloud = rng.normal(size=(2048, 3)).astype("float32")
    np.save(path / "xyz.npy", cloud)
    records = []
    targets = {}
    for i, side in enumerate(("a", "b")):
        uid = f"{split}-{side}"
        fields = {k: rng.normal(size=s).astype("float32") for k, s in FIELDS.items()}
        fields["image_patch_scores"] = rng.random(256).astype("float32")
        fields["image_patch_valid_mask"] = np.ones(256, dtype=bool)
        fields["image_patch_xy"] = rng.random((256, 2)).astype("float32")
        np.savez(path / f"{side}.npz", **fields)
        targets[path / f"{side}.npy"] = (cloud[:, 0] > i * 0.6).astype("float32")
        records.append(dict(sample_id=uid, group_id=split, xyz="xyz.npy",
                            visual=f"{side}.npz", target=f"{side}.npy"))
    write_json(path / "frames.json", records)
    write_json(path / "pairs.json", [dict(group_id=split, pair_id=split,
               a_sample_id=records[0]["sample_id"], b_sample_id=records[1]["sample_id"])])
    return targets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--regime", choices=("seen", "unseen"), default="seen")
    regime = p.parse_args().regime
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    config = json.loads((Path(__file__).resolve().parents[1] / "configs" / "setting2" /
                         (regime + ".json")).read_text())
    config.update(steps=2, checkpoint_steps=[1, 2], batch_size=1, validation_batch_size=1)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        checkpoint = root / "setting1.pt"
        torch.save(ContAffBind().state_dict(), checkpoint)
        write_json(root / "config.json", config)
        caches = {}
        def export(split, **options):
            path = root / split
            cache = root / ("cache-" + split)
            run("export_cache", records_json=path / "frames.json", pair_manifest=path / "pairs.json",
                checkpoint=checkpoint, split=split, regime=regime, output=cache, device="cpu", **options)
            return cache
        for split in ("train", "val"):
            for path, value in make_pair(root, split, rng).items():
                np.save(path, value)
            caches[split] = export(split)
            cache = FrozenPairCache(caches[split], verify_hashes=True)
            assert cache.latents.shape == (2, 2048, 512)
            a, b = load_jsonl(caches[split] / "records.jsonl")
            assert a["inference_seed"] == b["inference_seed"]
            assert max(a["head_replay_max_abs_error"], b["head_replay_max_abs_error"]) <= 1e-6
        run("schedule", train_cache=caches["train"], steps=2, groups_per_batch=1, pairs_per_group=1,
            output=root / "schedule")
        train_dir = root / "run"
        run("train", train_cache=caches["train"], val_cache=caches["val"], config=root / "config.json",
            schedule=root / "schedule", output=train_dir, device="cpu", verify_cache_hashes=True)
        selection = train_dir / "selection.json"
        run("select_validation", run_completion=train_dir / "complete.json", output=selection)
        decision = json.loads(selection.read_text())
        assert len(decision["rows"]) == 2 and set(decision["primary_metrics"]) == set(METRIC_KEYS)
        selected = train_dir / decision["selected"]["checkpoint_ref"]
        before = torch.load(train_dir / "checkpoints" / "step_0000.pt", weights_only=True)["model"]
        after = torch.load(selected, weights_only=True)["model"]
        assert any(not torch.equal(before[k], after[k]) for k in before)
        targets = make_pair(root, "test", rng)
        lock = root / "release.json"
        run("release_test", validation_decision=selection, setting1_checkpoint=checkpoint,
            adapter_checkpoint=selected, test_records=root / "test/frames.json",
            test_pair_manifest=root / "test/pairs.json", output=lock)
        cache_path = export("test", test_release_lock=lock)
        assert not (cache_path / "target.f32.npy").exists()
        for path, value in targets.items():
            assert not path.exists()
            np.save(path, value)
        run("seal_test_cache", prediction_cache=cache_path, records_json=root / "test/frames.json",
            test_release_lock=lock)
        out = root / "metrics.json"
        run("evaluate", selection=selection, cache=cache_path, test_release_lock=lock,
            output=out, device="cpu", verify_cache_hashes=True)
        row = json.loads(out.read_text())
        assert set(row["metrics"]) == set(METRIC_KEYS)
        assert all(0 <= x <= 1 for x in row["metrics"].values())
        assert len(row["pair_sufficient_statistics"]) == 1
        # A point-order permutation must invalidate the pair, even without hash verification.
        xyz = np.load(cache_path / "xyz.f32.npy", mmap_mode="r+")
        xyz[1] = xyz[1, ::-1].copy()
        xyz.flush()
        del xyz
        try:
            FrozenPairCache(cache_path)
        except ValueError as exc:
            assert "point-aligned" in str(exc)
        else:
            raise AssertionError("Misaligned point order was accepted")
    gt = np.array([0.4, -0.4, 0, 0])
    stats = metrics_from_stats(direction_stats(gt, gt))
    assert all(stats[key] == 1.0 for key in METRIC_KEYS)
    assert stats == metrics_from_stats(direction_stats(-gt, -gt))
    print(f"PASS ({regime}): export, two updates, maximin selection, sealed evaluation, point-order rejection.")


if __name__ == "__main__":
    main()
