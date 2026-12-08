# SPDX-License-Identifier: MIT
"""Check RGB cache parity, resume behavior and the Setting 1 training handoff."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from .export_visual import export, main as export_cli
from .frames import FIELDS, Frames, cache_visual


class RGBExportTest(unittest.TestCase):
    def test_export_and_train(self):
        # Deterministic CPU encoders exercise image preprocessing, queries and field alignment.
        class Grounder(nn.Module):
            def forward(self, image, *, object_name, active_hand):
                signal = float(np.asarray(image).mean() / 255)
                query = sum(map(ord, object_name + active_hand)) / 10000
                return {"aff_token": torch.full((1, 1, 2048), signal + query),
                        "image_patch_scores": torch.linspace(0, signal, 16).reshape(1, 16),
                        "image_patch_grid_hw": torch.tensor([[4, 4]])}

        class Dino(nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = nn.Parameter(torch.zeros(()))

            def forward_features(self, pixels):
                values = torch.nn.functional.avg_pool2d(pixels.mean(1, keepdim=True), 14)
                return {"x_norm_patchtokens": (values.flatten(2).transpose(1, 2)
                                               + self.bias).expand(-1, -1, 1024)}

        models = Grounder(), Dino()
        rng = np.random.default_rng(14)
        loads = []
        def factory():
            loads.append(1)
            return models

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "source"
            source.mkdir()
            parts = {}
            for split, count in (("train", 2), ("val", 1)):
                output = root / "exports" / split
                parts[split] = output / "frames.json"
                records = []
                for i in range(count):
                    name = f"{split}-{i}"
                    Image.fromarray(rng.integers(0, 256, (35, 47, 3), dtype=np.uint8)).save(source / f"{name}.png")
                    records.append(dict(sample_id=f"{split}/{3-i}", group_id=split, rgb=f"{name}.png",
                                        object_name="cup", active_hand=["left", "right"][i],
                                        xyz=f"{name}-xyz.npy", target=f"{name}-target.npy"))
                manifest = source / f"{split}.json"
                original = json.dumps(records).encode()
                manifest.write_bytes(original)
                initial_loads = len(loads)
                with patch("training.export_visual.encoder_id", return_value="encoders-a"), \
                     patch("training.export_visual.load_encoders", side_effect=lambda args: factory()):
                    export_cli(["--manifest", str(manifest), "--output", str(output), "--device", "cpu",
                                "--grounder", str(root / "grounder"), "--qwen", str(root / "qwen"),
                                "--dino-repo", str(root / "dino"), "--dino-weights", str(root / "dino.pt")])
                self.assertEqual(len(loads), initial_loads + 1)
                result = json.loads(parts[split].read_text())
                self.assertEqual([r["sample_id"] for r in result], [r["sample_id"] for r in records])
                self.assertEqual(manifest.read_bytes(), original)
                for r, out in zip(records, result):
                    reference = source / (r["rgb"] + ".npz")
                    with Image.open(source / r["rgb"]) as image:
                        cache_visual(reference, image.convert("RGB"), r["object_name"], r["active_hand"], *models)
                    with np.load(reference) as single, np.load(output / out["visual"]) as batch:
                        self.assertEqual(set(batch), set(FIELDS))
                        for k in FIELDS:
                            self.assertEqual(batch[k].dtype, single[k].dtype)
                            np.testing.assert_array_equal(batch[k], single[k])
                    for k in ("xyz", "target"):
                        self.assertEqual((output / out[k]).resolve(), source / r[k])
                        self.assertFalse((source / r[k]).exists())
                self.assertEqual(export(manifest, output, "encoders-a", factory)["reused"], count)
                self.assertEqual(len(loads), initial_loads + 1)
                if split == "train":
                    (output / result[0]["visual"]).write_bytes(b"interrupted")
                    self.assertEqual(export(manifest, output, "encoders-a", factory)["written"], 1)
                    records[0]["active_hand"] = "right"
                    manifest.write_text(json.dumps(records))
                    self.assertEqual(export(manifest, output, "encoders-a", factory)["written"], 1)
                    self.assertEqual(export(manifest, output, "encoders-b", factory)["written"], count)
                    manifest.write_bytes(original)
                    export(manifest, output, "encoders-a", factory)
                # Geometry and targets first become available at training time.
                for r in records:
                    xyz = rng.normal(size=(2048, 3)).astype(np.float32)
                    np.save(source / r["xyz"], xyz)
                    np.save(source / r["target"], np.exp(-np.sum(xyz**2, axis=1)))
                self.assertEqual(Frames(parts[split])[0]["xyz"].shape, (2048, 3))
            subprocess.run([sys.executable, "-m", "training.setting1", "--split", "seen",
                            "--train", str(parts["train"]), "--val", str(parts["val"]),
                            "--epochs", "1", "--batch-size", "1", "--device", "cpu",
                            "--output", str(root / "run")], check=True)
            self.assertTrue((root / "run" / "final.pt").is_file())


if __name__ == "__main__":
    unittest.main()
