# SPDX-License-Identifier: MIT
"""Offline checks of RGB and cached prediction, output alignment and swap symmetry."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from model import ContAffBind, SharedResponseAdapter
from setting2.cache import sha256_array, sha256_file
from setting2.projection import matrix
from training.frames import cache_visual
from . import predict, predict_pair


class ImageEvidence(nn.Module):
    def forward(self, image, *, object_name, active_hand):
        assert object_name == "cup" and active_hand in ("left", "right")
        channel = 0 if active_hand == "left" else 2
        signal = float(np.asarray(image)[:, :, channel].mean() / 255)
        return {"aff_token": torch.full((1, 1, 2048), signal),
                "image_patch_scores": torch.linspace(0, signal, 16)[None],
                "image_patch_grid_hw": torch.tensor([[4, 4]])}


class ImagePatches(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward_features(self, pixels):
        values = nn.functional.avg_pool2d(pixels.mean(1, keepdim=True), 14)
        return {"x_norm_patchtokens": values.flatten(2).transpose(1, 2).expand(-1, -1, 1024)}


def check_files(directory, xyz, names):
    maps = {}
    for name in names:
        scores = np.load(directory / f"{name}.npy", allow_pickle=False)
        assert scores.shape == (2048,) and np.isfinite(scores).all()
        assert scores.min() >= (-1 if name.endswith("delta") else 0) and scores.max() <= 1
        with (directory / f"{name}.ply").open() as stream:
            assert stream.readline().strip() == "ply"
            for line in stream:
                if line.strip() == "end_header":
                    break
            vertices = np.loadtxt(stream)
        np.testing.assert_array_equal(vertices[:, :3], xyz)
        np.testing.assert_array_equal(vertices[:, 6].astype(np.float32), scores)
        assert np.all((vertices[:, 3:6] >= 0) & (vertices[:, 3:6] <= 255))
        maps[name] = scores
    with Image.open(directory / "preview.png") as im:
        im.verify()
    return maps


def main():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        points = rng.normal(size=(2048, 3)).astype(np.float32)
        np.save(root / "points.npy", points)
        checkpoint = root / "final.pt"
        torch.save(ContAffBind().state_dict(), checkpoint)
        adapter = SharedResponseAdapter()
        # Nonzero heads exercise both learned branches rather than the identity at initialization.
        for head in (adapter.gain_mlp, adapter.residual_mlp):
            nn.init.normal_(head[-1].weight, std=0.05)
        cache = dict(checkpoint_sha256=sha256_file(checkpoint), projector_sha256=sha256_array(matrix()))
        weights = root / "pair.pt"
        torch.save(dict(model=adapter.state_dict(), binding=dict(train_cache=cache)), weights)
        selection = root / "selection.json"
        selection.write_text(json.dumps(dict(setting1_checkpoint_sha256=cache["checkpoint_sha256"],
                             selected=dict(checkpoint_ref=weights.name, checkpoint_sha256=sha256_file(weights)))))
        models = ImageEvidence(), ImagePatches()
        for side, hand in (("a", "left"), ("b", "right")):
            image = Image.fromarray(rng.integers(0, 256, (55, 49, 3), dtype=np.uint8))
            image.save(root / f"{side}.png")
            cache_visual(root / f"{side}.npz", image, "cup", hand, *models)
        flags = ["--checkpoint", str(checkpoint), "--points", str(root / "points.npy"), "--device", "cpu"]
        with patch("inference.common.image_encoders", return_value=models) as load:
            predict.main(flags + ["--object-name", "cup", "--active-hand", "left",
                                  "--image", str(root / "a.png"), "--output", str(root / "single")])
            predict_pair.main(flags + ["--object-name", "cup", "--active-hand-a", "left",
                                      "--active-hand-b", "right", "--image-a", str(root / "a.png"),
                                      "--image-b", str(root / "b.png"), "--selection", str(selection),
                                      "--output", str(root / "pair")])
            assert load.call_count == 2
        subprocess.run([sys.executable, "-m", "inference.predict", *flags,
                        "--visual", str(root / "a.npz"), "--output", str(root / "cached")], check=True)
        subprocess.run([sys.executable, "-m", "inference.predict_pair", *flags,
                        "--visual-a", str(root / "b.npz"), "--visual-b", str(root / "a.npz"),
                        "--adapter-checkpoint", str(weights), "--output", str(root / "swap")], check=True)
        single = check_files(root / "single", points, ["contact"])
        cached = check_files(root / "cached", points, ["contact"])
        np.testing.assert_array_equal(single["contact"], cached["contact"])
        names = ["raw_a", "raw_b", "raw_delta", "adapted_a", "adapted_b", "delta"]
        ab, ba = [check_files(root / d, points, names) for d in ("pair", "swap")]
        for prefix, diff in (("raw", "raw_delta"), ("adapted", "delta")):
            left, right = prefix + "_a", prefix + "_b"
            np.testing.assert_array_equal(ab[diff], ab[left] - ab[right])
            np.testing.assert_allclose(ab[left], ba[right], atol=1e-6)
            np.testing.assert_allclose(ab[right], ba[left], atol=1e-6)
            np.testing.assert_allclose(ab[diff], -ba[diff], atol=1e-6)
        assert not np.array_equal(ab["raw_delta"], ab["delta"])
        # With identical inputs, shared sampling and swap symmetry imply no change.
        predict_pair.main(flags + ["--visual-a", str(root / "a.npz"), "--visual-b", str(root / "a.npz"),
                                   "--selection", str(selection), "--output", str(root / "same")])
        for field in ("raw_delta", "delta"):
            np.testing.assert_array_equal(np.load(root / "same" / f"{field}.npy"), np.zeros(2048))
        decision = json.loads(selection.read_text())
        decision["setting1_checkpoint_sha256"] = "0" * 64
        selection.write_text(json.dumps(decision))
        try:
            predict_pair.main(flags + ["--visual-a", str(root / "a.npz"), "--visual-b", str(root / "b.npz"),
                                       "--selection", str(selection), "--output", str(root / "mismatch")])
        except ValueError as exc:
            assert "validation decision" in str(exc)
        else:
            raise AssertionError("Mismatched checkpoint accepted")
    print("PASS: RGB/cache parity, aligned PLY, contact scores and signed pair exchange.")


if __name__ == "__main__":
    main()
