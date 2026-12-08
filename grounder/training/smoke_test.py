"""Offline checks for the curriculum, crop targets, training loss and final selection."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from .dataset import PatchQueryDataset
from .run import STAGES, settings
from .select import choose
from .train import model_forward_loss


class GrounderTrainingTest(unittest.TestCase):
    def test_curriculum(self):
        cfg = [settings(s) for s in STAGES]
        self.assertEqual([x["epochs"] for x in cfg], [5, 3, 3, 3])
        self.assertEqual([x["image_size"] // x["descriptor_patch_size"] for x in cfg], [4, 2, 4, 4])
        self.assertEqual(cfg[2]["subset_root"], cfg[3]["subset_root"])
        for previous, stage in zip(cfg, cfg[1:]):
            self.assertEqual(stage["resume_adapter"], previous["output_dir"] + "/adapter_best")

    def test_patch_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            im = Image.new("L", (8, 8))
            im.paste(255, (0, 0, 4, 4))
            im.save(root / "mask.png")
            im.convert("RGB").save(root / "frame.png")
            record = dict(sample_uid="a", image_path="frame.png", stage1_target_mask_path="mask.png",
                          stage1_trainable=True, stage1_training_label="positive",
                          frame_status="visible_contact", contact_pixel_count=16)
            manifest = root / "val_examples.json"
            manifest.write_text(json.dumps({"records": [record]}))
            sample = PatchQueryDataset(manifest, image_size=8, patch_size=4, occupancy_threshold=0.0025)[0]
            self.assertEqual(sample["patch_targets"].tolist(), [1, 0, 0, 0])

    def test_backward(self):
        def forward(**kwargs):
            keep = kwargs["logits_to_keep"]
            return SimpleNamespace(logits=logits[:, -keep:], hidden_states=(hidden,))
        logits = torch.zeros(1, 6, 3, requires_grad=True)
        hidden = torch.randn(1, 6, 4, requires_grad=True)
        batch = dict(input_ids=torch.zeros(1, 6, dtype=torch.long),
                     query_positions=torch.tensor([[1, 2, 3, 4]]), aff_token_positions=torch.tensor([5]),
                     patch_targets=torch.tensor([[1., 0., 0., 0.]]))
        keys = ("contact_token_weight", "background_token_weight", "bce_weight", "dice_weight",
                "focal_weight", "spatial_weight", "focal_alpha", "focal_gamma", "aff_routing_weight",
                "aff_routing_temperature", "answer_only_logits")
        loss, metrics = model_forward_loss(forward, batch, zero_token_id=0, one_token_id=1,
                                           **{k: settings("l1")[k] for k in keys})
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for grad in (logits.grad, hidden.grad):
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        self.assertIn("patch_iou", metrics)

    def test_fixed_selection(self):
        self.assertEqual(choose({"l3": 0.4, "l3_refine": 0.5}), "l3_refine")
        self.assertEqual(choose({"l3": 0.5, "l3_refine": 0.5}), "l3")
        with self.assertRaises(ValueError):
            choose({"l3": 0.5, "l3_refine": float("nan")})


if __name__ == "__main__":
    unittest.main()
