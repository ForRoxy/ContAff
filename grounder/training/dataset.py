# SPDX-License-Identifier: MIT
"""Training-only data interface for the Stage-1 patch-query Grounder.

Paper mapping: Main Sec. 4.2 and Supplement Sec. E.1.

Training reads RGB frames or local crops paired with contact supervision.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


SUBSET_ROOT = Path(os.environ.get("CONTAFF_STAGE1_DATA_ROOT", "data/stage1"))


def _load_examples(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    examples = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(examples, list) or not all(
        isinstance(example, dict) for example in examples
    ):
        raise ValueError("Stage-1 manifest must contain a list of records")
    return examples


def _trainable(example: dict[str, Any]) -> bool:
    if example.get("stage1_trainable") is not True:
        return False
    label = str(example.get("stage1_training_label", "")).strip().lower()
    status = str(example.get("frame_status", "")).strip().lower()
    if label == "positive":
        return (
            status == "visible_contact"
            and int(example.get("contact_pixel_count") or 0) > 0
        )
    if label == "negative":
        return status == "clear_negative"
    return False


def _load_float_map(path: str | Path) -> np.ndarray:
    source = Path(path)
    if source.suffix.lower() == ".npy":
        value = np.load(source, allow_pickle=False)
    else:
        with Image.open(source) as opened:
            value = np.asarray(opened.convert("L"), dtype=np.float32)
        value = value / 255.0
    value = np.asarray(value, dtype=np.float32)
    if value.ndim == 3:
        value = value[..., 0]
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError(f"invalid Stage-1 supervision map: {source}")
    if float(value.max(initial=0.0)) > 1.0:
        value = value / 255.0
    return np.clip(value, 0.0, 1.0)


class PatchQueryDataset(Dataset):
    """Single-image patch supervision used by the submitted Grounder."""

    def __init__(
        self,
        examples_path: str | Path,
        *,
        image_size: int,
        patch_size: int,
        occupancy_threshold: float,
    ) -> None:
        if image_size <= 0 or patch_size <= 0:
            raise ValueError("image and patch sizes must be positive")
        if image_size % patch_size:
            raise ValueError("image size must be divisible by patch size")
        if occupancy_threshold < 0.0 or occupancy_threshold > 1.0:
            raise ValueError("occupancy threshold must be in [0,1]")
        self.manifest_dir = Path(examples_path).resolve().parent
        self.examples = [
            example for example in _load_examples(examples_path) if _trainable(example)
        ]
        if not self.examples:
            raise ValueError("Stage-1 manifest contains no trainable records")
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.occupancy_threshold = float(occupancy_threshold)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        image_path = Path(str(example.get("image_path") or ""))
        binary_path = Path(
            str(
                example.get("stage1_target_mask_path")
                or example.get("contact_mask_path")
                or ""
            )
        )
        soft_path = Path(
            str(
                example.get("contact_soft_path")
                or example.get("contact_soft_mask_path")
                or binary_path
            )
        )
        image_path = self.manifest_dir / image_path
        binary_path = self.manifest_dir / binary_path
        soft_path = self.manifest_dir / soft_path
        if not image_path.is_file():
            raise FileNotFoundError(f"missing Stage-1 RGB input: {image_path}")
        if not binary_path.is_file() or not soft_path.is_file():
            raise FileNotFoundError("missing Stage-1 supervision map")

        with Image.open(image_path) as opened:
            image = opened.convert("RGB").resize(
                (self.image_size, self.image_size),
                Image.Resampling.BILINEAR,
            )
        soft_array = _load_float_map(soft_path)
        soft = torch.from_numpy(soft_array).view(
            1,
            1,
            *soft_array.shape,
        )
        resized = F.interpolate(
            soft,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        patch_scores = F.avg_pool2d(
            resized,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        ).flatten()
        patch_targets = (patch_scores >= self.occupancy_threshold).to(torch.float32)
        grid = self.image_size // self.patch_size
        return {
            "sample_uid": str(example.get("sample_uid") or ""),
            "object_name": str(example.get("object_name") or "object"),
            "active_hand": str(example.get("active_hand") or "unclear"),
            "frames": [image],
            "patch_targets": patch_targets,
            "sample_weight": 1.0,
            "grid_h": grid,
            "grid_w": grid,
        }
