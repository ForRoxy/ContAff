# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ContAff authors
"""Map single-image contact evidence onto the frozen DINOv2 patch lattice."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image


@torch.no_grad()
def dino_patch_tokens(image: Image.Image, encoder: torch.nn.Module) -> torch.Tensor:
    """Encode one RGB frame with a DINOv2 ViT-L/14-reg backbone in eval mode."""
    device = next(encoder.parameters()).device
    rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    pixels = torch.from_numpy(np.array(rgb, dtype=np.float32) / 255.0)
    x = pixels.permute(2, 0, 1).unsqueeze(0).to(device)
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (x - mean) / std
    encoder.eval()
    if device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            tokens = encoder.forward_features(x)["x_norm_patchtokens"]
    else:
        tokens = encoder.forward_features(x)["x_norm_patchtokens"]
    return tokens.float()


def infer_token_grid_hw(
    token_count: int,
    grid_hw: torch.Tensor | None = None,
) -> tuple[int, int]:
    if torch.is_tensor(grid_hw):
        values = grid_hw.reshape(-1).detach().cpu().tolist()
        if (
            len(values) >= 2
            and int(values[0]) > 0
            and int(values[1]) > 0
            and int(values[0]) * int(values[1]) == int(token_count)
        ):
            return int(values[0]), int(values[1])
    side = int(round(float(token_count) ** 0.5))
    if side > 0 and side * side == int(token_count):
        return side, side
    return 1, int(token_count)


def make_patch_xy(
    batch_size: int,
    grid_hw: tuple[int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    height, width = grid_hw
    yy, xx = torch.meshgrid(
        torch.linspace(
            -1.0,
            1.0,
            int(height),
            device=device,
            dtype=dtype,
        ),
        torch.linspace(
            -1.0,
            1.0,
            int(width),
            device=device,
            dtype=dtype,
        ),
        indexing="ij",
    )
    coordinates = torch.stack(
        [xx, yy],
        dim=-1,
    ).reshape(1, int(height) * int(width), 2)
    return coordinates.expand(
        int(batch_size),
        -1,
        -1,
    ).contiguous()


def resize_patch_scores(
    scores: torch.Tensor,
    *,
    source_grid_hw: torch.Tensor | None,
    target_grid_hw: tuple[int, int],
) -> torch.Tensor:
    scores = torch.nan_to_num(
        scores.float(),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    ).clamp(0.0, 1.0)
    target_count = int(target_grid_hw[0] * target_grid_hw[1])
    if scores.shape[1] == target_count:
        return scores
    resized: list[torch.Tensor] = []
    for index in range(scores.shape[0]):
        per_item_grid = (
            source_grid_hw[index]
            if torch.is_tensor(source_grid_hw) and source_grid_hw.ndim > 1
            else source_grid_hw
        )
        source_hw = infer_token_grid_hw(
            int(scores.shape[1]),
            per_item_grid,
        )
        score_map = scores[index].reshape(
            1,
            1,
            source_hw[0],
            source_hw[1],
        )
        score_map = F.interpolate(
            score_map,
            size=target_grid_hw,
            mode="bilinear",
            align_corners=False,
        )
        resized.append(score_map.reshape(-1))
    return torch.stack(resized)


def binding_inputs(
    condition: dict[str, torch.Tensor], dino_patches: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Build the visual arguments for ContAffBind on the paper's 16 × 16 grid."""
    if dino_patches.ndim != 3 or dino_patches.shape[1:] != (256, 1024):
        raise ValueError("Expected DINOv2 patch descriptors of shape [B, 256, 1024]")
    batch = dino_patches.shape[0]
    if condition["image_patch_scores"].shape[0] != batch or condition["aff_token"].shape[0] != batch:
        raise ValueError("Grounder evidence and DINOv2 descriptors must share a batch")
    patches = dino_patches.float()
    scores = resize_patch_scores(
        condition["image_patch_scores"],
        source_grid_hw=condition["image_patch_grid_hw"],
        target_grid_hw=(16, 16),
    ).to(patches)
    return {
        "aff_token": condition["aff_token"].to(patches),
        "image_patch_tokens": patches,
        "image_patch_scores": scores,
        "image_patch_xy": make_patch_xy(batch, (16, 16), device=patches.device, dtype=patches.dtype),
        "image_patch_valid_mask": torch.ones((batch, 256), device=patches.device, dtype=torch.bool),
    }
