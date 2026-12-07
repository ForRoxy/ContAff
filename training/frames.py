# SPDX-License-Identifier: MIT
"""Frame manifests and frozen visual evidence for Setting 1."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from grounder import binding_inputs, dino_patch_tokens

FIELDS = {
    "aff_token": (1, 2048),
    "image_patch_tokens": (256, 1024),
    "image_patch_scores": (256,),
    "image_patch_xy": (256, 2),
    "image_patch_valid_mask": (256,),
}

@torch.no_grad()
def cache_visual(path, image, object_name, active_hand, grounder, dino):
    """Write one frame's frozen RGB features; point targets are separate."""
    evidence = grounder.eval()(image, object_name=object_name, active_hand=active_hand)
    fields = binding_inputs(evidence, dino_patch_tokens(image, dino))
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as handle:
        np.savez_compressed(handle, **{k: fields[k][0].detach().cpu().numpy() for k in FIELDS})


def normalize_xyz(xyz: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("point cloud must have shape [N,3]")
    xyz = xyz - xyz.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(xyz, axis=1).max()
    return xyz / max(float(scale), 1e-6)


def augment_xyz(
    xyz: np.ndarray,
    *,
    yaw_degrees: float,
    scale_jitter: float,
    coordinate_jitter: float,
) -> np.ndarray:
    """Apply index-preserving geometric augmentation."""

    xyz = np.asarray(xyz, dtype=np.float32).copy()
    if yaw_degrees > 0:
        angle = np.deg2rad(np.random.uniform(-yaw_degrees, yaw_degrees))
        cosine = np.cos(angle)
        sine = np.sin(angle)
        rotation = np.asarray(
            [
                [cosine, -sine, 0.0],
                [sine, cosine, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        xyz = xyz @ rotation.T
    if scale_jitter > 0:
        scale = np.random.uniform(
            1.0 - scale_jitter,
            1.0 + scale_jitter,
        )
        xyz *= np.float32(scale)
    if coordinate_jitter > 0:
        xyz += np.random.normal(
            0.0,
            coordinate_jitter,
            size=xyz.shape,
        ).astype(np.float32)
    return xyz



class Frames(Dataset):
    def __init__(self, manifest, augment=False):
        path = Path(manifest)
        self.root = path.resolve().parent
        self.records = json.loads(path.read_text())
        self.augment = augment
        if not isinstance(self.records, list) or not self.records:
            raise ValueError("manifest must be a non-empty JSON array")
        for r in self.records:
            if not all(isinstance(r.get(k), str) and r[k] for k in ("sample_id", "group_id", "xyz", "target", "visual")):
                raise ValueError("expected sample_id, group_id, xyz, target and visual strings")
        self.ids = {r["sample_id"] for r in self.records}
        self.groups = [r["group_id"] for r in self.records]
        if len(self.ids) != len(self.records):
            raise ValueError("duplicate sample_id in manifest")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        xyz = normalize_xyz(np.load(self.root / r["xyz"], allow_pickle=False))
        target = np.asarray(np.load(self.root / r["target"], allow_pickle=False), dtype=np.float32)
        if xyz.shape != (2048, 3) or target.shape not in ((2048,), (2048, 1)):
            raise ValueError(f"expected 2048 aligned points for {r['sample_id']}")
        if not (np.isfinite(xyz).all() and np.isfinite(target).all() and np.all((0 <= target) & (target <= 1))):
            raise ValueError("invalid geometry or contact target")
        if self.augment:
            xyz = augment_xyz(xyz, yaw_degrees=20, scale_jitter=.02, coordinate_jitter=.002)
        row = {"xyz": torch.from_numpy(xyz), "target": torch.from_numpy(target.reshape(-1))}
        with np.load(self.root / r["visual"], allow_pickle=False) as source:
            for k, shape in FIELDS.items():
                v = source[k]
                if v.shape != shape or not np.isfinite(v).all():
                    raise ValueError(f"invalid {k} in {r['visual']}")
                row[k] = torch.from_numpy(v.astype(np.bool_ if k.endswith("mask") else np.float32))
        return row
