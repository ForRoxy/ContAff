# SPDX-License-Identifier: MIT
"""Input handling for label-free ContAff inference."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from grounder import binding_inputs, dino_patch_tokens
from model import ContAffBind, SharedResponseAdapter
from setting2.cache import sha256_array, sha256_file
from setting2.export_cache import HeadInputCapture, point_seed
from setting2.projection import matrix
from training.export_visual import load_encoders
from training.frames import FIELDS, normalize_xyz


def arguments(description, pair, argv):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--points", type=Path, required=True, help="Canonical [2048, 3] XYZ .npy")
    p.add_argument("--checkpoint", type=Path, required=True, help="Setting 1 final.pt")
    p.add_argument("--output", type=Path, required=True, help="A new or empty directory")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--object-name")
    p.add_argument("--active-hand", help="Hand for the image or both endpoints")
    p.add_argument("--grounder", type=Path, default=Path("checkpoints/stage1_grounder"))
    p.add_argument("--qwen", type=Path, default=Path("checkpoints/Qwen3.5-2B"))
    p.add_argument("--dino-repo", type=Path, default=Path("external/dinov2"))
    p.add_argument("--dino-weights", type=Path, default=Path("checkpoints/dinov2_vitl14_reg4_pretrain.pth"))
    for suffix in (("-a", "-b") if pair else ("",)):
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--image" + suffix, type=Path, help="Interaction RGB image")
        source.add_argument("--visual" + suffix, type=Path, help="Cached frame features (.npz)")
    if pair:
        p.add_argument("--active-hand-a")
        p.add_argument("--active-hand-b")
        p.add_argument("--seed", type=int, default=20260719, help="Base seed for shared point sampling")
        adapter = p.add_mutually_exclusive_group(required=True)
        adapter.add_argument("--selection", type=Path, help="Setting 2 selection.json")
        adapter.add_argument("--adapter-checkpoint", type=Path, help="Setting 2 checkpoint file")
    args = p.parse_args(argv)
    args.inputs = []
    for suffix in (("_a", "_b") if pair else ("",)):
        image = getattr(args, "image" + suffix)
        hand = getattr(args, "active_hand" + suffix) or args.active_hand
        if image and not (args.object_name and hand):
            p.error("RGB inference requires --object-name and the active hand for each image")
        args.inputs.append((image, getattr(args, "visual" + suffix), hand))
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        p.error("Choose a new or empty output directory")
    return args


def read_points(path):
    points = np.load(path, allow_pickle=False)
    if (not isinstance(points, np.ndarray) or points.shape != (2048, 3)
            or points.dtype.kind not in "fiu" or not np.isfinite(points).all()):
        raise ValueError("Expected a finite [2048, 3] XYZ array in canonical point order")
    xyz = normalize_xyz(points)
    if not np.isfinite(xyz).all() or not np.any(xyz):
        raise ValueError("Invalid or degenerate point cloud")
    return points, xyz


def read_visual(path, device):
    with np.load(path, allow_pickle=False) as data:
        result = {}
        for name, shape in FIELDS.items():
            value = data[name]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {name} in {path}")
            dtype = torch.bool if name.endswith("mask") else torch.float32
            result[name] = torch.as_tensor(value, device=device, dtype=dtype).unsqueeze(0)
    return result


def image_encoders(args):
    for path in (args.grounder, args.qwen, args.dino_repo, args.dino_weights):
        if not path.exists():
            raise FileNotFoundError(f"Missing visual encoder asset: {path}")
    return load_encoders(args)


def visual_inputs(args):
    encoders = None
    for image_path, visual_path, hand in args.inputs:
        if visual_path:
            yield read_visual(visual_path, args.device)
            continue
        if encoders is None:
            encoders = image_encoders(args)
        grounder, dino = encoders
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        evidence = grounder(image, object_name=args.object_name, active_hand=hand)
        yield binding_inputs(evidence, dino_patch_tokens(image, dino))


def load_adapter(args):
    path = args.adapter_checkpoint
    checkpoint_sha = sha256_file(args.checkpoint)
    if args.selection:
        decision = json.loads(args.selection.read_text())
        selected = decision["selected"]
        path = args.selection.parent / selected["checkpoint_ref"]
        if (checkpoint_sha != decision["setting1_checkpoint_sha256"]
                or sha256_file(path) != selected["checkpoint_sha256"]):
            raise ValueError("Selected weights do not match the validation decision")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "binding" in state:
        cache = state["binding"]["train_cache"]
        if cache["checkpoint_sha256"] != checkpoint_sha:
            raise ValueError("Adapter was trained with a different Setting 1 checkpoint")
        if cache["projector_sha256"] != sha256_array(matrix()):
            raise ValueError("Adapter and projection do not match")
    model = SharedResponseAdapter()
    model.load_state_dict(state.get("model", state), strict=True)
    return model.to(args.device).eval().requires_grad_(False)


@torch.inference_mode()
def infer(args):
    points, cloud = read_points(args.points)
    xyz = torch.from_numpy(cloud).unsqueeze(0).to(args.device)
    pair = len(args.inputs) == 2
    if pair:
        adapter = load_adapter(args)
        projector = torch.from_numpy(matrix()).to(args.device)
        seed, _ = point_seed(cloud, args.seed)
    binder = ContAffBind()
    binder.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    binder.to(args.device).eval().requires_grad_(False)
    # Extract both images before running the 3D network, sharing the RGB encoders.
    visuals = list(visual_inputs(args))
    scores, features = [], []
    capture = HeadInputCapture(binder) if pair else None
    key = "CONTAFF_DETERMINISTIC_FPS"
    previous = os.environ.get(key)
    try:
        os.environ[key] = "0" if pair else "1"
        for visual in visuals:
            if pair:
                torch.manual_seed(seed)
            pred = binder(xyz=xyz, **visual)["scores"].float()
            scores.append(pred)
            if pair:
                native = capture.take()
                torch.testing.assert_close(capture.replay(native), pred, rtol=0, atol=1e-6)
                # Match the float16 cache round trip in Setting 2.
                features.append((native.float() @ projector).half().float())
    finally:
        if capture:
            capture.close()
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
    if pair:
        a, b, _ = adapter(*scores, *features, xyz)
        maps = {"raw_a": scores[0], "raw_b": scores[1], "raw_delta": scores[0] - scores[1],
                "adapted_a": a, "adapted_b": b, "delta": a - b}
    else:
        maps = {"contact": scores[0]}
    if any(v.shape != (1, 2048) or not torch.isfinite(v).all() for v in maps.values()):
        raise ValueError("Invalid contact prediction")
    return points, {name: value[0].cpu().numpy() for name, value in maps.items()}


@contextmanager
def output_directory(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "predictions"
        folder.mkdir()
        yield folder
        folder.rename(dest)
