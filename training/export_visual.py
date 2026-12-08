# SPDX-License-Identifier: MIT
"""Export RGB evidence and a frame manifest for Setting 1."""

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from PIL import Image
import torch

from grounder import GrounderConfig, RecursiveContactGrounder
from .frames import FIELDS, cache_visual


LEVELS = ("layer1_4x4_adapter_best", "layer2_local2x2_adapter_best", "layer3_local4x4_adapter_best")
REQUIRED = ("sample_id", "group_id", "rgb", "object_name", "active_hand", "xyz", "target")


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def encoder_id(args):
    # Hash local model assets once per invocation, including HF snapshot symlink targets.
    parts = {}
    def add_files(label, base, files):
        parts[label] = {p.relative_to(base).as_posix(): file_digest(p) for p in files if p.is_file()}
        if not parts[label]:
            raise ValueError(f"No model files in {base}")
    add_files("qwen", args.qwen, (p for p in args.qwen.rglob("*")
              if not any(x.startswith(".") for x in p.relative_to(args.qwen).parts)
              and p.suffix in {".safetensors", ".bin", ".json", ".txt", ".model", ".tiktoken", ".jinja", ".py"}))
    for level in LEVELS:
        directory = args.grounder / level
        add_files(level, directory, (p for p in directory.iterdir()
                  if p.suffix in {".json", ".bin", ".pt", ".safetensors"}))
    add_files("dino_code", args.dino_repo, [args.dino_repo / "hubconf.py",
              *(args.dino_repo / "dinov2").rglob("*.py")])
    parts["dino_weights"] = file_digest(args.dino_weights)
    root = Path(__file__).resolve().parents[1]
    add_files("pipeline", root, [root / name for name in
              ("grounder/model.py", "grounder/interface.py", "training/frames.py", "training/export_visual.py")])
    parts["runtime"] = {p: version(p) for p in ("torch", "torchvision", "transformers", "peft", "Pillow", "numpy")}
    parts["platform"] = [platform.system(), platform.machine(), args.device]
    if torch.device(args.device).type == "cuda":
        parts["gpu"] = [torch.cuda.get_device_name(args.device), torch.version.cuda]
    return fingerprint(parts)


def load_encoders(args):
    grounder = RecursiveContactGrounder(
        GrounderConfig(stage1_root=str(args.grounder), qwen_model_path=str(args.qwen)), device=args.device)
    grounder.load()
    dino = torch.hub.load(str(args.dino_repo), "dinov2_vitl14_reg", source="local", pretrained=False)
    dino.load_state_dict(torch.load(args.dino_weights, map_location="cpu", weights_only=True), strict=True)
    return grounder.eval(), dino.to(args.device).requires_grad_(False).eval()


def valid_fields(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(FIELDS):
                return False
            for name, shape in FIELDS.items():
                x = archive[name]
                dtype = np.bool_ if name.endswith("mask") else np.float32
                if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all():
                    return False
        return True
    except (BadZipFile, OSError, ValueError, EOFError):
        return False


def export(manifest, output, model_id, factory):
    """Preserve frame order, reuse verified entries and publish a complete manifest."""
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    final = output / "frames.json"
    if manifest == final:
        raise ValueError("Source and destination manifests must differ")
    records = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a non-empty list of RGB frame records")
    ids = set()
    for row in records:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip() for k in REQUIRED):
            raise ValueError(f"Each frame requires: {', '.join(REQUIRED)}")
        if row["sample_id"] in ids:
            raise ValueError(f"Duplicate sample_id: {row['sample_id']}")
        ids.add(row["sample_id"])
    output.mkdir(parents=True, exist_ok=True)
    marker = output / ".contaff-rgb-v1"
    if not marker.is_file():
        if any(output.iterdir()):
            raise FileExistsError(f"Use a new export directory: {output}")
        marker.touch(exist_ok=False)

    models = None
    written, rows = 0, []
    for r in records:
        rgb = (manifest.parent / r["rgb"]).read_bytes()
        key = fingerprint([model_id, r["sample_id"], r["object_name"], r["active_hand"],
                           hashlib.sha256(rgb).hexdigest()])
        directory = output / "visual" / key
        directory.mkdir(parents=True, exist_ok=True)
        path = next((p for p in sorted(directory.glob("*.npz"))
                     if p.stem == file_digest(p) and valid_fields(p)), None)
        if path is None:
            if models is None:
                models = factory()
            with TemporaryDirectory(dir=directory) as scratch, Image.open(BytesIO(rgb)) as image:
                tmp = Path(scratch) / "frame.npz"
                cache_visual(tmp, image.convert("RGB"), r["object_name"], r["active_hand"], *models)
                if not valid_fields(tmp):
                    raise ValueError(f"Invalid visual fields: {r['sample_id']}")
                path = directory / (file_digest(tmp) + ".npz")
                tmp.replace(path)
            written += 1
        row = {k: r[k] for k in ("sample_id", "group_id")}
        # Carry references into the new manifest without opening geometry or supervision.
        for k in ("xyz", "target"):
            row[k] = os.path.relpath(manifest.parent / r[k], output)
        row["visual"] = path.relative_to(output).as_posix()
        rows.append(row)
    with TemporaryDirectory(dir=output) as scratch:
        tmp = Path(scratch) / "frames.json"
        tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(final)
    return {"manifest": str(final), "frames": len(rows), "written": written, "reused": len(rows) - written}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Dedicated output directory for this partition")
    parser.add_argument("--grounder", type=Path, required=True, help="Selected three-level Grounder bundle")
    parser.add_argument("--qwen", type=Path, required=True, help="Local Qwen3.5-2B snapshot")
    parser.add_argument("--dino-repo", type=Path, required=True, help="Local DINOv2 source checkout")
    parser.add_argument("--dino-weights", type=Path, required=True, help="ViT-L/14-reg backbone state dict")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    print(json.dumps(export(args.manifest, args.output, encoder_id(args), lambda: load_encoders(args))))


if __name__ == "__main__":
    main()
