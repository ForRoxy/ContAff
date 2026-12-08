"""Choose the third-level readout on the fixed auxiliary L3 validation crops."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from .dataset import PatchQueryDataset
from .qwen_training_utils import amp_dtype, load_model, load_processor, seed_everything
from .train import PatchQueryCollator, evaluate


def choose(scores):
    if set(scores) != {"l3", "l3_refine"} or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Both candidates need a finite patch IoU.")
    return "l3_refine" if scores["l3_refine"] > scores["l3"] else "l3"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    cli = p.parse_args()
    root = cli.root.resolve()
    output = root / "selected_grounder"
    if output.exists():
        raise FileExistsError(output)
    def verify_manifest():
        if hashlib.sha256(cli.manifest.read_bytes()).hexdigest() != cli.sha256:
            raise ValueError("Fixed auxiliary validation manifest changed.")
    verify_manifest()
    args = argparse.Namespace(**json.loads((root / "l3" / "config.json").read_text()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = load_processor(args.qwen_model_path)
    (zero_id,), (one_id,) = [processor.tokenizer.encode(x, add_special_tokens=False) for x in ("0", "1")]
    data = PatchQueryDataset(cli.manifest, image_size=args.image_size, patch_size=args.descriptor_patch_size,
                             occupancy_threshold=args.patch_area_ratio_threshold)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, drop_last=False,
                        num_workers=args.num_workers, collate_fn=PatchQueryCollator(
                            processor, append_aff_token=args.append_aff_token, aff_token=args.aff_token))
    scores = {}
    for stage in ("l3", "l3_refine"):
        seed_everything(args.seed, 0)
        args.resume_adapter = str(root / stage / "adapter_best")
        model = load_model(args, device)
        scores[stage] = evaluate(model, loader, device, amp_dtype(args.amp_dtype),
                                 args, zero_id, one_id)["patch_iou"]
        del model
    verify_manifest()
    winner = choose(scores)
    levels = {"layer1_4x4_adapter_best": "l1", "layer2_local2x2_adapter_best": "l2",
              "layer3_local4x4_adapter_best": winner}
    with TemporaryDirectory(dir=root) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        for name, stage in levels.items():
            src = root / stage / "adapter_best"
            for filename in ("adapter_model.safetensors", "adapter_config.json", "visual_merger.pt"):
                if not (src / filename).is_file():
                    raise FileNotFoundError(src / filename)
            (bundle / name).symlink_to(os.path.relpath(src, output), target_is_directory=True)
        (bundle / "selection.json").write_text(json.dumps(dict(
            manifest_sha256=cli.sha256, validation_records=len(data), patch_iou=scores,
            levels=levels), indent=2) + "\n")
        bundle.rename(output)
    print(f"Selected {winner}: {scores}. Inference bundle: {output}")


if __name__ == "__main__":
    main()
