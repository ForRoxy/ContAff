"""Launch the four-stage Grounder curriculum, then select its inference bundle."""

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from string import Template

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "grounder"
STAGES = ("l1", "l2", "l3", "l3_refine")


def settings(stage):
    cfg = json.loads((CONFIGS / (stage + ".json")).read_text())
    inherited = settings(Path(cfg["extends"]).stem) if "extends" in cfg else {}
    return {**inherited, **cfg["args"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--selection-manifest", type=Path, required=True)
    p.add_argument("--backbone", default="Qwen/Qwen3.5-2B")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.gpus < 1:
        p.error("--gpus must be positive")
    data, out, manifest = (v.resolve() for v in (args.data_root, args.output, args.selection_manifest))
    env = dict(CONTAFF_STAGE1_DATA_ROOT=str(data), CONTAFF_OUTPUT_ROOT=str(out),
               CONTAFF_QWEN_MODEL_PATH=args.backbone)
    digest = "<fixed-validation-sha256>"
    if not args.dry_run:
        if (out / "stage1").exists():
            p.error("Use a fresh output directory.")
        for stage in STAGES[:3]:
            for split in ("train", "val"):
                path = data / "datasets" / stage / "splits" / f"{split}_examples.json"
                if not path.is_file():
                    p.error(f"Missing manifest: {path}")
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    def launch(cmd):
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)
    for stage in STAGES:
        cmd = [sys.executable, "-m"]
        if args.gpus > 1:
            cmd += ["torch.distributed.run", "--standalone", f"--nproc-per-node={args.gpus}", "-m"]
        cmd.append("grounder.training.train")
        for k, v in settings(stage).items():
            flag = "--" + k.replace("_", "-")
            if isinstance(v, bool):
                if v:
                    cmd.append(flag)
            else:
                cmd += [flag, Template(str(v)).substitute(env)]
        launch(cmd)
    launch([sys.executable, "-m", "grounder.training.select", "--root", str(out / "stage1"),
            "--manifest", str(manifest), "--sha256", digest])


if __name__ == "__main__":
    main()
