"""Check the ContAff environment and run the offline CPU workflows."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
CHECKS = (
    ("Package dependencies", ("-m", "pip", "check")),
    ("Grounder runtime imports", ("-c",
        "import accelerate, numpy, PIL, torch, torchvision; "
        "from peft import LoraConfig, PeftModel; "
        "from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3_5ForConditionalGeneration")),
    ("Grounder curriculum", ("-m", "grounder.training.smoke_test")),
    ("RGB feature export and Setting 1 handoff", ("-m", "training.test_export_visual")),
    ("Single-image and paired predictions", ("-m", "inference.smoke_test")),
    ("Setting 1 / Seen", ("-m", "training.smoke_test", "--split", "seen")),
    ("Setting 1 / Unseen", ("-m", "training.smoke_test", "--split", "unseen")),
    ("Setting 2 / Seen", ("-m", "setting2.smoke_test", "--regime", "seen")),
    ("Setting 2 / Unseen", ("-m", "setting2.smoke_test", "--regime", "unseen")),
)


def main():
    with TemporaryDirectory(prefix="contaff-check-") as tmp:
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HOME=str(Path(tmp) / "hf"),
                   TORCH_HOME=str(Path(tmp) / "torch"), CUDA_VISIBLE_DEVICES="",
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                   VECLIB_MAXIMUM_THREADS="2", PYTHONNOUSERSITE="1")
        env.pop("PYTHONOPTIMIZE", None)  # The workflow checks use Python assertions.
        for label, args in CHECKS:
            print(f"\n== {label} ==", flush=True)
            subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)
    print("\nPASS: Grounder and both Setting 1/2 regimes.")


if __name__ == "__main__":
    main()
