# ContAff

**Measuring Interaction Responsiveness in Contact-Aligned 3D Affordance Grounding**

[![arXiv:2612.33503](https://img.shields.io/badge/arXiv-2612.33503-b31b1b.svg)](https://arxiv.org/abs/2612.33503)

[Project page](https://forroxy.github.io/ContAff/index.html) · [Interactive examples](https://forroxy.github.io/ContAff/index.html#examples)

A hand can hold the same bottle by its body or by its pump. ContAff studies whether a predicted 3D contact map follows that change. **ContAff-Bind** grounds contact in the RGB image, routes dense visual evidence, and binds it to the object's 3D surface.

![ContAff-Bind architecture: recursive contact grounding, Aff-token routing, and contact-calibrated surface binding](https://forroxy.github.io/ContAff/media/pipeline.jpg)

## Model components

| Component | Implementation |
| --- | --- |
| Recursive contact grounder | [grounder/model.py](grounder/model.py) — Qwen patch queries on a 4 × 4 full-image grid, followed by 2 × 2 and 4 × 4 refinement within selected cells. A separate full-image readout supplies the Aff token. |
| Dense visual field | [grounder/interface.py](grounder/interface.py) — extract DINOv2 patch descriptors and align the contact scores to the same 16 × 16 lattice. |
| Single-interaction grounding | [model.py](model.py) · `ContAffBind` — route the patches, append the global Aff token, and bind the resulting field to two PointNet++ anchor scales. The decoder predicts one contact score per surface point. |
| Pair response | [model.py](model.py) · `SharedResponseAdapter` — recover the signed contact change from two frozen heatmaps and their point features, projected to a common 512-D interface. |

## Setup

From the repository root, create a Python 3.12 environment. The CPU workflow was checked with CPython 3.12.14 on Apple silicon. [requirements.txt](requirements.txt) pins the public code's runtime dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### CPU setup

On macOS (Apple silicon), install directly:

```bash
python -m pip install -r requirements.txt
```

On Linux x86-64, install the CPU wheels first:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### CUDA setup for training

On a Linux x86-64 NVIDIA host with a CUDA 12.6-compatible driver, use a fresh environment and install the [PyTorch CUDA 12.6 wheels](https://pytorch.org/get-started/previous-versions/#v280) before the remaining packages:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(), torch.version.cuda, torch.ones(1, device="cuda").item())'
```

The Grounder curriculum uses bfloat16. On its training GPUs, check `torch.cuda.is_bf16_supported()` before launching it.

### Check the installation

```bash
python scripts/check_install.py
```

This command checks dependencies and Qwen/PEFT imports, runs the Grounder curriculum tests, then exercises Setting 1 and Setting 2 on CPU for both Seen and Unseen. The tests generate their own inputs and temporary checkpoints; no dataset or pretrained weights are needed. A successful run ends with `PASS: Grounder and both Setting 1/2 regimes.`

## Training

Use the output of each stage as the input to the next. From Setting 1 onward, keep Seen and Unseen checkpoints and manifests separate.

| Stage and instructions | Input | Output for the next stage |
| --- | --- | --- |
| [Train and select the Grounder](grounder/training/README.md#run-from-the-repository-root) | Qwen3.5-2B, RGB frames/crops, contact masks and auxiliary manifests | `runs/grounder/stage1/selected_grounder/` → `GrounderConfig.stage1_root`. L1 → L2 → L3 → L3 refine yields three inference adapters. |
| [Batch-export RGB features](training/README.md#batch-export-rgb-features) | Selected Grounder, frozen DINOv2, frame RGB, object name and active hand | One visual `.npz` per frame and a ready-to-train `frames.json` per partition. |
| [Train ContAff-Bind](training/README.md#fit-and-select) | Frame manifests with visual features, canonical XYZ and continuous 3D targets | `runs/<regime>-full/final.pt` → [Setting 1 evaluation](training/README.md#evaluate-a-checkpoint) or Setting 2 export. |
| [Export Setting 2 caches](setting2/README.md#1-export-and-align-the-endpoint-caches) | Matching `final.pt`, frame manifests and unordered A/B pair manifests | `cache-train/` and `cache-val/`: endpoint heatmaps, 512-D features, XYZ, targets and pair indices. |
| [Train and select the response adapter](setting2/README.md#2-train-and-select-on-validation) | Training and validation caches, paired schedule and regime config | `adapter/selection.json` → `selected.checkpoint_ref` points to the adapter weights for [Setting 2 evaluation](setting2/README.md#3-evaluate-the-selected-checkpoint). |

## Inference on your own images

Use a canonical XYZ array of shape `[2048, 3]` in NumPy format. Both commands preserve point order and export the original coordinates in the colored PLY files. No ground-truth heatmap, mask or dataset manifest is required.

Run from the repository root with the [selected Grounder](grounder/training/README.md#select-and-use-the-cascade), a local Qwen snapshot and DINOv2 ViT-L/14 with registers. The RGB commands use the following paths by default; override them with the flags shown.

| Flag | Default path |
| --- | --- |
| `--grounder` | `checkpoints/stage1_grounder/` |
| `--qwen` | `checkpoints/Qwen3.5-2B/` |
| `--dino-repo` | `external/dinov2/` (trusted local source checkout) |
| `--dino-weights` | `checkpoints/dinov2_vitl14_reg4_pretrain.pth` |

### Single-image prediction

```bash
python -m inference.predict \
  --image interaction.jpg --points object.npy \
  --object-name bottle --active-hand right \
  --checkpoint checkpoints/seen/final.pt --output results/single
```

The [single-image command](inference/predict.py) writes `contact.npy` (one float32 score in [0, 1] per point), `contact.ply` (XYZ, RGB and score), and `preview.png` (XY, XZ and YZ projections).

### Paired prediction

Use two interactions with the **same object** and one shared point cloud. Use the same Setting 1 checkpoint that produced the adapter's training features.

```bash
python -m inference.predict_pair \
  --image-a grasp_a.jpg --image-b grasp_b.jpg --points object.npy \
  --object-name bottle --active-hand right \
  --checkpoint checkpoints/seen/final.pt \
  --selection runs/setting2-seen/adapter/selection.json \
  --output results/pair
```

The [paired command](inference/predict_pair.py) loads the weights referenced by [the validation decision](setting2/README.md#2-train-and-select-on-validation). To load a checkpoint directly, replace `--selection ...` with `--adapter-checkpoint path/to/step_XXXX.pt`. Use `--active-hand-a left --active-hand-b right` when the hands differ.

| Files (each as `.npy` and `.ply`) | Values |
| --- | --- |
| `raw_a`, `raw_b`, `raw_delta` | Frozen A and B predictions and their difference |
| `adapted_a`, `adapted_b`, `delta` | Recovered endpoints and their signed difference |

Both differences are **A minus B**: red means stronger contact in A, blue means stronger contact in B. The two rows of `preview.png` use the same view and a common symmetric change scale. Single-image inference follows Setting 1 deterministic sampling; paired inference follows Setting 2 with a shared point-cloud seed and the fixed 512-D projection.

For [cached visual features](training/README.md#batch-export-rgb-features), replace `--image` with `--visual frame.npz`, or use `--visual-a a.npz --visual-b b.npz`. Cached endpoints need no RGB encoders or query flags. Each command expects a new or empty output directory. Run `python -m inference.smoke_test` for the offline checks.

### Single-image Python API

With a configured Grounder, a DINOv2 ViT-L/14-reg encoder and a trained `ContAffBind` on the same device:

```python
import torch
from grounder import binding_inputs, dino_patch_tokens

@torch.inference_mode()
def contact_map(image, xyz, object_name, active_hand, grounder, dino, binder):
    evidence = grounder(image, object_name=object_name, active_hand=active_hand)
    patches = dino_patch_tokens(image, dino)
    visual = binding_inputs(evidence, patches)
    return binder.eval()(xyz=xyz, **visual)["scores"]
```

Here `image` is a PIL image and `xyz` has shape `[1, N, 3]` in canonical point order. The output has shape `[1, N]`; the paper uses 2,048 points. The Grounder produces contact evidence, while DINOv2 supplies the RGB patch descriptors.

### Configure the Grounder

Point `stage1_root` at the three level-specific adapters:

```python
from grounder import GrounderConfig, RecursiveContactGrounder

grounder = RecursiveContactGrounder(
    GrounderConfig(
        qwen_model_path="Qwen/Qwen3.5-2B",
        stage1_root="checkpoints/stage1_grounder",
    ),
    device="cuda",
).eval()
```

```text
checkpoints/stage1_grounder/
├── layer1_4x4_adapter_best/
├── layer2_local2x2_adapter_best/
└── layer3_local4x4_adapter_best/
```

Each level uses its PEFT adapter and loads its `visual_merger.pt` when present. The RGB grounder takes the target object name and active hand as the interaction query.

## License

[MIT](LICENSE). PointNet++ geometry credits are in [model.py](model.py).
