# ContAff

**Measuring Interaction Responsiveness in Contact-Aligned 3D Affordance Grounding**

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

The 3D model and response adapter use PyTorch. For RGB inference, the reference Grounder uses Transformers 5.7.0 and PEFT 0.19.1:

```bash
python -m pip install torch numpy pillow "transformers==5.7.0" "peft==0.19.1"
```

## Training

1. [Train the recursive contact Grounder](grounder/training/README.md). Run **L1** (full image, 4 × 4) → **L2** (L1 crops, 2 × 2) → **L3** (positive L2 crops, 4 × 4) → **L3 refine** (same crops, lower learning rates). Each stage resumes the previous stage's selected adapter and projector. Refinement updates the third level; inference still uses three levels.
2. [Train ContAff-Bind for Setting 1](training/README.md), then [evaluate the selected checkpoint](training/README.md#evaluate-a-checkpoint) on Seen or Unseen frames for aIoU, AP, AUC and SIM.
3. [Train and evaluate the Setting 2 response adapter](setting2/README.md): export aligned frozen endpoint features, train the adapter with the Seen or Unseen configuration, select by validation maximin, and evaluate CIoU, Direction, Magnitude and Stability.

## Single-image inference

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
