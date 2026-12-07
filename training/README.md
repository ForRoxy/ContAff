# Train ContAff-Bind: Setting 1

Run Seen and Unseen separately. A training observation is one canonical point
cloud paired with one image's frozen contact evidence and continuous 3D target.
The optimizer updates the single-interaction predictor, including the Router
and the two surface-binding blocks.

For a CPU check with synthetic frames, run `OMP_NUM_THREADS=2 python -m training.smoke_test`.
This executes two training epochs, validates the selection and reloads the exported weights.

## Prepare frame manifests

Use the official training/validation split for the chosen regime. Each manifest
is a JSON array, with one record per frame:

```json
[{"sample_id":"frame-a","group_id":"object-3","xyz":"geometry/object-3.npy","target":"targets/frame-a.npy","visual":"visual/frame-a.npz"}]
```

Paths are relative to the manifest. Supply XYZ as a float array of shape
`[2048,3]` and the target as a continuous `[2048]` array in the same point
order. Write the visual inputs from the same frame once, using the configured
frozen encoders described in the [project README](../README.md):

```python
from training.frames import cache_visual

cache_visual("visual/frame-a.npz", image, object_name, active_hand, grounder, dino)
```

The helper stores the Aff token, DINOv2 patches, aligned patch scores,
coordinates and validity mask. Cache creation takes visual inputs only.

## Fit and select

The released Setting-1 trainer uses the same budget for each split:

| Setting | Default |
| --- | --- |
| Training length | 40 epochs per split |
| Batch size | 8 frames per update |
| Optimizer | AdamW, constant learning rate `2e-4` |
| Weight decay | `1e-4` |
| Gradient clipping | max norm `1.0` |
| Seeds | training `42`; validation `20260608` |

From the repository root, train each split separately:

```bash
python -m training.setting1 --split seen \
    --train manifests/seen/train.json --val manifests/seen/val.json \
    --device cuda:0 --output runs/seen-full

python -m training.setting1 --split unseen \
    --train manifests/unseen/train.json --val manifests/unseen/val.json \
    --device cuda:0 --output runs/unseen-full
```

Each run records the effective settings and selected epoch in `selection.json`.

The trainer samples object groups uniformly, normalizes XYZ, and minimizes
the Setting-1 objective with AdamW and gradient clipping. In the Unseen
training loader, geometry augmentation preserves point order. Visual
features stay frozen. The final heatmap objective combines focal Tversky,
region BCE, local Smooth-L1 and area calibration. The Router, intermediate
anchors and surface binding contribute with weights 0.05, 0.20 and 0.50.

After each epoch, evaluation on the validation frames computes aIoU across
the 11 fixed prediction thresholds, AP, ROC-AUC and SIM. For each metric,
divide the epoch score by that metric's best validation score across epochs.
Select the epoch with the highest minimum of these four ratios, breaking
ties by normalized geometric mean, absolute geometric mean, then earlier epoch.

The run writes `final.pt` (the selected model state dictionary) and
`selection.json` (training settings, manifest hashes, per-epoch metrics
and selected epoch). Allow temporary disk space for a model state per epoch
until validation selection finishes. Use a new output directory for each run.

```python
import torch
from model import ContAffBind

model = ContAffBind()
model.load_state_dict(torch.load("runs/seen-full/final.pt", map_location="cpu", weights_only=True))
model.eval()
```
