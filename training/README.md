# Train ContAff-Bind: Setting 1

Run Seen and Unseen separately. A training observation is one canonical point
cloud paired with one image's frozen contact evidence and continuous 3D target.
The optimizer updates the single-interaction predictor, including the Router
and the two surface-binding blocks.

For a CPU check with synthetic frames, run `OMP_NUM_THREADS=2 python -m training.smoke_test`.
This trains for two epochs, evaluates the exported checkpoint in a separate process,
and checks that all four scores match validation at the selected epoch.

## Prepare frame manifests

### Batch-export RGB features

Prepare one JSON list per partition. Each record identifies the RGB frame, its interaction query, and the geometry and target paths to carry forward:

```json
[{"sample_id":"frame-a","group_id":"object-3","rgb":"images/frame-a.png","object_name":"cup","active_hand":"left","xyz":"geometry/object-3.npy","target":"targets/frame-a.npy"}]
```

Paths are relative to the input manifest. Use a local Qwen3.5-2B snapshot, the [selected Grounder bundle](../grounder/training/README.md#select-and-use-the-cascade), a trusted checkout of [DINOv2](https://github.com/facebookresearch/dinov2), and the ViT-L/14 **with registers** backbone state dict. From the repository root:

```bash
regime=seen
for part in train val; do
  python -m training.export_visual \
    --manifest "manifests/$regime/$part-rgb.json" --output "runs/visual/$regime/$part" \
    --grounder runs/grounder/stage1/selected_grounder --qwen checkpoints/Qwen3.5-2B \
    --dino-repo external/dinov2 --dino-weights checkpoints/dinov2_vitl14_reg4_pretrain.pth \
    --device cuda:0
done

python -m training.setting1 --split "$regime" \
  --train "runs/visual/$regime/train/frames.json" --val "runs/visual/$regime/val/frames.json" \
  --device cuda:0 --output "runs/$regime-full"
```

Use `regime=unseen` for the Unseen manifests. The exporter loads the encoders once when inference is needed. It preserves frame IDs, groups and row order, and rewrites geometry and target **paths** relative to the new manifest without reading those files. The source manifest stays unchanged.

To resume, rerun the same export command. Cache keys bind the RGB bytes and query to the model assets and implementation. Before reuse, each archive is checked for its SHA-256, five fields, shapes, dtypes and finite values. A changed frame or query is re-exported. `frames.json` is replaced only after the whole partition succeeds. Use a separate output directory per partition and run one exporter per directory.

### Frame format and single-frame API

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

## Evaluate a checkpoint

From the repository root, pass the selected weights and the matching frame manifest:

```bash
python -m training.evaluate_setting1 --split seen --checkpoint runs/seen-full/final.pt \
  --manifest manifests/seen/test.json --output runs/seen-full/test-metrics.json

python -m training.evaluate_setting1 --split unseen --checkpoint runs/unseen-full/final.pt \
  --manifest manifests/unseen/test.json --output runs/unseen-full/test-metrics.json
```

The evaluator processes the manifest in order, without augmentation or checkpoint selection.
It prints the four scores and writes them under `metrics` in a new JSON file, along with
the frame count, checkpoint and manifest hashes, seed and prediction thresholds.
The same metric implementation serves training validation and standalone evaluation:
aIoU averages over 11 fixed prediction thresholds, AP and ROC-AUC use the target
cutoff of 0.1, and SIM uses the continuous target heatmap.

To check an existing training run, pass its validation manifest in place of the test
manifest and use its validation seed, batch size and device. The defaults are
`--seed 20260608 --batch-size 8`; use `--device cpu` for CPU evaluation.
