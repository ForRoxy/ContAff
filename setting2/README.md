# Setting 2: recover interaction response from frozen representations

Start from the `final.pt` produced by [Setting 1](../training/README.md). Each endpoint runs through frozen ContAff-Bind independently. The exporter captures the **input to the scalar head**, replays that head to check its heatmap, and applies a fixed 1536 → 512 semi-orthogonal projection. The [adapter](../model.py) trains on these cached features; Setting 1 stays frozen.

## 1. Export and align the endpoint caches

Use one frame manifest and one unordered-pair manifest per partition. Frame records follow the [Setting 1 format](../training/README.md#prepare-frame-manifests): `sample_id`, `group_id`, `xyz`, `target`, `visual`. Array paths are relative to the frame manifest. The visual file contains the frozen Aff token, DINOv2 patch descriptors, patch scores, XY and validity mask.

Each pair record contains `pair_id`, `group_id`, `a_sample_id`, and `b_sample_id`. Provide a JSON array or an object with a `pairs` array. Both endpoints must belong to that group and use the same canonical 2,048 points in the same order. Point-cloud hashes seed FPS consistently across images. The loader checks A/B coordinates index by index. Each referenced frame is exported once.

Run these commands in the repository root in the same shell. Use `seen` or `unseen` for the regime:

```bash
set -eu
regime=seen
data="manifests/$regime"
ckpt="runs/$regime-full/final.pt"
run="runs/setting2-$regime"
mkdir -p "$run"

for part in train val; do
  python -m setting2.export_cache --regime "$regime" --split "$part" \
    --records-json "$data/$part.json" --pair-manifest "$data/${part}_pairs.json" \
    --checkpoint "$ckpt" --output "$run/cache-$part"
done
```

The projection is generated locally from a fixed Rademacher sequence and sign-corrected QR. Each cache records the projection and checkpoint hashes; training and evaluation require consistent projections and weights.

## 2. Train and select on validation

```bash
python -m setting2.schedule --train-cache "$run/cache-train" --output "$run/schedule"
python -m setting2.train --config "configs/setting2/$regime.json" \
  --train-cache "$run/cache-train" --val-cache "$run/cache-val" \
  --schedule "$run/schedule" --output "$run/adapter" --verify-cache-hashes
selection="$run/adapter/selection.json"
python -m setting2.select_validation --run-completion "$run/adapter/complete.json" --output "$selection"
python -m setting2.evaluate --selection "$selection" --cache "$run/cache-val" \
  --output "$run/validation.json" --verify-cache-hashes
```

Both [Seen](../configs/setting2/seen.json) and [Unseen](../configs/setting2/unseen.json) train for 1,200 AdamW steps. Each update samples eight groups, four pairs per group and 256 point indices shared by A and B. Endpoint MSE/BCE and continuous signed-delta Smooth L1 (beta 0.03) supervise recovery, with identity, gain and residual regularization. Seen/Unseen use delta weights 6/8, target-energy coefficients 64/32, and identity weights 0.25/0.20. The schedule uses pair and group indices, not response magnitudes.

Evaluate candidate steps 300, 600, 900 and 1,200 on all validation points. Normalize each of the four scores by its best value across these checkpoints, then maximize the smallest normalized score. Break ties by normalized geometric mean, absolute geometric mean, then earlier step. Keep `selection.json` beside `complete.json` and the `checkpoints/` directory.

## 3. Evaluate the selected checkpoint

Lock the selected adapter and the held-out manifests, export predictions, then attach the targets in a separate process:

```bash
adapter_ckpt=$(python -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(p.parent / json.loads(p.read_text())["selected"]["checkpoint_ref"])' "$selection")
lock="$run/test-release.json"
python -m setting2.release_test --validation-decision "$selection" \
  --setting1-checkpoint "$ckpt" --adapter-checkpoint "$adapter_ckpt" \
  --test-records "$data/test.json" --test-pair-manifest "$data/test_pairs.json" --output "$lock"
python -m setting2.export_cache --regime "$regime" --split test --checkpoint "$ckpt" \
  --records-json "$data/test.json" --pair-manifest "$data/test_pairs.json" \
  --test-release-lock "$lock" --output "$run/cache-test"
python -m setting2.seal_test_cache --prediction-cache "$run/cache-test" \
  --records-json "$data/test.json" --test-release-lock "$lock"
python -m setting2.evaluate --selection "$selection" --cache "$run/cache-test" \
  --test-release-lock "$lock" --verify-cache-hashes --output "$run/test.json"
```

The four primary values are in `metrics`. Accumulate point counts and sums within each object group first, then average groups equally.

| Metric | JSON key | Definition |
| --- | --- | --- |
| CIoU | `change_iou` | IoU between target change (absolute delta ≥ 0.08) and predicted change (absolute delta ≥ 0.03). |
| Direction | `direction` | Fraction of target-changed points with matching, nonzero signs. |
| Magnitude | `magnitude` | On target-changed points, let r be summed absolute predicted change divided by summed absolute target change. Score min(r, 1/r), or zero for zero predicted magnitude. |
| Stability | `stable` | Fraction of target-stable points (absolute delta ≤ 0.03) whose predicted absolute delta is ≤ 0.03. |

## Run the integration test

```bash
OMP_NUM_THREADS=2 python -m setting2.smoke_test --regime seen
OMP_NUM_THREADS=2 python -m setting2.smoke_test --regime unseen
```

Each run generates a fresh point cloud and two endpoint feature records for each partition in a temporary directory. It runs the actual ContAff-Bind forward pass and two adapter updates, reloads the validation-selected checkpoint, and scores a separate generated pair. The test also verifies that held-out predictions can be exported before target files exist and that a permuted endpoint is rejected.
