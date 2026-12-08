# Train the recursive contact Grounder

Train **L1 → L2 → L3 → L3 refine**. Each stage starts from the preceding stage's best validation-loss adapter **and visual projector**, with a fresh AdamW optimizer. L1 starts from Qwen3.5-2B. Refinement continues L3 on the same local crops at lower learning rates; it does not add a fourth level to inference.

| Stage | RGB input and query grid | Epochs | Batch per GPU | LR: main / LoRA / projector |
| --- | --- | ---: | ---: | --- |
| [L1](../../configs/grounder/l1.json) | Full frame, 4 × 4 | 5 | 8 | 8e-5 / 3e-6 / 4e-5 |
| [L2](../../configs/grounder/l2.json) | L1 cell, 2 × 2 | 3 | 8 | 3e-5 / 1e-6 / 1e-5 |
| [L3](../../configs/grounder/l3.json) | Positive L2 cell, 4 × 4 | 3 | 6 | 2e-5 / 8e-7 / 8e-6 |
| [L3 refine](../../configs/grounder/l3_refine.json) | Same L3 crops and grid | 3 | 6 | 5e-6 / 2e-7 / 2e-6 |

## Prepare the inputs

The loader expects prepared RGB frames or crops with spatially aligned object-side contact masks. Under the data root, provide `datasets/{l1,l2,l3}/splits/{train_examples,val_examples}.json`. Each manifest is a list of records or an object with a `records` list. File paths can be absolute or relative to the containing manifest.

| Record fields | Use |
| --- | --- |
| `sample_uid`, `image_path`, `object_name`, `active_hand` | Frame/crop identity, RGB input and interaction query. |
| `stage1_target_mask_path` or `contact_mask_path` | Binary target mask. |
| `contact_soft_path` or `contact_soft_mask_path` | Soft contact map; if absent, use the binary mask. |
| `stage1_trainable`, `stage1_training_label`, `frame_status`, `contact_pixel_count` | Use trainable positives (`positive`, `visible_contact`, count > 0) and trainable negatives (`negative`, `clear_negative`). |

Assign the source frame's split **before** generating crops. For the paper's protocol, exclude exact RGB overlap with downstream test images before training (frame identity, path, file hash and decoded RGB hash). For L2, use the ground-truth 2D mask to retain at most four contact roots and two clear-negative roots per frame. For L3, crop positive L2 cells. All derived RGB crops and masks inherit the source fold. Fix an auxiliary L3 validation manifest before launching the curriculum.

## Run from the repository root

Install the dependencies from the [project README](../../README.md#setup). On a CUDA machine, run:

```bash
python -m grounder.training.run \
  --backbone Qwen/Qwen3.5-2B \
  --data-root data/grounder \
  --selection-manifest data/grounder/fixed_validation/splits/val_examples.json \
  --output runs/grounder --gpus 7
```

Use `--gpus 1` for a single GPU (this changes the global batch size). Add `--dry-run` to print the four resolved commands and final selection command without loading a model or reading the data. Use a fresh output directory for a new curriculum.

All inputs are resized to 512 × 512. Mean soft-mask occupancy ≥ 0.0025 labels a patch as contact. The model reads the binary-token logits using the same patch prompts as [inference](../model.py). The vision encoder is frozen; the language LoRA (rank 32, alpha 64, dropout 0.05) and visual projector are trainable. AdamW uses bf16, seed 42, weight decay 1e-4 and gradient clipping at 1.0. BCE, Dice, focal and spatial-smoothness weights are 1, 0.75, 0.75 and 0.02; Aff routing is weighted 0.05 at L1 and 0.03 thereafter. Contact/background weights are 5:2; focal alpha/gamma are 0.55/2.

## Select and use the cascade

1. Within each stage, `adapter_best/` stores the epoch with the lowest stage validation loss. This is the checkpoint handed to the next stage.
2. With L1 and L2 fixed, compare the L3 parent and its refinement on **the same auxiliary L3 validation crops**, using patch IoU (average of per-batch IoUs, same batch size and order). Keep the higher score; an exact tie retains the parent. The paper's selected third level was the refinement.
3. Set `GrounderConfig.stage1_root` to `runs/grounder/stage1/selected_grounder`. It contains three relative links to the selected adapters plus `selection.json` with the validation manifest digest and both scores. Keep the stage directories alongside it, or dereference the links when copying the bundle.
