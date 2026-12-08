# SPDX-License-Identifier: MIT
"""Patch-query Stage-1 training with Qwen token logits.

Paper mapping: Main Sec. 4.2 and Supplement Sec. E.1.

The Grounder uses fixed patch queries:

    PATCH_00 <bin>
    PATCH_01 <bin>
    ...

For each ``<bin>`` position we read the Qwen LM-head logits for tokens
``"0"`` and ``"1"`` directly.  No segmentation decoder/head is added, and
training/inference use the same scoring path.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..model import _find_subsequence as find_subsequence, patchquery_block, patchquery_prompt
from .dataset import PatchQueryDataset, SUBSET_ROOT
from .qwen_training_utils import (
    amp_dtype,
    cleanup_distributed,
    get_visual_merger,
    load_model,
    load_processor,
    optimizer_groups,
    seed_everything,
    setup_distributed,
)

DEFAULT_QWEN35_2B_PATH = os.environ.get("CONTAFF_QWEN_MODEL_PATH", "Qwen/Qwen3.5-2B")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset-root", default=str(SUBSET_ROOT))
    parser.add_argument("--qwen-model-path", default=str(DEFAULT_QWEN35_2B_PATH))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-adapter", default="")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4, help="per-GPU batch size")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--descriptor-patch-size", type=int, required=True)
    parser.add_argument("--patch-area-ratio-threshold", type=float, default=0.0025)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--qwen-lora-lr", type=float, default=3e-6)
    parser.add_argument("--qwen-vision-projector-lr", type=float, default=4e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16", "none"])
    parser.add_argument("--qwen-lora-r", type=int, default=32)
    parser.add_argument("--qwen-lora-alpha", type=int, default=64)
    parser.add_argument("--qwen-lora-dropout", type=float, default=0.05)
    parser.add_argument("--train-qwen-vision-projector", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--dice-weight", type=float, default=0.75)
    parser.add_argument("--focal-weight", type=float, default=0.75)
    parser.add_argument("--spatial-weight", type=float, default=0.02)
    parser.add_argument("--focal-alpha", type=float, default=0.55)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--contact-token-weight", type=float, default=5.0)
    parser.add_argument("--background-token-weight", type=float, default=2.0)
    parser.add_argument("--append-aff-token", action="store_true")
    parser.add_argument("--aff-token", default="<aff>")
    parser.add_argument("--aff-routing-weight", type=float, default=0.15)
    parser.add_argument("--aff-routing-temperature", type=float, default=0.1)
    parser.add_argument("--answer-only-logits", action="store_true")
    parser.add_argument("--log-every", type=int, default=20)
    return parser.parse_args()


class PatchQueryCollator:
    def __init__(
        self,
        processor,
        *,
        input_modality: str = "image",
        append_aff_token: bool = True,
        aff_token: str = "<aff>",
    ) -> None:
        if input_modality != "image":
            raise ValueError(
                "patch-query Stage1 currently expects single-image samples"
            )
        self.processor = processor
        self.input_modality = input_modality
        self.append_aff_token = bool(append_aff_token)
        self.aff_token = aff_token
        self.query_patterns: dict[int, list[int]] = {}
        self.aff_pattern = self.processor.tokenizer.encode(
            f"AFF {self.aff_token}", add_special_tokens=False
        )

    def _pattern(self, idx: int) -> list[int]:
        if idx not in self.query_patterns:
            self.query_patterns[idx] = self.processor.tokenizer.encode(
                f"PATCH_{idx:02d} <bin>",
                add_special_tokens=False,
            )
        return self.query_patterns[idx]

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        texts: list[str] = []
        images = []
        targets: list[Tensor] = []
        sample_weights = []
        sample_uids = []
        grid_sizes = []
        for sample in samples:
            grid_h = int(sample["grid_h"])
            grid_w = int(sample["grid_w"])
            prompt = patchquery_prompt(
                object_name=sample.get("object_name", "object"),
                active_hand=str(sample.get("active_hand", "")),
                grid_h=grid_h,
                grid_w=grid_w,
            )
            block = patchquery_block(
                grid_h,
                grid_w,
                append_aff_token=self.append_aff_token,
                aff_token=self.aff_token,
            )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": sample["frames"][0]},
                        {"type": "text", "text": prompt},
                    ],
                },
                {"role": "assistant", "content": block},
            ]
            texts.append(
                self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
            images.append(sample["frames"][0])
            target = sample["patch_targets"].reshape(-1).float()
            expected = grid_h * grid_w
            if int(target.numel()) != expected:
                raise ValueError(
                    f"target size mismatch for {sample.get('sample_uid')}: "
                    f"{target.numel()} vs {expected}"
                )
            targets.append(target)
            sample_weights.append(float(sample.get("sample_weight", 1.0)))
            sample_uids.append(str(sample.get("sample_uid", "")))
            grid_sizes.append((grid_h, grid_w))

        batch = self.processor(
            text=texts, images=images, padding=True, return_tensors="pt"
        )
        input_ids = batch["input_ids"]
        max_queries = max(target.numel() for target in targets)
        query_positions = torch.full((len(samples), max_queries), -1, dtype=torch.long)
        aff_positions = torch.full((len(samples),), -1, dtype=torch.long)
        for row_idx, target in enumerate(targets):
            for qidx in range(int(target.numel())):
                pattern = self._pattern(qidx)
                start = find_subsequence(input_ids[row_idx], pattern)
                if start < 0:
                    decoded = self.processor.tokenizer.decode(input_ids[row_idx])
                    raise ValueError(
                        f"failed to locate PATCH_{qidx:02d} in sample {sample_uids[row_idx]}\n{decoded[:1000]}"
                    )
                query_positions[row_idx, qidx] = start + len(pattern) - 1
            if self.append_aff_token:
                aff_start = find_subsequence(input_ids[row_idx], self.aff_pattern)
                if aff_start >= 0:
                    aff_positions[row_idx] = aff_start + len(self.aff_pattern) - 1

        batch["patch_targets"] = torch.stack(targets, dim=0)
        batch["query_positions"] = query_positions
        batch["query_valid_mask"] = query_positions.ge(0)
        batch["sample_weight"] = torch.tensor(sample_weights, dtype=torch.float32)
        batch["sample_uid"] = sample_uids
        batch["grid_sizes"] = grid_sizes
        batch["aff_token_positions"] = aff_positions
        return batch


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for key, value in batch.items():
        out[key] = (
            value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        )
    return out


def all_ranks_finite(value: Tensor) -> bool:
    flag = torch.tensor(
        [1.0 if torch.isfinite(value.detach()).all() else 0.0], device=value.device
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item() > 0.5)


def query_logits_to_fg(
    logits: Tensor,
    query_positions: Tensor,
    *,
    zero_token_id: int,
    one_token_id: int,
    logits_start: int = 0,
) -> Tensor:
    local_pos = query_positions - int(logits_start)
    if bool((local_pos < 0).any().item()) or bool(
        (local_pos >= logits.shape[1]).any().item()
    ):
        raise RuntimeError("query positions are outside kept logits window")
    pair_ids = torch.tensor(
        [zero_token_id, one_token_id], dtype=torch.long, device=logits.device
    )
    rows = (
        torch.arange(logits.shape[0], device=logits.device)
        .unsqueeze(1)
        .expand_as(local_pos)
    )
    pair_logits = logits[rows, local_pos][:, :, pair_ids].float()
    return pair_logits[:, :, 1] - pair_logits[:, :, 0]


def patchquery_multiloss(
    fg_logits: Tensor,
    targets: Tensor,
    *,
    contact_token_weight: float,
    background_token_weight: float,
    bce_weight: float,
    dice_weight: float,
    focal_weight: float,
    spatial_weight: float,
    focal_alpha: float,
    focal_gamma: float,
    sample_weights: Tensor | None,
) -> tuple[Tensor, dict[str, Tensor]]:
    targets = targets.float()
    probs = torch.sigmoid(fg_logits.float())
    weights = torch.where(
        targets.bool(),
        torch.full_like(targets, float(contact_token_weight)),
        torch.full_like(targets, float(background_token_weight)),
    )
    bce_raw = torch.nn.functional.binary_cross_entropy_with_logits(
        fg_logits.float(),
        targets,
        reduction="none",
    )
    denom = weights.sum(dim=1).clamp_min(1.0)
    bce = (bce_raw * weights).sum(dim=1) / denom

    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = float(focal_alpha) * targets + (1.0 - float(focal_alpha)) * (
        1.0 - targets
    )
    focal = alpha_t * (1.0 - p_t).clamp_min(0.0).pow(float(focal_gamma)) * bce_raw
    focal_loss = (focal * weights).sum(dim=1) / denom

    eps = 1e-6
    dice = 1.0 - (
        (2.0 * (probs * targets).sum(dim=1) + eps)
        / (probs.sum(dim=1) + targets.sum(dim=1) + eps)
    )

    spatial = fg_logits.new_zeros((fg_logits.shape[0],), dtype=torch.float32)
    side = int(math.sqrt(int(fg_logits.shape[1])))
    if side * side == int(fg_logits.shape[1]) and side > 1:
        grid = probs.reshape(probs.shape[0], side, side)
        spatial = 0.5 * (
            (grid[:, 1:, :] - grid[:, :-1, :]).abs().mean(dim=(1, 2))
            + (grid[:, :, 1:] - grid[:, :, :-1]).abs().mean(dim=(1, 2))
        )

    per_sample = (
        float(bce_weight) * bce
        + float(dice_weight) * dice
        + float(focal_weight) * focal_loss
        + float(spatial_weight) * spatial
    )
    if sample_weights is not None:
        per_sample = per_sample * sample_weights.to(per_sample.device).float()
    loss = per_sample.mean()
    return loss, {
        "loss_bce": bce.mean().detach(),
        "loss_dice": dice.mean().detach(),
        "loss_focal": focal_loss.mean().detach(),
        "loss_spatial": spatial.mean().detach(),
        "pred_fg": (probs >= 0.5).float().mean().detach(),
        "p_contact": probs.mean().detach(),
    }


def aff_routing_loss(
    hidden: Tensor | None,
    query_positions: Tensor,
    aff_token_positions: Tensor,
    targets: Tensor,
    *,
    temperature: float,
    contact_token_weight: float,
    background_token_weight: float,
    sample_weights: Tensor | None,
) -> tuple[Tensor, dict[str, Tensor]]:
    if hidden is None:
        zero = query_positions.new_zeros((), dtype=torch.float32)
        return zero, {"aff_routing_pos_prob": zero, "aff_routing_neg_prob": zero}
    temperature = max(float(temperature), 1e-4)
    losses: list[Tensor] = []
    pos_probs: list[Tensor] = []
    neg_probs: list[Tensor] = []
    for bidx in range(hidden.shape[0]):
        aff_pos = int(aff_token_positions[bidx].item())
        if aff_pos < 0 or aff_pos >= hidden.shape[1]:
            continue
        qpos = query_positions[bidx]
        qpos = qpos[qpos >= 0]
        if qpos.numel() == 0:
            continue
        y = targets[bidx, : qpos.numel()].float()
        aff = torch.nn.functional.normalize(hidden[bidx, aff_pos].float(), dim=0)
        keys = torch.nn.functional.normalize(hidden[bidx, qpos].float(), dim=1)
        logits = torch.matmul(keys, aff) / temperature
        weights = torch.where(
            y.bool(),
            torch.full_like(y, float(contact_token_weight)),
            torch.full_like(y, float(background_token_weight)),
        )
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y, reduction="none"
        )
        loss = (loss * weights).sum() / weights.sum().clamp_min(1.0)
        if sample_weights is not None:
            loss = loss * sample_weights[bidx].float()
        losses.append(loss)
        probs = torch.sigmoid(logits.detach())
        if bool(y.gt(0.5).any().item()):
            pos_probs.append(probs[y.gt(0.5)].mean())
        if bool(y.lt(0.5).any().item()):
            neg_probs.append(probs[y.lt(0.5)].mean())
    if not losses:
        zero = hidden.new_zeros(())
        return zero, {
            "aff_routing_pos_prob": zero.detach(),
            "aff_routing_neg_prob": zero.detach(),
        }
    return torch.stack(losses).mean(), {
        "aff_routing_pos_prob": torch.stack(pos_probs).mean().detach()
        if pos_probs
        else hidden.new_zeros(()),
        "aff_routing_neg_prob": torch.stack(neg_probs).mean().detach()
        if neg_probs
        else hidden.new_zeros(()),
    }


def model_forward_loss(
    model,
    model_inputs: dict[str, Tensor],
    *,
    zero_token_id: int,
    one_token_id: int,
    contact_token_weight: float,
    background_token_weight: float,
    bce_weight: float,
    dice_weight: float,
    focal_weight: float,
    spatial_weight: float,
    focal_alpha: float,
    focal_gamma: float,
    aff_routing_weight: float,
    aff_routing_temperature: float,
    answer_only_logits: bool,
) -> tuple[Tensor, dict[str, Tensor]]:
    targets = model_inputs.pop("patch_targets")
    query_positions = model_inputs.pop("query_positions")
    model_inputs.pop("query_valid_mask", None)
    sample_weights = model_inputs.pop("sample_weight", None)
    aff_positions = model_inputs.pop("aff_token_positions", None)
    min_query = int(query_positions[query_positions >= 0].min().item())
    logits_to_keep = (
        int(model_inputs["input_ids"].shape[1] - min_query) if answer_only_logits else 0
    )
    out = model(
        **model_inputs,
        use_cache=False,
        logits_to_keep=logits_to_keep,
        output_hidden_states=aff_routing_weight > 0,
    )
    logits_start = int(model_inputs["input_ids"].shape[1] - out.logits.shape[1])
    fg_logits = query_logits_to_fg(
        out.logits,
        query_positions,
        zero_token_id=zero_token_id,
        one_token_id=one_token_id,
        logits_start=logits_start,
    )
    loss, components = patchquery_multiloss(
        fg_logits,
        targets,
        contact_token_weight=contact_token_weight,
        background_token_weight=background_token_weight,
        bce_weight=bce_weight,
        dice_weight=dice_weight,
        focal_weight=focal_weight,
        spatial_weight=spatial_weight,
        focal_alpha=focal_alpha,
        focal_gamma=focal_gamma,
        sample_weights=sample_weights,
    )
    if aff_routing_weight > 0:
        hidden = out.hidden_states[-1] if out.hidden_states is not None else None
        route_loss, route_components = aff_routing_loss(
            hidden,
            query_positions,
            aff_positions
            if aff_positions is not None
            else query_positions.new_full((query_positions.shape[0],), -1),
            targets,
            temperature=aff_routing_temperature,
            contact_token_weight=contact_token_weight,
            background_token_weight=background_token_weight,
            sample_weights=sample_weights,
        )
        loss = loss + float(aff_routing_weight) * route_loss
        components["loss_aff_routing"] = route_loss.detach()
        components.update(route_components)
    with torch.no_grad():
        probs = torch.sigmoid(fg_logits.float())
        pred = probs >= 0.5
        gt = targets > 0.5
        tp = (pred & gt).sum().float()
        fp = (pred & ~gt).sum().float()
        fn = (~pred & gt).sum().float()
        components["precision"] = (tp / (tp + fp).clamp_min(1.0)).detach()
        components["recall"] = (tp / (tp + fn).clamp_min(1.0)).detach()
        components["patch_iou"] = (tp / (tp + fp + fn).clamp_min(1.0)).detach()
    return loss, components


@torch.no_grad()
def evaluate(
    model,
    loader: DataLoader,
    device: torch.device,
    dtype,
    args: argparse.Namespace,
    zero_id: int,
    one_id: int,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    batches = 0
    for batch in loader:
        batch = move_batch(batch, device)
        metadata = {"sample_uid", "grid_sizes"}
        model_inputs = {
            key: value for key, value in batch.items() if key not in metadata
        }
        with torch.autocast(
            "cuda", dtype=dtype, enabled=device.type == "cuda" and dtype is not None
        ):
            loss, components = model_forward_loss(
                model,
                model_inputs,
                zero_token_id=zero_id,
                one_token_id=one_id,
                contact_token_weight=args.contact_token_weight,
                background_token_weight=args.background_token_weight,
                bce_weight=args.bce_weight,
                dice_weight=args.dice_weight,
                focal_weight=args.focal_weight,
                spatial_weight=args.spatial_weight,
                focal_alpha=args.focal_alpha,
                focal_gamma=args.focal_gamma,
                aff_routing_weight=args.aff_routing_weight,
                aff_routing_temperature=args.aff_routing_temperature,
                answer_only_logits=args.answer_only_logits,
            )
        totals["loss"] = totals.get("loss", 0.0) + float(loss.detach().cpu())
        for key, value in components.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach().float().cpu())
        batches += 1
    model.train()
    return {key: value / max(batches, 1) for key, value in totals.items()}


def save_adapter(
    output_dir: Path,
    name: str,
    model,
    processor,
    epoch: int,
    args: argparse.Namespace,
    metrics: dict[str, Any],
) -> None:
    raw = model.module if isinstance(model, DDP) else model
    adapter_dir = output_dir / name
    raw.save_pretrained(adapter_dir)
    visual_merger = get_visual_merger(raw)
    saved_visual_merger = visual_merger is not None and any(
        param.requires_grad for param in visual_merger.parameters()
    )
    if saved_visual_merger:
        torch.save(visual_merger.state_dict(), adapter_dir / "visual_merger.pt")
    processor.save_pretrained(output_dir / "processor")
    (adapter_dir / "training_state.json").write_text(
        json.dumps(
            {
                "epoch": epoch,
                "args": vars(args),
                "metrics": metrics,
                "saved_visual_merger": saved_visual_merger,
                "stage1_policy": "patchquery_logits_no_free_generation",
            },
            indent=2,
        )
    )


def reduce_float_dict(
    values: dict[str, float], device: torch.device
) -> dict[str, float]:
    if not (dist.is_available() and dist.is_initialized()):
        return values
    keys = sorted(values)
    tensor = torch.tensor(
        [values[key] for key in keys], dtype=torch.float32, device=device
    )
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= dist.get_world_size()
    return {key: float(tensor[idx].cpu()) for idx, key in enumerate(keys)}


def main() -> None:
    args = parse_args()
    rank, world_size, device = setup_distributed()
    seed_everything(args.seed, rank)
    output_dir = Path(args.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    processor = load_processor(args.qwen_model_path)
    zero_ids = processor.tokenizer.encode("0", add_special_tokens=False)
    one_ids = processor.tokenizer.encode("1", add_special_tokens=False)
    if len(zero_ids) != 1 or len(one_ids) != 1:
        raise RuntimeError(
            f"binary digits must be single tokens: zero={zero_ids}, one={one_ids}"
        )
    zero_id = int(zero_ids[0])
    one_id = int(one_ids[0])

    subset_root = Path(args.subset_root)
    dataset_kwargs = dict(
        image_size=args.image_size,
        patch_size=args.descriptor_patch_size,
        occupancy_threshold=args.patch_area_ratio_threshold,
    )
    train_dataset = PatchQueryDataset(
        subset_root / "splits" / "train_examples.json",
        **dataset_kwargs,
    )
    val_dataset = PatchQueryDataset(
        subset_root / "splits" / "val_examples.json",
        **dataset_kwargs,
    )
    train_sampler = (
        DistributedSampler(train_dataset, shuffle=True) if world_size > 1 else None
    )
    collator = PatchQueryCollator(
        processor,
        input_modality="image",
        append_aff_token=args.append_aff_token,
        aff_token=args.aff_token,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collator,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=collator,
        persistent_workers=args.num_workers > 0,
    )

    if not len(train_loader):
        raise ValueError("No full training batch; check the manifest and per-device batch size.")
    model = load_model(args, device)
    if rank == 0:
        trainable = sum(
            param.numel() for param in model.parameters() if param.requires_grad
        )
        total = sum(param.numel() for param in model.parameters())
        print(f"train_examples={len(train_dataset)} val_examples={len(val_dataset)}")
        print(f"trainable_params={trainable} total_params={total}")
    if world_size > 1:
        model = DDP(model, device_ids=[device.index], output_device=device.index)
    optimizer = torch.optim.AdamW(
        optimizer_groups(model.module if isinstance(model, DDP) else model, args),
        weight_decay=args.weight_decay,
    )
    dtype = amp_dtype(args.amp_dtype)

    best_val = float("inf")
    epoch_records: list[dict[str, Any]] = []
    try:
        for epoch in range(1, args.epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            start = time.time()
            model.train()
            totals: dict[str, float] = {}
            steps = 0
            for step, batch in enumerate(train_loader, start=1):
                batch = move_batch(batch, device)
                metadata = {"sample_uid", "grid_sizes"}
                model_inputs = {
                    key: value for key, value in batch.items() if key not in metadata
                }
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    "cuda",
                    dtype=dtype,
                    enabled=device.type == "cuda" and dtype is not None,
                ):
                    loss, components = model_forward_loss(
                        model,
                        model_inputs,
                        zero_token_id=zero_id,
                        one_token_id=one_id,
                        contact_token_weight=args.contact_token_weight,
                        background_token_weight=args.background_token_weight,
                        bce_weight=args.bce_weight,
                        dice_weight=args.dice_weight,
                        focal_weight=args.focal_weight,
                        spatial_weight=args.spatial_weight,
                        focal_alpha=args.focal_alpha,
                        focal_gamma=args.focal_gamma,
                        aff_routing_weight=args.aff_routing_weight,
                        aff_routing_temperature=args.aff_routing_temperature,
                        answer_only_logits=args.answer_only_logits,
                    )
                if not all_ranks_finite(loss):
                    raise RuntimeError(
                        f"non-finite distributed loss at epoch {epoch}, step {step}"
                    )
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                totals["loss"] = totals.get("loss", 0.0) + float(
                    loss.detach().float().cpu()
                )
                for key, value in components.items():
                    totals[key] = totals.get(key, 0.0) + float(
                        value.detach().float().cpu()
                    )
                steps += 1
                if rank == 0 and step % args.log_every == 0:
                    msg = " ".join(
                        f"{key}={totals[key] / max(steps, 1):.4f}"
                        for key in sorted(totals)
                        if key != "loss"
                    )
                    print(
                        f"epoch={epoch} step={step}/{len(train_loader)} loss={totals['loss'] / max(steps, 1):.4f} {msg}",
                        flush=True,
                    )
            train_metrics = {
                key: value / max(steps, 1) for key, value in totals.items()
            }
            train_metrics = reduce_float_dict(train_metrics, device)
            val_metrics = evaluate(
                model, val_loader, device, dtype, args, zero_id, one_id
            )
            val_metrics = reduce_float_dict(val_metrics, device)
            record = {
                "epoch": epoch,
                "seconds": time.time() - start,
                "train": train_metrics,
                "val": val_metrics,
            }
            if rank == 0:
                print(json.dumps(record, indent=2), flush=True)
                epoch_records.append(record)
                (output_dir / "training_metrics.json").write_text(
                    json.dumps(epoch_records, indent=2)
                )
                save_adapter(
                    output_dir,
                    f"adapter_epoch_{epoch:02d}",
                    model,
                    processor,
                    epoch,
                    args,
                    record,
                )
                save_adapter(
                    output_dir, "adapter_last", model, processor, epoch, args, record
                )
                if val_metrics["loss"] < best_val:
                    best_val = val_metrics["loss"]
                    save_adapter(
                        output_dir,
                        "adapter_best",
                        model,
                        processor,
                        epoch,
                        args,
                        record,
                    )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
