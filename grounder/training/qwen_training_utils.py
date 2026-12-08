# SPDX-License-Identifier: MIT
"""Minimal Qwen/LoRA utilities used by the patch-query Grounder trainer."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def is_distributed() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def setup_distributed() -> tuple[int, int, torch.device]:
    if is_distributed():
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return rank, dist.get_world_size(), torch.device("cuda", local_rank)
    return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed: int, rank: int) -> None:
    value = int(seed) + int(rank)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def amp_dtype(name: str):
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return None


def load_processor(model_path: str):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "video_processor"):
        processor.video_processor.do_sample_frames = False
    return processor


def get_visual_merger(model):
    raw = model.module if isinstance(model, DDP) else model
    base = raw.get_base_model() if hasattr(raw, "get_base_model") else raw
    visual = getattr(getattr(base, "model", None), "visual", None)
    if visual is None or not hasattr(visual, "merger"):
        return None
    return visual.merger


def load_model(args: argparse.Namespace, device: torch.device):
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForImageTextToText

    dtype = amp_dtype(args.amp_dtype) or torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        args.qwen_model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    if hasattr(model, "config"):
        model.config.use_cache = False
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    if args.resume_adapter:
        model = PeftModel.from_pretrained(
            model,
            args.resume_adapter,
            is_trainable=True,
        )
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.qwen_lora_r,
                lora_alpha=args.qwen_lora_alpha,
                lora_dropout=args.qwen_lora_dropout,
                bias="none",
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "in_proj_qkv",
                    "in_proj_z",
                    "out_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                task_type=TaskType.CAUSAL_LM,
            ),
        )

    merger_checkpoint = (
        Path(args.resume_adapter) / "visual_merger.pt" if args.resume_adapter else None
    )
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    visual = getattr(getattr(base, "model", None), "visual", None)
    if args.train_qwen_vision_projector and (visual is None or not hasattr(visual, "merger")):
        raise RuntimeError("The configured Qwen backbone has no visual merger.")
    if args.train_qwen_vision_projector and merger_checkpoint is not None and not merger_checkpoint.is_file():
        raise FileNotFoundError(merger_checkpoint)
    if visual is not None:
        for parameter in visual.parameters():
            parameter.requires_grad_(False)
        if (
            merger_checkpoint is not None
            and merger_checkpoint.exists()
            and hasattr(visual, "merger")
        ):
            state = torch.load(merger_checkpoint, map_location="cpu", weights_only=True)
            visual.merger.load_state_dict(state, strict=True)
        if args.train_qwen_vision_projector and hasattr(visual, "merger"):
            visual.merger.float()
            for parameter in visual.merger.parameters():
                parameter.requires_grad_(True)
    return model.to(device)


def optimizer_groups(model, args: argparse.Namespace):
    groups_by_name: dict[str, list[torch.nn.Parameter]] = {
        "other": [],
        "lora": [],
        "vision_projector": [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "visual.merger" in name:
            groups_by_name["vision_projector"].append(parameter)
        elif "lora_" in name:
            groups_by_name["lora"].append(parameter)
        else:
            groups_by_name["other"].append(parameter)
    groups = []
    if groups_by_name["other"]:
        groups.append({"params": groups_by_name["other"], "lr": args.lr})
    if groups_by_name["lora"]:
        groups.append({"params": groups_by_name["lora"], "lr": args.qwen_lora_lr})
    if groups_by_name["vision_projector"]:
        groups.append(
            {
                "params": groups_by_name["vision_projector"],
                "lr": args.qwen_vision_projector_lr,
            }
        )
    if not groups:
        raise RuntimeError("Grounder has no trainable parameters")
    return groups
