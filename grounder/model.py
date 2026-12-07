# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ContAff authors
"""Recursive contact grounding with three levels of patch queries."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def _token_ids(tokenizer, text: str) -> list[int]:
    return list(map(int, tokenizer.encode(text, add_special_tokens=False)))


def _single_token_id(tokenizer, text: str) -> int:
    ids = _token_ids(tokenizer, text)
    if len(ids) != 1:
        raise RuntimeError(f"{text!r} is not a single token: {ids}")
    return int(ids[0])


def _find_subsequence(sequence: torch.Tensor, pattern: list[int]) -> int:
    if not pattern:
        return -1
    seq = sequence.tolist()
    n = len(pattern)
    for start in range(0, len(seq) - n + 1):
        if seq[start : start + n] == pattern:
            return start
    return -1


def _resize_grid(score: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    x = score.float().view(1, 1, int(score.shape[-2]), int(score.shape[-1]))
    return F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)[0, 0]


def patchquery_prompt(
    *, object_name: str, active_hand: str, grid_h: int, grid_w: int
) -> str:
    object_name = str(object_name or "object").replace("_", " ")
    active_hand = str(active_hand or "unclear").replace("_", " ")
    return (
        f"Object: {object_name}. Active hand: {active_hand}. "
        "For every patch query, decide whether that image patch contains the "
        "target-object surface contacted by the active hand. "
        "Use 1 for object-side contact and 0 for non-contact. "
        f"The grid is {grid_h}x{grid_w}, row-major indexed from PATCH_00."
    )


def patchquery_block(
    grid_h: int,
    grid_w: int,
    *,
    append_aff_token: bool = False,
    aff_token: str = "<aff>",
) -> str:
    lines = ["<patch_queries>"]
    for idx in range(grid_h * grid_w):
        lines.append(f"PATCH_{idx:02d} <bin>")
    if append_aff_token:
        lines.append(f"AFF {aff_token}")
    lines.append("</patch_queries>")
    return "\n".join(lines)


def select_cells(
    scores: torch.Tensor,
    *,
    threshold: float,
    top_k: int,
    max_cells: int,
    min_cells: int = 1,
) -> list[int]:
    flat = scores.reshape(-1).float()
    selected = set(torch.where(flat >= float(threshold))[0].tolist())
    if top_k > 0:
        selected.update(
            torch.topk(flat, k=min(int(top_k), flat.numel())).indices.tolist()
        )
    if len(selected) < min_cells:
        selected.update(
            torch.topk(flat, k=min(int(min_cells), flat.numel())).indices.tolist()
        )
    ordered = sorted(selected, key=lambda idx: float(flat[int(idx)]), reverse=True)
    if max_cells > 0:
        ordered = ordered[: int(max_cells)]
    return [int(x) for x in ordered]


def crop_cell(
    image: Image.Image, *, grid: int, cell_idx: int, image_size: int
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    row = int(cell_idx) // grid
    col = int(cell_idx) % grid
    cell = image_size // grid
    box = (col * cell, row * cell, (col + 1) * cell, (row + 1) * cell)
    return image.crop(box).resize((image_size, image_size), Image.BILINEAR), box


@dataclass
class GrounderConfig:
    stage1_root: str = os.environ.get(
        "CONTAFF_STAGE1_CHECKPOINT_ROOT", "checkpoints/stage1_grounder"
    )
    qwen_model_path: str = os.environ.get("CONTAFF_QWEN_MODEL_PATH", "Qwen/Qwen3.5-2B")
    image_size: int = 512
    final_grid: int = 32
    l1_threshold: float = 0.45
    l1_top_k: int = 3
    l1_max_cells: int = 5
    l2_threshold: float = 0.50
    l2_top_k: int = 2
    l2_max_cells: int = 3
    dtype: str = "bf16"


class RecursiveContactGrounder(nn.Module):
    """Infer contact evidence for one RGB interaction using a Qwen patch-query cascade."""

    def __init__(
        self,
        cfg: GrounderConfig | None = None,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.cfg = cfg or GrounderConfig()
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.processor = None
        self.models: dict[str, Any] = {}
        self.model = None
        self._active_adapter: str | None = None
        self._visual_merger_states: dict[str, dict[str, torch.Tensor]] = {}
        self._loaded = False
        self._query_patterns: dict[int, list[int]] = {}
        self._aff_pattern: list[int] = []

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.cfg.dtype == "bf16" else torch.float16

    def load(self) -> None:
        if self._loaded:
            return
        root = Path(self.cfg.stage1_root)
        adapters = {
            "l1": root / "layer1_4x4_adapter_best",
            "l2": root / "layer2_local2x2_adapter_best",
            "l3": root / "layer3_local4x4_adapter_best",
        }
        first_name = "l1"
        first_adapter = adapters[first_name]
        for directory in adapters.values():
            if not directory.is_dir():
                raise FileNotFoundError(f"Grounder adapter directory: {directory}")
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.cfg.qwen_model_path)
        if hasattr(self.processor, "video_processor"):
            self.processor.video_processor.do_sample_frames = False
        base_model = AutoModelForImageTextToText.from_pretrained(
            self.cfg.qwen_model_path,
            torch_dtype=self.dtype,
        )
        model = PeftModel.from_pretrained(
            base_model, first_adapter, adapter_name=first_name, is_trainable=False
        )

        for name, adapter_dir in adapters.items():
            if name != first_name:
                model.load_adapter(adapter_dir, adapter_name=name, is_trainable=False)
            visual_merger_path = adapter_dir / "visual_merger.pt"
            if visual_merger_path.exists():
                self._visual_merger_states[name] = torch.load(
                    visual_merger_path, map_location="cpu", weights_only=True
                )
            self.models[name] = name
        model.to(self.device)
        model.eval()
        self.model = model
        self.model.set_adapter(first_name)
        if first_name in self._visual_merger_states:
            base = (
                self.model.get_base_model()
                if hasattr(self.model, "get_base_model")
                else self.model
            )
            visual = getattr(getattr(base, "model", None), "visual", None)
            if visual is None or not hasattr(visual, "merger"):
                raise RuntimeError(
                    f"adapter {first_name} has visual_merger state, but model has no visual.merger"
                )
            visual.merger.load_state_dict(
                self._visual_merger_states[first_name], strict=True
            )
        self._active_adapter = first_name
        self._aff_pattern = _token_ids(self.processor.tokenizer, "AFF <aff>")
        self.model.requires_grad_(False)
        self._loaded = True

    def _set_adapter(self, name: str):
        if not self._loaded:
            self.load()
        if self.model is None:
            raise RuntimeError("Stage1 patch-query model is not loaded")
        if self._active_adapter == name:
            return self.model
        self.model.set_adapter(name)
        if name in self._visual_merger_states:
            base = (
                self.model.get_base_model()
                if hasattr(self.model, "get_base_model")
                else self.model
            )
            visual = getattr(getattr(base, "model", None), "visual", None)
            if visual is None or not hasattr(visual, "merger"):
                raise RuntimeError(
                    f"adapter {name} has visual_merger state, but model has no visual.merger"
                )
            visual.merger.load_state_dict(self._visual_merger_states[name], strict=True)
        self.model.requires_grad_(False)
        self._active_adapter = name
        return self.model

    def _pattern(self, idx: int) -> list[int]:
        if idx not in self._query_patterns:
            assert self.processor is not None
            self._query_patterns[idx] = _token_ids(
                self.processor.tokenizer, f"PATCH_{idx:02d} <bin>"
            )
        return self._query_patterns[idx]

    def _make_inputs(
        self, images: list[Image.Image], prompts: list[str], blocks: list[str]
    ) -> dict[str, Any]:
        assert self.processor is not None
        messages = []
        for image, prompt, block in zip(images, prompts, blocks):
            messages.append(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": prompt},
                        ],
                    },
                    {"role": "assistant", "content": block},
                ]
            )
        texts = [
            self.processor.apply_chat_template(
                message, tokenize=False, add_generation_prompt=False
            )
            for message in messages
        ]
        inputs = self.processor(
            text=texts, images=images, return_tensors="pt", padding=True
        )
        return {
            key: value.to(self.device) if torch.is_tensor(value) else value
            for key, value in inputs.items()
        }

    def _query_positions(
        self, input_ids: torch.Tensor, num_queries: int
    ) -> torch.Tensor:
        out = torch.full(
            (input_ids.shape[0], num_queries),
            -1,
            dtype=torch.long,
            device=input_ids.device,
        )
        for row in range(input_ids.shape[0]):
            for qidx in range(num_queries):
                pattern = self._pattern(qidx)
                start = _find_subsequence(input_ids[row], pattern)
                if start < 0:
                    raise RuntimeError(
                        f"failed to locate PATCH_{qidx:02d} in patch-query prompt"
                    )
                out[row, qidx] = start + len(pattern) - 1
        return out

    def _aff_positions(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = torch.full(
            (input_ids.shape[0],), -1, dtype=torch.long, device=input_ids.device
        )
        for row in range(input_ids.shape[0]):
            start = _find_subsequence(input_ids[row], self._aff_pattern)
            if start >= 0:
                out[row] = start + len(self._aff_pattern) - 1
        return out

    @torch.no_grad()
    def patch_scores_batch(
        self,
        *,
        model,
        images: list[Image.Image],
        object_name: str,
        active_hand: str,
        grid_h: int,
        grid_w: int,
        return_hidden: bool = False,
        append_aff_token: bool = False,
    ) -> dict[str, torch.Tensor]:
        self.load()
        cfg = self.cfg
        images = [
            image.convert("RGB").resize(
                (cfg.image_size, cfg.image_size), Image.BILINEAR
            )
            for image in images
        ]
        prompts = [
            patchquery_prompt(
                object_name=object_name,
                active_hand=active_hand,
                grid_h=grid_h,
                grid_w=grid_w,
            )
            for _ in images
        ]
        blocks = [
            patchquery_block(grid_h, grid_w, append_aff_token=append_aff_token)
            for _ in images
        ]
        inputs = self._make_inputs(images, prompts, blocks)
        query_pos = self._query_positions(inputs["input_ids"], grid_h * grid_w)
        if isinstance(model, str):
            model = self._set_adapter(model)
        out = model(**inputs, use_cache=False, output_hidden_states=return_hidden)
        zero_id = _single_token_id(self.processor.tokenizer, "0")
        one_id = _single_token_id(self.processor.tokenizer, "1")
        pair_ids = torch.tensor([zero_id, one_id], device=self.device)
        rows = (
            torch.arange(out.logits.shape[0], device=self.device)
            .unsqueeze(1)
            .expand_as(query_pos)
        )
        pair_logits = out.logits[rows, query_pos][:, :, pair_ids].float()
        scores = torch.softmax(pair_logits, dim=-1)[:, :, 1].view(
            len(images), grid_h, grid_w
        )
        result = {"scores": scores.detach()}
        if return_hidden:
            result["hidden"] = out.hidden_states[-1].detach()
            result["input_ids"] = inputs["input_ids"].detach()
            if "image_grid_thw" in inputs and torch.is_tensor(inputs["image_grid_thw"]):
                result["image_grid_thw"] = inputs["image_grid_thw"].detach()
        return result

    @torch.no_grad()
    def cascade_scores(
        self, image: Image.Image, *, object_name: str, active_hand: str
    ) -> torch.Tensor:
        self.load()
        cfg = self.cfg
        image = image.convert("RGB").resize(
            (cfg.image_size, cfg.image_size), Image.BILINEAR
        )
        final_score = torch.zeros(
            (cfg.final_grid, cfg.final_grid), dtype=torch.float32, device=self.device
        )
        l1 = self.patch_scores_batch(
            model=self.models["l1"],
            images=[image],
            object_name=object_name,
            active_hand=active_hand,
            grid_h=4,
            grid_w=4,
        )["scores"][0]
        l1_cells = select_cells(
            l1,
            threshold=cfg.l1_threshold,
            top_k=cfg.l1_top_k,
            max_cells=cfg.l1_max_cells,
            min_cells=1,
        )

        l2_images: list[Image.Image] = []
        l2_meta: list[tuple[int, int, int, int]] = []
        for l1_idx in l1_cells:
            l1_crop, _ = crop_cell(
                image, grid=4, cell_idx=l1_idx, image_size=cfg.image_size
            )
            l1_row, l1_col = l1_idx // 4, l1_idx % 4
            l2_images.append(l1_crop)
            l2_meta.append((l1_idx, l1_row, l1_col, cfg.image_size // 4))
        if not l2_images:
            return final_score
        l2_batch = self.patch_scores_batch(
            model=self.models["l2"],
            images=l2_images,
            object_name=object_name,
            active_hand=active_hand,
            grid_h=2,
            grid_w=2,
        )["scores"]

        l3_images: list[Image.Image] = []
        l3_meta: list[tuple[int, int, int]] = []
        for item_idx, l2_scores in enumerate(l2_batch):
            _, l1_row, l1_col, l1_patch = l2_meta[item_idx]
            l2_cells = select_cells(
                l2_scores,
                threshold=cfg.l2_threshold,
                top_k=cfg.l2_top_k,
                max_cells=cfg.l2_max_cells,
                min_cells=1,
            )
            for l2_idx in l2_cells:
                l2_row, l2_col = l2_idx // 2, l2_idx % 2
                l2_size = l1_patch // 2
                x0 = l1_col * l1_patch + l2_col * l2_size
                y0 = l1_row * l1_patch + l2_row * l2_size
                crop = image.crop((x0, y0, x0 + l2_size, y0 + l2_size)).resize(
                    (cfg.image_size, cfg.image_size),
                    Image.BILINEAR,
                )
                l3_images.append(crop)
                l3_meta.append((x0, y0, l2_size))
        if not l3_images:
            return final_score
        l3_batch = self.patch_scores_batch(
            model=self.models["l3"],
            images=l3_images,
            object_name=object_name,
            active_hand=active_hand,
            grid_h=4,
            grid_w=4,
        )["scores"]
        for meta, l3_scores in zip(l3_meta, l3_batch):
            x0, y0, l2_size = meta
            for yy in range(4):
                for xx in range(4):
                    full_y = y0 + yy * (l2_size // 4)
                    full_x = x0 + xx * (l2_size // 4)
                    gy = full_y // (cfg.image_size // cfg.final_grid)
                    gx = full_x // (cfg.image_size // cfg.final_grid)
                    value = float(l3_scores[yy, xx])
                    final_score[gy, gx] = max(float(final_score[gy, gx]), value)
        return final_score

    def _image_token_id(self) -> int | None:
        assert self.processor is not None
        tokenizer = self.processor.tokenizer
        for token in (
            "<|image_pad|>",
            getattr(self.processor, "image_token", None),
            "<image>",
        ):
            if not token:
                continue
            tid = tokenizer.convert_tokens_to_ids(token)
            if tid is not None and tid != tokenizer.unk_token_id:
                return int(tid)
        return None

    @torch.no_grad()
    def qwen_patch_field(
        self,
        image: Image.Image,
        *,
        object_name: str,
        active_hand: str,
        score_grid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        self.load()
        image = image.convert("RGB").resize(
            (self.cfg.image_size, self.cfg.image_size), Image.BILINEAR
        )
        result = self.patch_scores_batch(
            model=self.models["l1"],
            images=[image],
            object_name=object_name,
            active_hand=active_hand,
            grid_h=4,
            grid_w=4,
            return_hidden=True,
            append_aff_token=True,
        )
        hidden = result["hidden"][0].float()
        input_ids = result["input_ids"][0]
        image_token_id = self._image_token_id()
        if image_token_id is None:
            raise RuntimeError("Could not identify Qwen image token id")
        image_pos = torch.where(input_ids == image_token_id)[0]
        if int(image_pos.numel()) == 0:
            raise RuntimeError("No image token positions found in Qwen input")
        image_tokens = hidden[image_pos]
        image_grid_thw = result.get("image_grid_thw")
        merge_size = int(getattr(self.processor.image_processor, "merge_size", 2))
        if image_grid_thw is not None:
            thw = image_grid_thw[0].detach().cpu().tolist()
            grid_h = max(1, int(thw[1]) // merge_size)
            grid_w = max(1, int(thw[2]) // merge_size)
        else:
            side = int(round(float(image_tokens.shape[0]) ** 0.5))
            grid_h = grid_w = max(1, side)
        if grid_h * grid_w != int(image_tokens.shape[0]):
            grid_h, grid_w = 1, int(image_tokens.shape[0])
        token_score = _resize_grid(
            score_grid.to(image_tokens.device), (grid_h, grid_w)
        ).reshape(-1)
        token_score = token_score[: image_tokens.shape[0]]
        weights = torch.softmax(token_score, dim=0)
        pooled = torch.sum(image_tokens * weights.unsqueeze(-1), dim=0, keepdim=True)
        aff_pos = self._aff_positions(result["input_ids"])[0]
        aff = (
            hidden[int(aff_pos.item()) : int(aff_pos.item()) + 1]
            if int(aff_pos.item()) >= 0
            else pooled.clone()
        )
        return {
            "aff_token": aff.unsqueeze(0),
            "image_patch_scores": token_score.reshape(1, -1),
            "image_patch_grid_hw": torch.tensor(
                [[grid_h, grid_w]], dtype=torch.long, device=image_tokens.device
            ),
        }

    @torch.no_grad()
    def forward(
        self, image: Image.Image, *, object_name: str, active_hand: str
    ) -> dict[str, torch.Tensor]:
        """Extract the full-image Aff token and recursively refined contact field."""
        self.load()
        self.model.eval()
        score_grid = self.cascade_scores(
            image, object_name=object_name, active_hand=active_hand
        )
        field = self.qwen_patch_field(
            image,
            object_name=object_name,
            active_hand=active_hand,
            score_grid=score_grid,
        )
        return {**field, "stage1_score_grid": score_grid.unsqueeze(0)}
