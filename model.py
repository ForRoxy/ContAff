# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ContAff authors
#
# Portions of the PointNet++ geometry utilities (including multi-scale set
# abstraction and feature propagation) are adapted from:
# https://github.com/yanx27/Pointnet_Pointnet2_pytorch
# models/pointnet2_utils.py at eb64fe0b4c24055559cea26299cb485dcb43d8dd.
# These portions retain the upstream copyright below. The MIT terms apply
# to both the ContAff-authored code and the third-party portions in this file.
# MIT License
#
# Copyright (c) 2019 benny
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""ContAff-Bind: single-interaction 3D grounding from frozen visual evidence.

Instantiate ContAffBind(). For one batch, pass xyz [B,N,3], aff_token [B,2048],
image_patch_tokens [B,M,1024] (DINOv2), image_patch_scores [B,M] (Grounder),
image_patch_xy [B,M,2] and image_patch_valid_mask [B,M]. The paper uses
N=2048 and M=256. The per-point heatmap is output["scores"].

SharedResponseAdapter is a separate Setting-2 probe; it takes both frozen
heatmaps, their pre-head features already mapped to 512 dimensions, and XYZ.
See grounder.RecursiveContactGrounder for the upstream RGB contact evidence
and grounder.binding_inputs for alignment to the DINOv2 patch lattice.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ContAffBind", "SharedResponseAdapter"]


def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.

    src^T * dst = xn * xm + yn * ym + zn * zm
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst

    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src**2, -1).view(B, N, 1)
    dist += torch.sum(dst**2, -1).view(B, 1, M)
    return dist


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather with index clamping for sparse edge cases."""
    if points.shape[1] <= 0:
        raise ValueError("cannot index an empty point set")
    idx = idx.long().clamp(0, points.shape[1] - 1)
    device = points.device
    batch = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = (
        torch.arange(batch, dtype=torch.long, device=device)
        .view(view_shape)
        .repeat(repeat_shape)
    )
    return points[batch_indices, idx, :]


def query_ball_point(
    radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor
) -> torch.Tensor:
    """Return exactly nsample legal neighbor indices for every query anchor."""
    device = xyz.device
    batch, num_points, _ = xyz.shape
    _, num_query, _ = new_xyz.shape
    if num_points <= 0:
        raise ValueError("cannot group an empty point set")

    all_idx = (
        torch.arange(num_points, dtype=torch.long, device=device)
        .view(1, 1, num_points)
        .repeat(batch, num_query, 1)
    )
    sqrdists = torch.nan_to_num(
        square_distance(new_xyz, xyz),
        nan=float("inf"),
        posinf=float("inf"),
        neginf=0.0,
    )
    group_idx = all_idx.masked_fill(sqrdists > float(radius) ** 2, num_points)
    group_idx = group_idx.sort(dim=-1)[0]
    if group_idx.shape[-1] >= int(nsample):
        group_idx = group_idx[:, :, : int(nsample)]
    else:
        pad = group_idx[:, :, :1].expand(-1, -1, int(nsample) - group_idx.shape[-1])
        group_idx = torch.cat([group_idx, pad], dim=-1)

    nearest = sqrdists.argmin(dim=-1).clamp(0, num_points - 1)
    fallback = nearest.view(batch, num_query, 1).expand(-1, -1, int(nsample))
    group_idx = torch.where(group_idx >= num_points, fallback, group_idx)
    return group_idx.long().clamp(0, num_points - 1)


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Farthest-point sampling with finite distances and valid indices."""
    device = xyz.device
    batch, num_points, _ = xyz.shape
    if num_points <= 0:
        raise ValueError("cannot sample an empty point set")
    npoint = int(npoint)
    centroids = torch.zeros(batch, npoint, dtype=torch.long, device=device)
    distance = torch.full((batch, num_points), 1e10, device=device)
    batch_indices = torch.arange(batch, dtype=torch.long, device=device)
    xyz = torch.nan_to_num(xyz, nan=0.0, posinf=0.0, neginf=0.0)
    if os.environ.get("CONTAFF_DETERMINISTIC_FPS", "0") == "1":
        centered = xyz - xyz.mean(dim=1, keepdim=True)
        farthest = centered.square().sum(dim=-1).argmax(dim=-1)
    else:
        farthest = torch.randint(
            0, num_points, (batch,), dtype=torch.long, device=device
        )
    for idx in range(npoint):
        centroids[:, idx] = farthest
        centroid = xyz[batch_indices, farthest, :].view(batch, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        dist = torch.nan_to_num(dist, nan=1e10, posinf=1e10, neginf=0.0)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=-1)[1]
    return centroids


class PointNetSetAbstractionMsg(nn.Module):
    def __init__(self, npoint, radius_list, nsample_list, in_channel, mlp_list):
        super(PointNetSetAbstractionMsg, self).__init__()
        self.npoint = npoint
        self.radius_list = radius_list
        self.nsample_list = nsample_list
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()
        for i in range(len(mlp_list)):
            convs = nn.ModuleList()
            bns = nn.ModuleList()
            last_channel = in_channel + 3
            for out_channel in mlp_list[i]:
                convs.append(nn.Conv2d(last_channel, out_channel, 1))
                bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
            self.conv_blocks.append(convs)
            self.bn_blocks.append(bns)

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        B, N, C = xyz.shape
        S = self.npoint
        new_xyz = index_points(xyz, farthest_point_sample(xyz, S))
        new_points_list = []
        for i, radius in enumerate(self.radius_list):
            K = self.nsample_list[i]
            group_idx = query_ball_point(radius, K, xyz, new_xyz)
            grouped_xyz = index_points(xyz, group_idx)
            grouped_xyz -= new_xyz.view(B, S, 1, C)
            if points is not None:
                grouped_points = index_points(points, group_idx)
                grouped_points = torch.cat([grouped_points, grouped_xyz], dim=-1)
            else:
                grouped_points = grouped_xyz

            grouped_points = grouped_points.permute(0, 3, 2, 1)  # [B, D, K, S]
            for j in range(len(self.conv_blocks[i])):
                conv = self.conv_blocks[i][j]
                bn = self.bn_blocks[i][j]
                grouped_points = F.relu(bn(conv(grouped_points)))
            new_points = torch.max(grouped_points, 2)[0]  # [B, D', S]
            new_points_list.append(new_points)

        new_xyz = new_xyz.permute(0, 2, 1)
        new_points_concat = torch.cat(new_points_list, dim=1)
        return new_xyz, new_points_concat


class PointNetFeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super(PointNetFeaturePropagation, self).__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        """
        Input:
            xyz1: input points position data, [B, C, N]
            xyz2: sampled input points position data, [B, C, S]
            points1: input points data, [B, D, N]
            points2: input points data, [B, D, S]
        Return:
            new_points: upsampled points data, [B, D', N]
        """
        xyz1 = xyz1.permute(0, 2, 1)
        xyz2 = xyz2.permute(0, 2, 1)

        points2 = points2.permute(0, 2, 1)
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]  # [B, N, 3]

            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm
            interpolated_points = torch.sum(
                index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2
            )

        if points1 is not None:
            points1 = points1.permute(0, 2, 1)
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points

        new_points = new_points.permute(0, 2, 1)
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))
        return new_points


class ContactSurfaceBinding(nn.Module):
    """Bind the complete routed image field to 3D surface anchors."""

    def __init__(
        self,
        surface_dim: int,
        condition_dim: int,
        binding_dim: int | None = None,
        dropout: float = 0.0,
        temperature: float = 0.07,
        token_weight_power: float = 1.2,
        surface_score_power: float = 1.0,
    ) -> None:
        super().__init__()
        binding_dim = int(binding_dim or surface_dim)
        self.temperature = float(temperature)
        self.token_weight_power = float(token_weight_power)
        self.surface_score_power = float(surface_score_power)
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.token_weight_power <= 0:
            raise ValueError("token_weight_power must be positive")
        if self.surface_score_power <= 0:
            raise ValueError("surface_score_power must be positive")

        self.contact_proj = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, binding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(binding_dim, binding_dim),
        )
        self.surface_proj = nn.Sequential(
            nn.LayerNorm(surface_dim),
            nn.Linear(surface_dim, binding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(binding_dim, binding_dim),
        )
        self.contact_value = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, surface_dim),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(surface_dim * 2 + 1),
            nn.Linear(surface_dim * 2 + 1, surface_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(surface_dim, surface_dim),
        )
        self.score_head = nn.Linear(surface_dim, 1)

    def forward(
        self,
        surface_feat: torch.Tensor,
        condition_tokens: torch.Tensor,
        condition_valid_mask: torch.Tensor | None = None,
        condition_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if surface_feat.ndim != 3 or condition_tokens.ndim != 3:
            raise ValueError("surface and condition features must have shape [B,N,C]")
        if surface_feat.shape[0] != condition_tokens.shape[0]:
            raise ValueError("surface and condition batch sizes differ")

        condition_tokens = torch.nan_to_num(
            condition_tokens,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        surface_feat = torch.nan_to_num(
            surface_feat,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        contact = F.normalize(
            torch.nan_to_num(
                self.contact_proj(condition_tokens),
                nan=0.0,
                posinf=20.0,
                neginf=-20.0,
            ),
            dim=-1,
            eps=1e-4,
        )
        surface = F.normalize(
            torch.nan_to_num(
                self.surface_proj(surface_feat),
                nan=0.0,
                posinf=20.0,
                neginf=-20.0,
            ),
            dim=-1,
            eps=1e-4,
        )
        affinity = (
            torch.einsum(
                "bkd,bmd->bkm",
                contact,
                surface,
            )
            / self.temperature
        )

        valid = None
        if condition_valid_mask is not None:
            valid = condition_valid_mask.bool()
            if valid.shape != condition_tokens.shape[:2]:
                raise ValueError("condition_valid_mask must have shape [B,M]")
            empty = ~valid.any(dim=1)
            if empty.any():
                valid = valid.clone()
                valid[empty, 0] = True
            affinity = affinity.masked_fill(
                ~valid.unsqueeze(-1),
                -1e4,
            )
        affinity = torch.nan_to_num(
            affinity,
            nan=0.0,
            neginf=-1e4,
            posinf=1e4,
        ).clamp(-1e4, 1e4)

        # Each image token deposits support over surface anchors.
        contact_to_surface = torch.nan_to_num(
            torch.softmax(affinity, dim=-1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if condition_weights is None:
            token_weights = condition_tokens.new_ones(condition_tokens.shape[:2])
        else:
            if condition_weights.shape != condition_tokens.shape[:2]:
                raise ValueError("condition_weights must have shape [B,M]")
            token_weights = torch.nan_to_num(
                condition_weights.to(
                    device=condition_tokens.device,
                    dtype=condition_tokens.dtype,
                ),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
        if valid is not None:
            token_weights = token_weights.masked_fill(~valid, 0.0)
        token_weights = token_weights.pow(self.token_weight_power).detach()

        weighted_support = contact_to_surface * token_weights.unsqueeze(-1)
        binding_score = weighted_support.max(dim=1).values
        binding_score = binding_score / binding_score.amax(
            dim=1,
            keepdim=True,
        ).clamp_min(1e-6)
        binding_score = binding_score.clamp(0.0, 1.0).pow(self.surface_score_power)

        # Every surface anchor retrieves a visual value using the
        # complementary normalization over condition tokens.
        surface_to_contact_logits = affinity.transpose(1, 2)
        surface_to_contact_logits = surface_to_contact_logits + token_weights.clamp_min(
            1e-3
        ).log().unsqueeze(1)
        if valid is not None:
            surface_to_contact_logits = surface_to_contact_logits.masked_fill(
                ~valid.unsqueeze(1),
                -1e4,
            )
        surface_to_contact = torch.nan_to_num(
            torch.softmax(surface_to_contact_logits, dim=-1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        contact_values = torch.nan_to_num(
            self.contact_value(condition_tokens),
            nan=0.0,
            posinf=20.0,
            neginf=-20.0,
        )
        bound_contact = torch.nan_to_num(
            torch.einsum(
                "bmk,bkd->bmd",
                surface_to_contact,
                contact_values,
            ),
            nan=0.0,
            posinf=20.0,
            neginf=-20.0,
        )

        gate_input = torch.cat(
            [
                surface_feat,
                bound_contact,
                binding_score.unsqueeze(-1),
            ],
            dim=-1,
        )
        residual = torch.nan_to_num(
            self.gate(gate_input),
            nan=0.0,
            posinf=8.0,
            neginf=-8.0,
        ).clamp(-8.0, 8.0)
        fused = surface_feat + (1.0 + binding_score.unsqueeze(-1)) * residual
        fused = torch.nan_to_num(
            fused,
            nan=0.0,
            posinf=20.0,
            neginf=-20.0,
        )
        return {
            "feat": fused,
            "binding_score": binding_score,
            "contact_to_surface": contact_to_surface,
            "surface_to_contact": surface_to_contact,
            "surface_logits": self.score_head(fused).squeeze(-1),
            "condition_token_weights": token_weights,
        }


class SurfaceAnchorDecoderBlock(nn.Module):
    """Decode point features from P2 anchors and routed image tokens."""

    def __init__(
        self,
        point_dim: int,
        anchor_dim: int,
        condition_dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.anchor_proj = nn.Sequential(
            nn.LayerNorm(anchor_dim + 3),
            nn.Linear(anchor_dim + 3, point_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(point_dim, point_dim),
        )
        self.condition_proj = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, point_dim),
        )
        self.point_norm = nn.LayerNorm(point_dim)
        self.token_norm = nn.LayerNorm(point_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=point_dim,
            num_heads=max(1, int(num_heads)),
            dropout=dropout,
            batch_first=True,
        )
        hidden_dim = int(point_dim * float(mlp_ratio))
        self.ffn = nn.Sequential(
            nn.LayerNorm(point_dim),
            nn.Linear(point_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, point_dim),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(point_dim * 2),
            nn.Linear(point_dim * 2, point_dim),
            nn.GELU(),
            nn.Linear(point_dim, point_dim),
            nn.Sigmoid(),
        )

    def forward(
        self,
        point_feat: torch.Tensor,
        anchor_xyz: torch.Tensor,
        anchor_feat: torch.Tensor,
        condition_tokens: torch.Tensor,
        condition_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        anchor_tokens = self.anchor_proj(torch.cat([anchor_feat, anchor_xyz], dim=-1))
        condition_tokens = self.condition_proj(condition_tokens)
        tokens = torch.cat(
            [anchor_tokens, condition_tokens],
            dim=1,
        )

        key_padding_mask = None
        if condition_valid_mask is not None:
            anchor_mask = torch.zeros(
                anchor_tokens.shape[:2],
                dtype=torch.bool,
                device=anchor_tokens.device,
            )
            key_padding_mask = torch.cat(
                [anchor_mask, ~condition_valid_mask.bool()],
                dim=1,
            )
        attended, _ = self.attn(
            self.point_norm(point_feat),
            self.token_norm(tokens),
            self.token_norm(tokens),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        gate = self.gate(torch.cat([point_feat, attended], dim=-1))
        point_feat = point_feat + gate * attended
        return point_feat + self.ffn(point_feat)


class SwapAxes(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2)


def _group_count(num_channels: int, max_groups: int = 32) -> int:
    groups = min(int(max_groups), int(num_channels))
    while groups > 1 and int(num_channels) % groups != 0:
        groups -= 1
    return max(1, groups)


def _replace_batchnorm_with_groupnorm(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d)):
            setattr(
                module,
                name,
                nn.GroupNorm(_group_count(child.num_features), child.num_features),
            )
        else:
            _replace_batchnorm_with_groupnorm(child)


class PointNet2MSGEncoder(nn.Module):
    """PointNet++ multi-scale grouping encoder."""

    def __init__(self, *, anchor_points: int = 64, additional_channel: int = 0):
        super().__init__()
        self.anchor_points = int(anchor_points)
        self.additional_channel = int(additional_channel)
        self.sa1 = PointNetSetAbstractionMsg(
            512,
            [0.1, 0.2, 0.4],
            [32, 64, 128],
            3 + self.additional_channel,
            [[32, 32, 64], [64, 64, 128], [64, 96, 128]],
        )
        self.sa2 = PointNetSetAbstractionMsg(
            128,
            [0.4, 0.8],
            [64, 128],
            128 + 128 + 64,
            [[128, 128, 256], [128, 196, 256]],
        )
        self.sa3 = PointNetSetAbstractionMsg(
            self.anchor_points,
            [0.2, 0.4],
            [16, 32],
            256 + 256,
            [[128, 128, 256], [128, 196, 256]],
        )

    def forward(self, xyz_bcn: torch.Tensor) -> list[list[torch.Tensor]]:
        xyz_bcn = torch.nan_to_num(xyz_bcn, nan=0.0, posinf=0.0, neginf=0.0)
        l0_points = xyz_bcn
        l0_xyz = xyz_bcn[:, :3, :]
        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        return [
            [l0_xyz, l0_points],
            [l1_xyz, l1_points],
            [l2_xyz, l2_points],
            [l3_xyz, l3_points],
        ]


class AffTokenPatchRouter(nn.Module):
    """Route a text-conditioned aff token into a dense contact-aware patch field.

    This module stays on the 2D/image side. It does not update 3D anchors
    directly; the returned dense patch field is consumed by CSB.
    """

    def __init__(
        self,
        *,
        condition_dim: int,
        patch_dim: int | None = None,
        point_dim: int,
        num_heads: int = 4,
        score_floor: float = 0.10,
        bias_scale: float = 2.0,
        anchor_gate_floor: float = 0.0,
        prior_power: float = 1.0,
        alpha_init: float = -4.0,
        aff_alpha_init: float | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        heads = max(1, int(num_heads))
        while int(point_dim) % heads != 0 and heads > 1:
            heads -= 1
        self.num_heads = heads
        self.head_dim = int(point_dim) // heads
        self.scale = self.head_dim**-0.5
        self.score_floor = float(score_floor)
        self.bias_scale = float(bias_scale)
        self.anchor_gate_floor = max(0.0, min(float(anchor_gate_floor), 0.95))
        self.prior_power = max(float(prior_power), 1e-6)
        patch_dim = int(patch_dim or condition_dim)

        self.aff_norm = nn.LayerNorm(condition_dim)
        self.patch_norm = nn.LayerNorm(patch_dim)
        self.aff_proj = nn.Linear(condition_dim, point_dim)
        self.patch_proj = nn.Linear(patch_dim, point_dim)
        self.pos_proj = nn.Sequential(
            nn.Linear(2, point_dim),
            nn.GELU(),
            nn.Linear(point_dim, point_dim),
        )

        self.aff_q_proj = nn.Linear(point_dim, point_dim)
        self.aff_k_proj = nn.Linear(point_dim, point_dim)
        self.aff_v_proj = nn.Linear(point_dim, point_dim)
        self.aff_out_proj = nn.Sequential(
            nn.Linear(point_dim, point_dim),
            nn.Dropout(dropout),
        )
        self.patch_gate = nn.Sequential(
            nn.LayerNorm(point_dim * 3),
            nn.Linear(point_dim * 3, point_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(point_dim, 1),
        )
        self.patch_delta = nn.Sequential(
            nn.LayerNorm(point_dim * 4),
            nn.Linear(point_dim * 4, point_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(point_dim, point_dim),
        )
        nn.init.zeros_(self.patch_delta[-1].weight)
        nn.init.zeros_(self.patch_delta[-1].bias)

        alpha_value = float(alpha_init if aff_alpha_init is None else aff_alpha_init)
        self.aff_alpha_logit = nn.Parameter(torch.tensor(alpha_value))

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = x.shape
        return x.view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def _prepare_patch_field(
        self,
        *,
        aff_token: torch.Tensor,
        image_patch_tokens: torch.Tensor,
        image_patch_scores: torch.Tensor | None,
        image_patch_xy: torch.Tensor | None,
        image_patch_valid_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if aff_token.dim() == 2:
            aff_token = aff_token.unsqueeze(1)
        if image_patch_tokens.dim() != 3:
            raise ValueError(
                f"image_patch_tokens must be [B, M, C], got {tuple(image_patch_tokens.shape)}"
            )
        batch, num_patches, _ = image_patch_tokens.shape
        if aff_token.shape[0] != batch:
            raise ValueError("aff_token and image_patch_tokens batch sizes differ")

        if image_patch_scores is None:
            score = torch.ones(
                batch,
                num_patches,
                device=image_patch_tokens.device,
                dtype=image_patch_tokens.dtype,
            )
        else:
            score = image_patch_scores
            if score.dim() > 2:
                score = score.flatten(1)
            score = score[:, :num_patches].to(
                device=image_patch_tokens.device, dtype=image_patch_tokens.dtype
            )
            if score.shape[1] < num_patches:
                pad = torch.zeros(
                    batch,
                    num_patches - score.shape[1],
                    device=score.device,
                    dtype=score.dtype,
                )
                score = torch.cat([score, pad], dim=1)
        score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

        if image_patch_xy is None:
            xy = torch.zeros(
                batch,
                num_patches,
                2,
                device=image_patch_tokens.device,
                dtype=image_patch_tokens.dtype,
            )
        else:
            xy = image_patch_xy[:, :num_patches].to(
                device=image_patch_tokens.device, dtype=image_patch_tokens.dtype
            )
            if xy.shape[1] < num_patches:
                pad = torch.zeros(
                    batch,
                    num_patches - xy.shape[1],
                    2,
                    device=xy.device,
                    dtype=xy.dtype,
                )
                xy = torch.cat([xy, pad], dim=1)
        xy = torch.nan_to_num(xy, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

        if image_patch_valid_mask is None:
            valid = torch.ones(
                batch, num_patches, device=image_patch_tokens.device, dtype=torch.bool
            )
        else:
            valid = (
                image_patch_valid_mask[:, :num_patches]
                .to(device=image_patch_tokens.device)
                .bool()
            )
            if valid.shape[1] < num_patches:
                pad = torch.zeros(
                    batch,
                    num_patches - valid.shape[1],
                    device=valid.device,
                    dtype=torch.bool,
                )
                valid = torch.cat([valid, pad], dim=1)
        empty = ~valid.any(dim=1)
        if empty.any():
            valid = valid.clone()
            valid[empty] = True

        aff = self.aff_proj(self.aff_norm(aff_token[:, :1]))
        patch = self.patch_proj(self.patch_norm(image_patch_tokens)) + self.pos_proj(xy)
        floor = max(0.0, min(float(self.score_floor), 0.95))
        prior = floor + (1.0 - floor) * score
        score_bias = float(self.bias_scale) * prior
        return aff, patch, score_bias, score, valid

    def _aff_conditioned_patches(
        self,
        aff: torch.Tensor,
        patch: torch.Tensor,
        score_bias: torch.Tensor,
        score_values: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        q = self._heads(self.aff_q_proj(aff))
        k = self._heads(self.aff_k_proj(patch))
        v = self._heads(self.aff_v_proj(patch))
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        logits = logits + score_bias[:, None, None, :]
        logits = logits.masked_fill(~valid_mask[:, None, None, :], -1e4)
        attn = torch.softmax(logits, dim=-1)
        context = (
            torch.matmul(attn, v)
            .transpose(1, 2)
            .contiguous()
            .view(aff.shape[0], 1, aff.shape[-1])
        )
        aff_alpha = torch.sigmoid(self.aff_alpha_logit)
        aff_context = aff + aff_alpha * self.aff_out_proj(context)
        aff_expand = aff_context.expand(-1, patch.shape[1], -1)
        aff_attn = attn.mean(dim=1).squeeze(1)
        attn_prior = aff_attn / aff_attn.amax(dim=1, keepdim=True).clamp_min(1e-6)
        score_prior = score_values / score_values.amax(dim=1, keepdim=True).clamp_min(
            1e-6
        )
        floor = max(0.0, min(float(self.score_floor), 0.95))
        contact_prior = floor + (1.0 - floor) * score_prior.clamp(0.0, 1.0)
        if self.prior_power != 1.0:
            contact_prior = floor + (1.0 - floor) * score_prior.clamp(0.0, 1.0).pow(
                self.prior_power
            )
        # Stage1 contact scores are the reliable foreground prior; aff attention
        # is used as a soft semantic boost instead of a hard top-k filter.
        attn_boost = floor + (1.0 - floor) * attn_prior.clamp(0.0, 1.0)
        patch_prior = (contact_prior * (0.5 + 0.5 * attn_boost)).clamp(floor, 1.0)
        patch_prior = patch_prior.masked_fill(~valid_mask, 0.0)
        raw_gate = torch.sigmoid(
            self.patch_gate(torch.cat([patch, aff_expand, patch * aff_expand], dim=-1))
        )
        if self.anchor_gate_floor > 0:
            prior_floor = float(self.anchor_gate_floor) * patch_prior.unsqueeze(-1)
            gate = torch.maximum(raw_gate, prior_floor)
        else:
            gate = raw_gate
        delta_input = torch.cat(
            [patch, aff_expand, patch * aff_expand, patch - aff_expand], dim=-1
        )
        patch_delta = self.patch_delta(delta_input)
        conditioned_patch = patch + aff_alpha * gate * patch_delta
        score_mass = torch.sum(aff_attn * score_values, dim=-1).mean()
        entropy = (
            -(attn.clamp_min(1e-8) * attn.clamp_min(1e-8).log()).sum(dim=-1).mean()
        )
        delta_norm = patch_delta.norm(dim=-1).mean()
        return (
            conditioned_patch,
            aff_context,
            {
                "aff_attention": aff_attn,
                "patch_gate": gate.squeeze(-1),
                "raw_patch_gate": raw_gate.squeeze(-1),
                "patch_prior": patch_prior,
                "contact_prior": contact_prior.masked_fill(~valid_mask, 0.0),
                "aff_attn_prior": attn_prior.masked_fill(~valid_mask, 0.0),
                "aff_patch_gate_mean": gate.mean(),
                "aff_score_mass": score_mass,
                "aff_attn_entropy": entropy,
                "aff_prior_mean": patch_prior.mean(),
                "aff_delta_norm": delta_norm,
            },
        )

    def forward(
        self,
        *,
        aff_token: torch.Tensor,
        image_patch_tokens: torch.Tensor,
        image_patch_scores: torch.Tensor | None = None,
        image_patch_xy: torch.Tensor | None = None,
        image_patch_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        aff, patch, score_bias, score_values, valid_mask = self._prepare_patch_field(
            aff_token=aff_token,
            image_patch_tokens=image_patch_tokens,
            image_patch_scores=image_patch_scores,
            image_patch_xy=image_patch_xy,
            image_patch_valid_mask=image_patch_valid_mask,
        )
        conditioned_patch, aff_context, aff_logs = self._aff_conditioned_patches(
            aff,
            patch,
            score_bias,
            score_values,
            valid_mask,
        )
        return {
            "routed_patch_tokens": conditioned_patch,
            "aff_base_token": aff,
            "aff_context_token": aff_context,
            "routed_patch_valid_mask": valid_mask,
            "patch_scores": score_values,
            "aff_alpha": torch.sigmoid(self.aff_alpha_logit),
            "aff_attention": aff_logs["aff_attention"],
            "patch_gate": aff_logs["patch_gate"],
            "raw_patch_gate": aff_logs["raw_patch_gate"],
            "patch_prior": aff_logs["patch_prior"],
            "contact_prior": aff_logs["contact_prior"],
            "aff_attn_prior": aff_logs["aff_attn_prior"],
            "aff_patch_gate_mean": aff_logs["aff_patch_gate_mean"],
            "aff_score_mass": aff_logs["aff_score_mass"],
            "aff_attn_entropy": aff_logs["aff_attn_entropy"],
            "aff_prior_mean": aff_logs["aff_prior_mean"],
            "aff_delta_norm": aff_logs["aff_delta_norm"],
        }


@dataclass(frozen=True)
class PointNet2ConditionFusionConfig:
    """Architecture parameters reported in Supplement Sec. E.2."""

    condition_dim: int = 2048
    emb_dim: int = 512
    anchor_points: int = 64
    dropout: float = 0.1
    head_depth: int = 3
    head_hidden_dim: int = 256
    head_norm: str = "layernorm"
    point_backbone_norm: str = "groupnorm"
    use_condition_pool: bool = True
    use_aux_heads: bool = True
    use_csb: bool = True
    binding_dim: int = 256
    binding_temperature: float = 0.07
    csb_prior_floor: float = 0.01
    csb_token_weight_power: float = 1.2
    csb_surface_score_power: float = 1.25
    decoder_layers: int = 6
    decoder_heads: int = 4
    decoder_mlp_ratio: float = 2.0
    use_aff_patch_router: bool = True
    image_patch_dim: int = 1024
    router_feature_source: str = "dinov2"
    router_feature_dino: str = "dinov2_vitl14_reg"
    router_feature_dino_image_size: int = 224
    aff_router_alpha_init: float = -4.5
    aff_router_score_floor: float = 0.03
    aff_router_bias_scale: float = 2.5
    aff_router_anchor_gate_floor: float = 0.03
    aff_router_prior_power: float = 1.0
    aff_router_append_aff_token: bool = True
    aff_router_aff_token_weight: float = 0.5


class PointNet2ConditionFusion(nn.Module):
    """ContAff Setting-1 model with PointNet++ MSG geometry."""

    def __init__(self, cfg: PointNet2ConditionFusionConfig | None = None) -> None:
        super().__init__()
        cfg = cfg or PointNet2ConditionFusionConfig()
        if cfg != PointNet2ConditionFusionConfig():
            raise ValueError("Expected the default PointNet2ConditionFusionConfig.")
        if not cfg.use_aff_patch_router:
            raise ValueError("ContAff-Bind requires the Aff-token Router")
        self.cfg = cfg
        self.encoder = PointNet2MSGEncoder(anchor_points=cfg.anchor_points)

        binding_kwargs = {
            "surface_dim": cfg.emb_dim,
            "condition_dim": cfg.emb_dim,
            "binding_dim": cfg.binding_dim,
            "dropout": cfg.dropout,
            "temperature": cfg.binding_temperature,
            "token_weight_power": cfg.csb_token_weight_power,
            "surface_score_power": cfg.csb_surface_score_power,
        }
        self.bind_p3 = ContactSurfaceBinding(**binding_kwargs)
        self.bind_p2 = ContactSurfaceBinding(**binding_kwargs)

        self.fp3 = PointNetFeaturePropagation(
            in_channel=512 + cfg.emb_dim,
            mlp=[768, 512],
        )
        self.fp2 = PointNetFeaturePropagation(
            in_channel=832,
            mlp=[768, 512],
        )
        self.fp1 = PointNetFeaturePropagation(
            in_channel=518,
            mlp=[512, 512],
        )
        normalization = str(cfg.point_backbone_norm).lower()
        if normalization in {"groupnorm", "group_norm", "gn"}:
            _replace_batchnorm_with_groupnorm(self.encoder)
            _replace_batchnorm_with_groupnorm(self.fp3)
            _replace_batchnorm_with_groupnorm(self.fp2)
            _replace_batchnorm_with_groupnorm(self.fp1)
        elif normalization not in {
            "batchnorm",
            "batch_norm",
            "bn",
        }:
            raise ValueError("point_backbone_norm must be groupnorm or batchnorm")

        self.condition_score = nn.Linear(
            cfg.emb_dim,
            1,
            bias=False,
        )
        self.condition_to_point = nn.Linear(
            cfg.emb_dim,
            cfg.emb_dim,
        )
        self.aff_patch_router = AffTokenPatchRouter(
            condition_dim=cfg.condition_dim,
            patch_dim=cfg.image_patch_dim,
            point_dim=cfg.emb_dim,
            num_heads=cfg.decoder_heads,
            score_floor=cfg.aff_router_score_floor,
            bias_scale=cfg.aff_router_bias_scale,
            anchor_gate_floor=cfg.aff_router_anchor_gate_floor,
            prior_power=cfg.aff_router_prior_power,
            alpha_init=cfg.aff_router_alpha_init,
            dropout=cfg.dropout,
        )
        self.decoder_blocks = nn.ModuleList(
            [
                SurfaceAnchorDecoderBlock(
                    point_dim=cfg.emb_dim,
                    anchor_dim=cfg.emb_dim,
                    condition_dim=cfg.emb_dim,
                    num_heads=cfg.decoder_heads,
                    mlp_ratio=cfg.decoder_mlp_ratio,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.decoder_layers)
            ]
        )
        head_input_dim = cfg.emb_dim * 3 if cfg.use_condition_pool else cfg.emb_dim
        self.head = self._make_head(
            head_input_dim,
            cfg.head_hidden_dim,
            cfg.head_depth,
            cfg.dropout,
            cfg.head_norm,
        )
        self.use_aux_heads = bool(cfg.use_aux_heads)
        if self.use_aux_heads:
            self.aux_p2 = nn.Linear(cfg.emb_dim, 1)
            self.aux_p3 = nn.Linear(cfg.emb_dim, 1)


    @staticmethod
    def _make_head(
        input_dim: int,
        hidden_dim: int,
        depth: int,
        dropout: float,
        normalization: str,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        current_dim = int(input_dim)
        normalization = str(normalization).lower()
        for _ in range(max(1, int(depth))):
            layers.append(nn.Linear(current_dim, int(hidden_dim)))
            if normalization in {"batchnorm", "batch_norm", "bn"}:
                layers.extend(
                    [
                        SwapAxes(),
                        nn.BatchNorm1d(int(hidden_dim)),
                        SwapAxes(),
                    ]
                )
            elif normalization in {
                "layernorm",
                "layer_norm",
                "ln",
            }:
                layers.append(nn.LayerNorm(int(hidden_dim)))
            elif normalization not in {"", "none", "identity"}:
                raise ValueError(f"unsupported head normalization: {normalization}")
            layers.extend([nn.GELU(), nn.Dropout(float(dropout))])
            current_dim = int(hidden_dim)
        layers.append(nn.Linear(current_dim, 1))
        return nn.Sequential(*layers)

    def pool_condition(
        self,
        condition_tokens: torch.Tensor,
        condition_valid_mask: torch.Tensor | None,
        condition_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        condition_tokens = torch.nan_to_num(
            condition_tokens,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        scores = self.condition_score(condition_tokens).squeeze(-1)
        if condition_weights is not None:
            if condition_weights.shape != scores.shape:
                raise ValueError("condition weights and tokens must align")
            prior = torch.nan_to_num(
                condition_weights.to(
                    device=scores.device,
                    dtype=scores.dtype,
                ),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp_min(1e-6)
            scores = scores + prior.log()
        if condition_valid_mask is not None:
            valid = condition_valid_mask.bool()
            if valid.shape != scores.shape:
                raise ValueError("condition mask and tokens must align")
            empty = ~valid.any(dim=1)
            if empty.any():
                valid = valid.clone()
                valid[empty, 0] = True
            scores = scores.masked_fill(~valid, -torch.inf)
        weights = torch.nan_to_num(
            torch.softmax(scores, dim=1),
            nan=0.0,
        )
        return torch.sum(
            condition_tokens * weights.unsqueeze(-1),
            dim=1,
        )

    def _route_condition(
        self,
        *,
        aff_token: torch.Tensor,
        image_patch_tokens: torch.Tensor,
        image_patch_scores: torch.Tensor | None,
        image_patch_xy: torch.Tensor | None,
        image_patch_valid_mask: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:


        routed = self.aff_patch_router(
            aff_token=aff_token,
            image_patch_tokens=image_patch_tokens,
            image_patch_scores=image_patch_scores,
            image_patch_xy=image_patch_xy,
            image_patch_valid_mask=image_patch_valid_mask,
        )
        tokens = routed["routed_patch_tokens"]
        valid = routed["routed_patch_valid_mask"]
        prior = routed["patch_prior"].to(
            device=tokens.device,
            dtype=tokens.dtype,
        )
        floor = float(self.cfg.csb_prior_floor)
        if floor < 0.0 or floor >= 1.0:
            raise ValueError("csb_prior_floor must be in [0,1)")
        weights = floor + (1.0 - floor) * prior

        aff_base = routed["aff_base_token"].to(
            device=tokens.device,
            dtype=tokens.dtype,
        )
        tokens = torch.cat([tokens, aff_base], dim=1)
        valid = torch.cat(
            [
                valid,
                torch.ones(
                    valid.shape[0],
                    1,
                    device=valid.device,
                    dtype=torch.bool,
                ),
            ],
            dim=1,
        )
        weights = torch.cat(
            [
                weights,
                weights.new_full(
                    (weights.shape[0], 1),
                    float(self.cfg.aff_router_aff_token_weight),
                ),
            ],
            dim=1,
        )
        return tokens, valid, weights, routed

    def forward(
        self,
        xyz: torch.Tensor,
        point_features: torch.Tensor | None = None,
        aff_token: torch.Tensor | None = None,
        image_patch_tokens: torch.Tensor | None = None,
        image_patch_scores: torch.Tensor | None = None,
        image_patch_xy: torch.Tensor | None = None,
        image_patch_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if point_features is not None:
            raise ValueError("ContAff-Bind expects XYZ coordinates without additional point features")
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError("xyz must have shape [B,N,3]")
        if aff_token is None or image_patch_tokens is None:
            raise ValueError("AFF and dense image patch features are required")

        number_of_points = int(xyz.shape[1])
        hierarchy = self.encoder(xyz.transpose(1, 2).contiguous())
        p0, p1, p2, p3 = hierarchy
        (
            routed_tokens,
            routed_valid,
            routed_weights,
            router_output,
        ) = self._route_condition(
            aff_token=aff_token,
            image_patch_tokens=image_patch_tokens,
            image_patch_scores=image_patch_scores,
            image_patch_xy=image_patch_xy,
            image_patch_valid_mask=image_patch_valid_mask,
        )

        binding: dict[str, torch.Tensor] = {}
        bound_p3 = self.bind_p3(
            p3[1].transpose(1, 2).contiguous(),
            routed_tokens,
            routed_valid,
            routed_weights,
        )
        bound_p2 = self.bind_p2(
            p2[1].transpose(1, 2).contiguous(),
            routed_tokens,
            routed_valid,
            routed_weights,
        )
        p3_fused_bnc = bound_p3["feat"]
        p2_fused_bnc = bound_p2["feat"]
        p3_fused = p3_fused_bnc.transpose(
            1,
            2,
        ).contiguous()
        p2_fused = p2_fused_bnc.transpose(
            1,
            2,
        ).contiguous()
        binding = {
            "p3_score": bound_p3["binding_score"],
            "p2_score": bound_p2["binding_score"],
            "p3_contact_to_surface": (bound_p3["contact_to_surface"]),
            "p2_contact_to_surface": (bound_p2["contact_to_surface"]),
            "p3_surface_logits": (bound_p3["surface_logits"]),
            "p2_surface_logits": (bound_p2["surface_logits"]),
        }
        propagated_p2 = self.fp3(
            p2[0],
            p3[0],
            p2_fused,
            p3_fused,
        )
        propagated_p1 = self.fp2(
            p1[0],
            p2[0],
            p1[1],
            propagated_p2,
        )
        propagated_p0 = self.fp1(
            p0[0],
            p1[0],
            torch.cat([p0[0], p0[1]], dim=1),
            propagated_p1,
        )
        point_feat = propagated_p0.transpose(
            1,
            2,
        ).contiguous()
        p2_anchor_feat = propagated_p2.transpose(
            1,
            2,
        ).contiguous()
        p2_xyz = p2[0].transpose(1, 2).contiguous()
        for block in self.decoder_blocks:
            point_feat = block(
                point_feat,
                p2_xyz,
                p2_anchor_feat,
                routed_tokens,
                routed_valid,
            )

        condition_summary = self.pool_condition(
            routed_tokens,
            routed_valid,
        )
        condition_at_points = (
            self.condition_to_point(condition_summary)
            .unsqueeze(1)
            .expand(
                -1,
                number_of_points,
                -1,
            )
        )
        head_input = torch.cat(
            [
                point_feat,
                condition_at_points,
                point_feat * condition_at_points,
            ],
            dim=-1,
        )
        logits = torch.nan_to_num(
            self.head(head_input).squeeze(-1),
            nan=0.0,
            posinf=20.0,
            neginf=-20.0,
        )
        output: dict[str, Any] = {
            "logits": logits,
            "scores": torch.sigmoid(logits),
            "points": {
                "p0": xyz,
                "p1": p1[0].transpose(1, 2).contiguous(),
                "p2": p2[0].transpose(1, 2).contiguous(),
                "p3": p3[0].transpose(1, 2).contiguous(),
            },
            "features": {
                "p2": p2[1].transpose(1, 2).contiguous(),
                "p3": p3[1].transpose(1, 2).contiguous(),
                "p2_fused": p2_fused_bnc,
                "p3_fused": p3_fused_bnc,
                "g2": p2_anchor_feat,
                "p0_up": point_feat,
            },
            "condition_summary": condition_summary,
        }
        if self.use_aux_heads:
            output["aux_logits"] = {
                "p2": self.aux_p2(p2_anchor_feat).squeeze(-1),
                "p3": self.aux_p3(p3_fused_bnc).squeeze(-1),
            }
        if binding:
            output["binding"] = binding
        if router_output is not None:
            output["aff_patch_router"] = {
                key: value
                for key, value in router_output.items()
                if key
                not in {
                    "routed_patch_tokens",
                    "routed_patch_valid_mask",
                }
            }

        return output


ContAffBind = PointNet2ConditionFusion


PUBLIC_DIM = 512
ENCODED_DIM = 128
EVEN_LOCAL_DIM = 3 + 2 + 2 * ENCODED_DIM
EVEN_GLOBAL_DIM = 2 * (2 + 2 * ENCODED_DIM)
ODD_LOCAL_DIM = 1 + ENCODED_DIM
ODD_GLOBAL_DIM = 1 + 4 * ENCODED_DIM
GAIN_INPUT_DIM = EVEN_LOCAL_DIM + EVEN_GLOBAL_DIM
RESIDUAL_INPUT_DIM = GAIN_INPUT_DIM + ODD_LOCAL_DIM + ODD_GLOBAL_DIM
MAX_LOG_GAIN = 1.2
MAX_SIGNED_RESIDUAL = 0.5


class SharedResponseAdapter(nn.Module):
    """Common continuous denoising and signed-residual recovery probe."""

    def __init__(self) -> None:
        super().__init__()
        self.feature_encoder = nn.Sequential(
            nn.LayerNorm(PUBLIC_DIM),
            nn.Linear(PUBLIC_DIM, 256, bias=False),
            nn.GELU(),
            nn.Linear(256, ENCODED_DIM, bias=False),
            nn.GELU(),
        )
        self.gain_mlp = nn.Sequential(
            nn.Linear(GAIN_INPUT_DIM, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.residual_mlp = nn.Sequential(
            nn.Linear(RESIDUAL_INPUT_DIM, 384),
            nn.GELU(),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Linear(192, 1),
        )
        # Both response branches are exactly neutral at initialization.
        nn.init.zeros_(self.gain_mlp[-1].weight)
        nn.init.zeros_(self.gain_mlp[-1].bias)
        nn.init.zeros_(self.residual_mlp[-1].weight)
        nn.init.zeros_(self.residual_mlp[-1].bias)

    @staticmethod
    def normalize_xyz(xyz: torch.Tensor) -> torch.Tensor:
        centered = xyz - xyz.mean(dim=1, keepdim=True)
        radius = centered.square().sum(dim=-1).sqrt().amax(dim=1, keepdim=True)
        return centered / radius.clamp_min(1e-6).unsqueeze(-1)

    @staticmethod
    def _validate(
        prediction_a: torch.Tensor,
        prediction_b: torch.Tensor,
        latent_a: torch.Tensor,
        latent_b: torch.Tensor,
        xyz: torch.Tensor,
    ) -> None:
        if prediction_a.ndim != 2 or prediction_a.shape != prediction_b.shape:
            raise ValueError("endpoint predictions must share shape [B,N]")
        if latent_a.shape != prediction_a.shape + (PUBLIC_DIM,):
            raise ValueError("endpoint A latent must have shape [B,N,512]")
        if latent_b.shape != latent_a.shape:
            raise ValueError("endpoint latents must share shape")
        if xyz.shape != prediction_a.shape + (3,):
            raise ValueError("XYZ must have shape [B,N,3]")
        for name, value in (
            ("prediction_a", prediction_a),
            ("prediction_b", prediction_b),
            ("latent_a", latent_a),
            ("latent_b", latent_b),
            ("xyz", xyz),
        ):
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} contains non-finite values")

    def forward(
        self,
        prediction_a: torch.Tensor,
        prediction_b: torch.Tensor,
        latent_a: torch.Tensor,
        latent_b: torch.Tensor,
        xyz: torch.Tensor,
        *,
        bypass: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        self._validate(prediction_a, prediction_b, latent_a, latent_b, xyz)
        frozen_delta = prediction_a - prediction_b
        frozen_mean = 0.5 * (prediction_a + prediction_b)
        if bypass:
            return (
                prediction_a,
                prediction_b,
                {
                    "bypass": prediction_a.new_ones(()),
                    "frozen_delta": frozen_delta,
                    "final_delta": frozen_delta,
                    "gain": prediction_a.new_ones(prediction_a.shape),
                    "signed_residual": prediction_a.new_zeros(prediction_a.shape),
                    "probability_residual": prediction_a.new_zeros(prediction_a.shape),
                    "prediction_a_base": prediction_a,
                    "prediction_b_base": prediction_b,
                },
            )

        encoded_a = self.feature_encoder(latent_a)
        encoded_b = self.feature_encoder(latent_b)
        encoded_mean = 0.5 * (encoded_a + encoded_b)
        encoded_signed = encoded_a - encoded_b
        encoded_abs = encoded_signed.abs()
        xyz_normalized = self.normalize_xyz(xyz)

        even_local = torch.cat(
            (
                xyz_normalized,
                frozen_mean.unsqueeze(-1),
                frozen_delta.abs().unsqueeze(-1),
                encoded_mean,
                encoded_abs,
            ),
            dim=-1,
        )
        even_without_xyz = even_local[..., 3:]
        even_global_single = torch.cat(
            (
                even_without_xyz.mean(dim=1),
                even_without_xyz.amax(dim=1),
            ),
            dim=-1,
        )
        even_global = even_global_single.unsqueeze(1).expand(
            -1, prediction_a.shape[1], -1
        )
        gain_input = torch.cat((even_local, even_global), dim=-1)

        odd_local = torch.cat((frozen_delta.unsqueeze(-1), encoded_signed), dim=-1)
        odd_global_single = torch.cat(
            (
                frozen_delta.mean(dim=1, keepdim=True),
                encoded_signed.mean(dim=1),
                *(
                    (encoded_signed * xyz_normalized[..., axis].unsqueeze(-1)).mean(
                        dim=1
                    )
                    for axis in range(3)
                ),
            ),
            dim=-1,
        )
        odd_global = odd_global_single.unsqueeze(1).expand(
            -1, prediction_a.shape[1], -1
        )
        positive = torch.cat((gain_input, odd_local, odd_global), dim=-1)
        negative = torch.cat((gain_input, -odd_local, -odd_global), dim=-1)
        if (
            gain_input.shape[-1] != GAIN_INPUT_DIM
            or positive.shape[-1] != RESIDUAL_INPUT_DIM
        ):
            raise RuntimeError("shared response adapter input ledger mismatch")

        raw_log_gain = self.gain_mlp(gain_input).squeeze(-1)
        log_gain = MAX_LOG_GAIN * torch.tanh(raw_log_gain)
        gain = torch.exp(log_gain)
        positive_residual = self.residual_mlp(positive).squeeze(-1)
        negative_residual = self.residual_mlp(negative).squeeze(-1)
        signed_residual = MAX_SIGNED_RESIDUAL * torch.tanh(
            0.5 * (positive_residual - negative_residual)
        )
        final_delta = gain * frozen_delta + signed_residual
        output_a = (frozen_mean + 0.5 * final_delta).clamp(0.0, 1.0)
        output_b = (frozen_mean - 0.5 * final_delta).clamp(0.0, 1.0)
        probability_residual = (output_a - output_b) - frozen_delta
        return (
            output_a,
            output_b,
            {
                "prediction_a_base": prediction_a,
                "prediction_b_base": prediction_b,
                "frozen_delta": frozen_delta,
                "final_delta": output_a - output_b,
                "raw_final_delta": final_delta,
                "gain": gain,
                "log_gain": log_gain,
                "signed_residual": signed_residual,
                "probability_residual": probability_residual,
            },
        )
