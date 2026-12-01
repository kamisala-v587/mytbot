"""Demonstration encoder: head and wrists stay separate for two layers, then merge.

Input is the existing P5 cache ``[B, K, 3, P, Dv]`` with cameras ordered
head, left wrist, right wrist. The two wrist views share one Q-Former and are
told apart by a camera embedding. The merge block cross-attends a fixed set of
queries to those tokens and projects Z to the language-tower width.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_encoding(x: torch.Tensor, dim: int, max_octaves: float = 8.0) -> torch.Tensor:
    half = dim // 2
    i = torch.arange(half, device=x.device, dtype=torch.float32)
    freq = math.pi * (2.0 ** (i * (max_octaves / max(1, half - 1))))
    angles = x.float().clamp(0.0, 1.0)[..., None] * freq
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class _CrossBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_mult: int) -> None:
        super().__init__()
        self.cross_norm_q, self.cross_norm_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * ff_mult), nn.GELU(), nn.Linear(dim * ff_mult, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_padding: torch.Tensor | None = None) -> torch.Tensor:
        kvn = self.cross_norm_kv(kv)
        q = q + self.cross(self.cross_norm_q(q), kvn, kvn, key_padding_mask=kv_padding, need_weights=False)[0]
        qn = self.self_norm(q)
        q = q + self.self_attn(qn, qn, qn, need_weights=False)[0]
        return q + self.ff(self.ff_norm(q))


class _StreamQFormer(nn.Module):
    """One camera stream, or both wrists stacked as extra cameras."""

    def __init__(self, *, visual_dim: int, dim: int, layers: int, heads: int, ff_mult: int, cameras: int, per_slot: int) -> None:
        super().__init__()
        self.per_slot = per_slot
        self.input_proj = nn.Linear(visual_dim, dim)
        self.camera_embedding = nn.Parameter(torch.zeros(cameras, dim))
        self.spatial_embedding = nn.Parameter(torch.zeros(1, dim))
        self.valid_embedding = nn.Parameter(torch.zeros(2, dim))
        self.time_proj = nn.Linear(dim, dim)
        self.queries = nn.Parameter(torch.randn(per_slot, dim) * 0.02)
        self.query_time_proj = nn.Linear(dim, dim)
        self.layers = nn.ModuleList(_CrossBlock(dim, heads, ff_mult) for _ in range(layers))

    def forward(
        self,
        feats: torch.Tensor,
        time: torch.Tensor,
        camera_valid: torch.Tensor,
        spatial: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``feats`` is ``[B, K, C, P, Dv]``. Returns tokens ``[B, K * per_slot, D]`` and a padding mask."""
        b, k, c, p, _ = feats.shape
        dtype = self.input_proj.weight.dtype
        t_emb = self.time_proj(sinusoidal_encoding(time, self.time_proj.in_features).to(dtype))
        spatial_emb = self.spatial_embedding if spatial is None else spatial
        x = (
            self.input_proj(feats.to(dtype))
            + self.camera_embedding[None, None, :, None]
            + spatial_emb
            + self.valid_embedding[camera_valid.long()][:, :, :, None]
            + t_emb[:, :, None, None]
        ).reshape(b, k * c * p, -1)
        padding = (~camera_valid)[:, :, :, None].expand(-1, -1, -1, p).reshape(b, k * c * p)
        q_time = self.query_time_proj(sinusoidal_encoding(time, self.query_time_proj.in_features).to(dtype))
        q = (self.queries[None, None] + q_time[:, :, None]).reshape(b, k * self.per_slot, -1)
        for layer in self.layers:
            q = layer(q, x, kv_padding=padding)
        return q, padding


class SplitDemoQFormer(nn.Module):
    def __init__(
        self,
        *,
        visual_dim: int = 2560,
        dim: int = 1024,
        out_dim: int = 2560,
        heads: int = 8,
        ff_mult: int = 4,
        branch_layers: int = 2,
        per_slot: int = 2,
        num_z: int = 128,
        spatial_tokens: int = 5,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        self.spatial_embedding = nn.Parameter(torch.zeros(spatial_tokens, dim))
        self.head = _StreamQFormer(
            visual_dim=visual_dim, dim=dim, layers=branch_layers, heads=heads, ff_mult=ff_mult, cameras=1, per_slot=per_slot
        )
        self.wrist = _StreamQFormer(
            visual_dim=visual_dim, dim=dim, layers=branch_layers, heads=heads, ff_mult=ff_mult, cameras=2, per_slot=per_slot
        )
        self.merge_queries = nn.Parameter(torch.randn(num_z, dim) * 0.02)
        self.merge = _CrossBlock(dim, heads, ff_mult)
        self.output_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, out_dim))

    def forward(self, feats: torch.Tensor, time: torch.Tensor, camera_valid: torch.Tensor) -> torch.Tensor:
        """``feats [B, K, 3, P, Dv]``, ``camera_valid [B, K, 3]`` -> ``Z [B, num_z, out_dim]``."""
        if feats.shape[2] != 3:
            raise ValueError(f"expected 3 cameras, got {feats.shape[2]}")
        spatial = self.spatial_embedding[None, None, None, :, :]
        head, _ = self.head(feats[:, :, 0:1], time, camera_valid[:, :, 0:1], spatial)
        wrist, _ = self.wrist(feats[:, :, 1:3], time, camera_valid[:, :, 1:3], spatial)
        tokens = torch.cat([head, wrist], dim=1)
        # A camera that is invalid at every slot contributes only padded keys.
        # The stream Q-Former already dropped those keys from its own attention.
        q = self.merge_queries[None].expand(feats.shape[0], -1, -1)
        q = self.merge(q, tokens)
        return self.output_proj(q)
