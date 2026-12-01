"""BPV5EX policy.

User segment: system, demonstration Z, current observation, proprioception, actions.
Query segment: Z and 96 query slots, a separate forward. Cross-entropy updates the
demonstration encoder and the query slots. Language-tower weights stay frozen for
that forward and train from the 32-D flow loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from lerobot.policies.BPV5EX.configuration_bpv5ex import BPV5EXConfig
from lerobot.policies.BPV5EX.qformer import SplitDemoQFormer
from lerobot.policies.BPV5EX.segments import query_segment_mask
from lerobot.policies.BPV5QFormer.modeling_bpv5qformer import masked_flow_loss_dims
from lerobot.policies.BPV5StageB.modeling_bpv5stageb_v2 import (
    CAMERAS,
    HEAD_DEMO_FIRST,
    TAIL,
    BPV5StageBV2Model,
    BPV5StageBV2Policy,
)
from lerobot.policies.q35.modeling_q35 import Q35Model, Q35Policy, debug_check_finite
from lerobot.policies.q35.token_layout import Q35TokenLayout
from lerobot.utils.constants import ACTION

AFTER_Z = "\nObservation:"
AFTER_CAMERAS = "\nProprioception: "


class BPV5EXModel(BPV5StageBV2Model):
    def __init__(self, config: BPV5EXConfig) -> None:
        Q35Model.__init__(self, config)
        hidden = int(self.core.backbone.vlm.config.text_config.hidden_size)
        self.demo_encoder = SplitDemoQFormer(
            visual_dim=int(config.visual_dim),
            dim=int(config.qformer_dim),
            out_dim=hidden,
            heads=int(config.qformer_num_heads),
            ff_mult=int(config.qformer_ff_mult),
            branch_layers=int(config.qformer_num_layers),
            per_slot=2,
            num_z=int(config.num_demo_tokens),
            spatial_tokens=int(config.spatial_tokens),
        )
        self.demo_start = nn.Parameter(torch.randn(hidden) * 0.02)
        self.demo_end = nn.Parameter(torch.randn(hidden) * 0.02)
        self.query_embed = nn.Parameter(torch.randn(int(config.query_len), hidden) * 0.02)
        self._tokenizer = None
        self._fixed_ids: dict[str, torch.Tensor] = {}
        for param in self.core.state_projection.parameters():
            param.requires_grad_(False)
        self.apply_phase()

    def apply_phase(self) -> None:
        backbone = self.core.backbone
        for param in backbone.vlm.parameters():
            param.requires_grad_(False)
        for param in backbone.vlm_language_model.parameters():
            param.requires_grad_(True)
        for param in backbone.vlm.get_input_embeddings().parameters():
            param.requires_grad_(False)
        head = getattr(backbone.vlm, "lm_head", None)
        if head is not None:
            for param in head.parameters():
                param.requires_grad_(False)
        for param in self.demo_encoder.parameters():
            param.requires_grad_(True)
        self.demo_start.requires_grad_(True)
        self.demo_end.requires_grad_(True)
        self.query_embed.requires_grad_(True)
        for param in self.core.state_projection.parameters():
            param.requires_grad_(False)

    def _language_parameters(self) -> list[nn.Parameter]:
        return list(self.core.backbone.vlm_language_model.parameters())

    def build_prefix(self, batch, z_demo, *, blank_demo=None):
        n = z_demo.shape[0]
        vlm = self.core.backbone.vlm
        embed = vlm.get_input_embeddings()
        dtype = embed.weight.dtype
        device = z_demo.device
        if blank_demo is not None:
            z_demo = z_demo * (~blank_demo.to(device=device)).to(dtype=z_demo.dtype)[:, None, None]
        z = z_demo.to(dtype)
        images, image_ids, grid = self._vision(batch, n, dtype)
        weight = embed.weight
        v_start = weight[int(vlm.config.vision_start_token_id)].to(dtype)
        v_end = weight[int(vlm.config.vision_end_token_id)].to(dtype)
        pad_id = int(getattr(vlm.config, "pad_token_id", 0) or 0)
        proprio, proprio_ids, proprio_ok = self._proprio(batch, n, device)
        proprio = proprio.to(dtype)

        parts, ids, valid, types = [], [], [], []

        def add(emb, tok, ok):
            parts.append(emb)
            ids.append(tok)
            valid.append(ok)
            types.append(torch.zeros(tok.shape, dtype=torch.long, device=device))

        def text(value: str):
            emb, tok = self._fixed(value, n, device, dtype)
            add(emb, tok, torch.ones(tok.shape, dtype=torch.bool, device=device))

        text(HEAD_DEMO_FIRST)
        add(
            self.demo_start.to(dtype).expand(n, 1, -1),
            torch.full((n, 1), pad_id, dtype=torch.long, device=device),
            torch.ones(n, 1, dtype=torch.bool, device=device),
        )
        add(
            z,
            torch.full((n, z.shape[1]), pad_id, dtype=torch.long, device=device),
            torch.ones(n, z.shape[1], dtype=torch.bool, device=device),
        )
        add(
            self.demo_end.to(dtype).expand(n, 1, -1),
            torch.full((n, 1), pad_id, dtype=torch.long, device=device),
            torch.ones(n, 1, dtype=torch.bool, device=device),
        )
        text(AFTER_Z)
        vs_id = int(vlm.config.vision_start_token_id)
        ve_id = int(vlm.config.vision_end_token_id)
        cam_ok = batch["obs.camera_valid"].reshape(n, 3)
        for c, name in enumerate(CAMERAS):
            text(f" {name}: ")
            span = 1 + images.shape[2] + 1
            block = torch.cat([v_start.expand(n, 1, -1), images[:, c], v_end.expand(n, 1, -1)], dim=1)
            tok = torch.cat(
                [
                    torch.full((n, 1), vs_id, dtype=torch.long, device=device),
                    image_ids[:, c],
                    torch.full((n, 1), ve_id, dtype=torch.long, device=device),
                ],
                dim=1,
            )
            add(block, tok, cam_ok[:, c : c + 1].expand(n, span))
            types[-1][:, 1:-1] = 1
        text(AFTER_CAMERAS)
        add(proprio, proprio_ids, proprio_ok)
        text(TAIL)
        return torch.cat(parts, 1), torch.cat(valid, 1), torch.cat(ids, 1), torch.cat(types, 1), grid.reshape(n, 3, 3)

    def _query_ce(self, z: torch.Tensor, batch: dict) -> torch.Tensor:
        """Parallel CE. Language-tower weights are not in this graph."""
        ids = batch["query_label.input_ids"]
        mask = batch["query_label.attention_mask"].bool()
        if ids.ndim == 3:
            ids = ids[:, 0]
            mask = mask[:, 0]
        ids = ids.to(device=z.device)
        mask = mask.to(device=z.device)
        n, nz, _ = z.shape
        if ids.shape != (n, int(self.config.query_len)):
            raise ValueError(f"query labels {tuple(ids.shape)} != {(n, int(self.config.query_len))}")
        dtype = self.core.backbone.vlm.get_input_embeddings().weight.dtype
        queries = self.query_embed.to(dtype=dtype)[None].expand(n, -1, -1)
        hidden = torch.cat([z.to(dtype), queries], dim=1)
        base = query_segment_mask({"demo": nz, "query": queries.shape[1]}, device=z.device)
        valid = torch.cat([torch.ones(n, nz, dtype=torch.bool, device=z.device), mask], dim=1)
        attn = base[None, None] & valid[:, None, None, :] & valid[:, None, :, None]
        length = hidden.shape[1]
        positions = torch.arange(length, device=z.device)[None, None].expand(3, n, length)
        flags = [param.requires_grad for param in self._language_parameters()]
        try:
            for param in self._language_parameters():
                param.requires_grad_(False)
            out = self.core.backbone.forward_vlm(hidden, attention_mask=attn, position_ids=positions)
        finally:
            for param, flag in zip(self._language_parameters(), flags, strict=True):
                param.requires_grad_(flag)
        pred = out[:, nz:]
        weight = self.core.backbone.vlm.get_input_embeddings().weight.detach()
        logits = F.linear(pred, weight)
        token_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), ids.reshape(-1), reduction="none"
        ).view(n, -1)
        token_loss = torch.where(mask, token_loss, torch.zeros_like(token_loss))
        return token_loss.sum() / mask.sum().clamp_min(1)

    def _run(self, batch, *, noise, time, blank_demo, sample_steps: int | None):
        core, cfg = self.core, self.config
        z = self.demo_encoder(batch["demo.feats"], batch["demo.time"], batch["demo.camera_valid"])
        query_loss = None
        if sample_steps is None and "query_label.input_ids" in batch:
            query_loss = self._query_ce(z, batch)
        segments = int(batch[ACTION].shape[1])
        z = z.repeat_interleave(segments, dim=0)
        prefix, valid, ids, mm, grid = self.build_prefix(batch, z, blank_demo=blank_demo)
        n = prefix.shape[0]
        actions = batch[ACTION].reshape(n, batch[ACTION].shape[2], -1)
        actions = F.pad(actions, (0, cfg.max_action_dim - actions.shape[-1])).float()
        horizon = actions.shape[1]
        empty = prefix.new_zeros(n, 0, core.hidden_size)
        if sample_steps is None:
            noise = torch.randn_like(actions) if noise is None else noise
            if time is None:
                beta = torch.distributions.Beta(
                    torch.tensor(cfg.time_sampling_beta_alpha, device=actions.device),
                    torch.tensor(cfg.time_sampling_beta_beta, device=actions.device),
                )
                time = (1 - beta.sample((n,))) * cfg.time_sampling_scale
            t = time[:, None, None]
            noisy = (1 - t) * noise + t * actions
            target = actions - noise
            action_hidden = core._action_inputs(noisy, time).to(prefix.dtype)
        else:
            action_hidden = prefix.new_zeros(n, horizon, core.hidden_size)
            target = None
        layout = Q35TokenLayout.for_step("robot", expert_type="action", vlm=prefix.shape[1], state=0, action=horizon)
        if layout.total_tokens > int(self.config.max_length):
            raise RuntimeError(
                f"prefix+actions is {layout.total_tokens} tokens, above max_length {self.config.max_length}"
            )
        full_valid = torch.cat([valid, torch.ones(n, horizon, dtype=torch.bool, device=prefix.device)], 1)
        mask = layout.build_attention_mask(valid_mask=full_valid, causal_vlm=True)
        positions = self.build_position_ids(ids, mm, grid.reshape(-1, 3), valid, horizon)
        if positions.shape[-1] != layout.total_tokens:
            raise RuntimeError(f"rope length {positions.shape[-1]} != tokens {layout.total_tokens}")
        if sample_steps is None:
            _, _, action_out = core._forward_joint(
                prefix, empty, action_hidden, attention_mask=mask, position_ids=positions
            )
            predicted = core.action_head(action_out.to(core.action_head.weight.dtype)).float()
            flow = F.mse_loss(predicted, target.float(), reduction="none")
            return flow, noise, time, query_loss
        vlm_end = layout.span("vlm").stop
        _, _, cache = core.backbone.prepare_inference(
            prefix, empty, attention_mask=mask[..., :vlm_end, :vlm_end], position_ids=positions[..., :vlm_end]
        )
        suffix = slice(layout.span("action").start, layout.total_tokens)
        act_mask, act_pos = mask[..., suffix, :], positions[..., suffix]
        if noise is None:
            noise = torch.randn(n, horizon, int(cfg.max_action_dim), device=prefix.device)
        steps = int(sample_steps)
        sampled = noise.clone().float()
        for step in range(steps):
            t = torch.full((n,), step / steps, device=prefix.device)
            sampled = sampled + core.denoise_cached(sampled, t, cache, act_mask, act_pos).float() / steps
        return sampled

    def forward_segments(self, batch, *, noise=None, time=None, blank_demo=None):
        flow, noise, time, query_loss = self._run(
            batch, noise=noise, time=time, blank_demo=blank_demo, sample_steps=None
        )
        result = {"flow": flow, "noise": noise, "time": time, "query_loss": query_loss}
        debug_check_finite("bpv5ex.flow", result)
        return result


class BPV5EXPolicy(BPV5StageBV2Policy):
    config_class = BPV5EXConfig
    name = "bpv5ex"

    def __init__(self, config: BPV5EXConfig) -> None:
        super(Q35Policy, self).__init__(config)
        config.validate_features()
        self.model = BPV5EXModel(config)
        config.qwen3_5_fingerprint = self.model.core.backbone.fingerprint.name
        self.reset()

    def get_optim_params(self):
        cfg = self.config
        groups = {"vlm": [], "qformer": [], "marker": [], "query": [], "act": []}
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith("query_embed"):
                groups["query"].append(param)
            elif "demo_encoder" in name:
                groups["qformer"].append(param)
            elif name.endswith("demo_start") or name.endswith("demo_end"):
                groups["marker"].append(param)
            elif (
                "vlm_language_model" in name
                or ".language_model." in name
                or (".joint_pairs." in name and ".vlm_layer." in name)
            ):
                groups["vlm"].append(param)
            else:
                groups["act"].append(param)
        spec = (
            ("vlm", cfg.vlm_lr),
            ("qformer", cfg.qformer_lr),
            ("marker", cfg.marker_lr),
            ("query", cfg.query_lr),
            ("act", cfg.act_expert_lr),
        )
        out = [{"name": name, "params": groups[name], "lr": float(lr)} for name, lr in spec if groups[name]]
        if not out:
            raise RuntimeError("BPV5EX produced no trainable parameters")
        return out

    def forward(self, batch, *, validation_mode: str | None = None):
        del validation_mode
        losses = self.model.forward_segments(batch)
        flow, step_mask, dim_mask = self._flow_masks(batch, losses["flow"])
        flow_loss = masked_flow_loss_dims(flow, step_mask=step_mask, dim_mask=dim_mask)
        query_loss = losses["query_loss"]
        if query_loss is None:
            query_loss = flow_loss.new_zeros(())
        loss = flow_loss + float(self.config.query_loss_weight) * query_loss
        debug_check_finite("bpv5ex.loss", loss)
        logs = {
            "loss_action": float(flow_loss.detach()),
            "loss_query": float(query_loss.detach()),
        }
        return loss, logs
