"""Stage B synchronous HOM and reusable full-trajectory offline HOM.

多卡时按轨迹分片同时跑，不要串行。正式测评默认可以排除解码失败的数据源，
缺额从其余数据源里补满，并按帧数把轨迹摊到各卡。

matched: M1 partner (L0 same leaf / L1 same leaf + exact task text)
blank:   matched demo with Z_demo zeroed
alt:     another M1 partner from the same bucket, when one exists
wrong:   different task, same source group; prefer same robot_type
         (RoboTwin clean/random of the same task name are NOT wrong)

Language:
  Training-time HOM historically used mask_text=False (full task text).
  The full condition keeps language; comparison conditions remove it.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch

from lerobot.policies.BPV4CDX.common import bootstrap_mean, paired_bootstrap_ratio, to_device
from lerobot.policies.BPV5QFormer.dataset import _init_timer, _log_init_timing, collate_bpv5
from lerobot.policies.BPV5QFormer.heldout_monitor import (
    log_line,
    masked_error_dims,
    trend_advice,
    write_g9_json,
)
from lerobot.policies.BPV5StageB.pairing import choose_partner, choose_wrong_partner
from lerobot.policies.q35.transform_q35 import ACTION_VALID_MASK
from lerobot.utils.constants import ACTION


class StageBHeldoutMonitor:
    def __init__(self, val_ds, *, pad_language: bool = False) -> None:
        self.ds = val_ds
        self.pad_language = bool(pad_language)
        cfg = val_ds.cfg
        started = _init_timer(cfg)
        n = len(val_ds)
        rng = np.random.default_rng(0)
        take = min(int(cfg.heldout_monitor_max_episodes), n)
        self.subset = [int(i) for i in rng.choice(n, size=take, replace=False)] if take else []
        self.batch = int(cfg.heldout_monitor_batch)
        self.starts = {
            i: val_ds.segment_starts(int(val_ds.items[i][2]), mode="fixed") for i in self.subset
        }
        self.matched: dict[int, tuple[str, int]] = {}
        self.alt: dict[int, tuple[str, int]] = {}
        self.wrong: dict[int, tuple[str, int]] = {}
        for i in self.subset:
            rel, ep, _ = val_ds.items[i]
            pool = val_ds.partners[(rel, int(ep))]
            # Preserve the legacy list copy, but never materialize a shared bucket view.
            if isinstance(pool, list):
                pool = list(pool)
            matched_ep = choose_partner(pool, int(ep), i)
            self.matched[i] = (rel, matched_ep)
            if cfg.heldout_monitor_alternate and len(pool) >= 2:
                alt_ep = choose_partner(pool, int(ep), i + 1)
                if alt_ep == matched_ep:
                    alt_ep = choose_partner(pool, int(ep), i + 2)
                if alt_ep != matched_ep:
                    self.alt[i] = (rel, alt_ep)
            if cfg.heldout_monitor_wrong:
                picked = choose_wrong_partner(
                    rel,
                    int(ep),
                    val_ds._pool_eps,
                    index=i,
                    tier_overrides=getattr(cfg, "pairing_tiers", None),
                )
                if picked is not None:
                    self.wrong[i] = picked
        logging.info(
            "Stage B HOM: %d val episodes (M1), alt=%d wrong=%d pad_language=%s "
            "(wrong=same-source prefer same-robot, different task)",
            len(self.subset),
            len(self.alt),
            len(self.wrong),
            self.pad_language,
        )
        _log_init_timing(cfg, "stage_b_heldout_monitor_init", started)

    def _errors(self, policy, idx: list[int], *, partner: dict[int, tuple[str, int]] | None, blank: bool, language: bool = False):
        model = policy.model
        dim = int(policy.config.max_action_dim)
        horizon = int(policy.config.chunk_size)
        m = max(len(self.starts[i]) for i in idx)
        items = []
        for i in idx:
            starts = self.starts[i]
            if len(starts) < m:
                starts = starts + [starts[-1]] * (m - len(starts))
            rel, ep = partner[i] if partner is not None else self.matched[i]
            items.append(
                self.ds.assemble(
                    i,
                    ep,
                    starts,
                    demo_rel=rel,
                    mask_text=False,
                    pad_language=self.pad_language and not language,
                )
            )
        batch = to_device(collate_bpv5(items))
        noise = torch.stack(
            [torch.randn((m, horizon, dim), generator=torch.Generator().manual_seed(i)) for i in idx]
        ).reshape(len(idx) * m, horizon, dim).cuda()
        blank_flag = torch.ones(len(idx), dtype=torch.bool, device=noise.device) if blank else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model.sample_segments(batch, noise=noise, blank_demo=blank_flag).float()
        target = batch[ACTION].reshape(len(idx) * m, horizon, -1)
        step_ok = batch[ACTION_VALID_MASK].reshape(len(idx) * m, -1).bool()
        dim_mask = batch["action.dim_mask"]
        if dim_mask.ndim == 2:
            dim_mask = dim_mask.repeat_interleave(m, dim=0)
        err = masked_error_dims(pred, target, step_ok, dim_mask).reshape(len(idx), m)
        keys = [(i, k) for i in idx for k in range(len(self.starts[i]))]
        flat = [float(err[b, k]) for b, i in enumerate(idx) for k in range(len(self.starts[i]))]
        return np.asarray(flat, dtype=np.float64), keys

    def __call__(self, policy, accelerator=None, step: int | None = None) -> dict:
        from contextlib import nullcontext

        is_fsdp = False
        if accelerator is not None:
            distributed_type = getattr(accelerator, "distributed_type", None)
            try:
                from accelerate.state import DistributedType

                is_fsdp = distributed_type == DistributedType.FSDP
            except Exception:
                is_fsdp = str(distributed_type).endswith("FSDP")

        # DDP / single-process: main-only eval is fine.
        # FSDP: all ranks must enter so collectives / summon_full_params stay matched.
        if accelerator is not None and not accelerator.is_main_process and not is_fsdp:
            return {}

        import time

        t0 = time.time()
        was = policy.training
        policy.eval()

        summon_ctx = nullcontext()
        if is_fsdp:
            try:
                from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

                root = policy
                # Walk one level if Accelerate wrapped a container; prefer the FSDP module.
                if not isinstance(root, FSDP):
                    for child in policy.modules():
                        if isinstance(child, FSDP):
                            root = child
                            break
                if isinstance(root, FSDP):
                    summon_ctx = FSDP.summon_full_params(root, writeback=False)
            except Exception as exc:
                logging.warning("FSDP HOM summon_full_params unavailable (%s); ranks still barrier", exc)

        matched_full, matched, blank, alt, wrong = {}, {}, {}, {}, {}
        with summon_ctx:
            for s in range(0, len(self.subset), self.batch):
                idx = self.subset[s : s + self.batch]
                for store, partner, is_blank, language in (
                    (matched_full, None, False, True),
                    (matched, None, False, False),
                    (blank, None, True, False),
                    (alt, self.alt, False, False),
                    (wrong, self.wrong, False, False),
                ):
                    group = [i for i in idx if partner is None or i in partner]
                    if not group:
                        continue
                    # Non-main FSDP ranks run the same forwards (same seeds/data) so
                    # all-gather counts match; only main keeps metrics below.
                    values, keys = self._errors(
                        policy,
                        group,
                        partner=None if partner is None else {i: partner[i] for i in group},
                        blank=is_blank,
                        language=language,
                    )
                    if accelerator is None or accelerator.is_main_process:
                        for key, value in zip(keys, values):
                            store[key] = float(value)
        if was:
            policy.train()
        if accelerator is not None and is_fsdp:
            accelerator.wait_for_everyone()
        if accelerator is not None and not accelerator.is_main_process:
            return {}

        keys = sorted(matched)
        m = np.array([matched[k] for k in keys], dtype=np.float64)
        b = np.array([blank[k] for k in keys], dtype=np.float64)
        groups = np.array([i for i, _ in keys], dtype=np.int64)

        def side(store):
            sel = [k for k in keys if k in store]
            if len(sel) < 2:
                return None, None
            num = np.array([store[k] for k in sel])
            den = np.array([matched[k] for k in sel])
            g = np.array([i for i, _ in sel])
            return float(num.mean()), paired_bootstrap_ratio(num, den, g)

        alt_mean, alt_ratio = side(alt)
        wrong_mean, wrong_ratio = side(wrong)
        return {
            "step": step,
            "episodes": len(self.subset),
            "segments": int(len(m)),
            "seconds": round(time.time() - t0, 1),
            "pad_language": self.pad_language,
            "wrong_rule": "same_source_prefer_robot_diff_task",
            "mse_full": float(np.mean([matched_full[k] for k in keys])) if keys else None,
            "mse_full_over_matched": (float(np.mean([matched_full[k] for k in keys])) / float(m.mean()) if len(m) and m.mean() else None),
            "mse_matched": float(m.mean()) if len(m) else None,
            "mse_blank": float(b.mean()) if len(b) else None,
            "mse_alt": alt_mean,
            "mse_alternate": alt_mean,
            "mse_wrong": wrong_mean,
            "blank_over_matched": paired_bootstrap_ratio(b, m, groups) if len(m) >= 2 else None,
            "alt_over_matched": alt_ratio,
            "wrong_over_matched": wrong_ratio,
            "blank_over_match": paired_bootstrap_ratio(b, m, groups) if len(m) >= 2 else None,
            "alt_over_match": alt_ratio,
            "wrong_over_match": wrong_ratio,
            "full_over_matched": (paired_bootstrap_ratio(
                np.asarray([matched_full[k] for k in keys]), m, groups
            ) if len(m) >= 2 else None),
        }



def _full_cache_key(ds, i: int, partner: tuple[str, int], seed: int, language: bool) -> str:
    import hashlib

    rel, ep, length = ds.items[i]
    raw = f"{rel}|{int(ep)}|{int(length)}|{partner[0]}|{int(partner[1])}|{seed}|lang={int(language)}|{ds.cfg.image_size}|{ds.cfg.segment_len}|{ds.cfg.language_max_length}|{ds.cfg.cache_dir}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def query_chunk_starts(length: int, *, frame_stride: int = 0, max_frames: int = 32) -> list[int]:
    """Chunk-start indices along one query trajectory.

    ``frame_stride > 0`` places a start every N frames (formal: 50, 25, or 10).
    Each start is one full action chunk, not a single timestep.
    ``frame_stride <= 0`` keeps the legacy uniform cap of ``max_frames``
    (``max_frames <= 0`` means every frame).
    """
    length = max(1, int(length))
    stride = int(frame_stride)
    if stride > 0:
        return list(range(0, length, stride))
    cap = int(max_frames)
    if cap <= 0 or length <= cap:
        return list(range(length))
    if cap == 1:
        return [0]
    return sorted({int(round(i * (length - 1) / (cap - 1))) for i in range(cap)})


class StageBFullTrajectoryHOM:
    """Offline HOM over query chunk starts, with reusable CPU input cache.

    Formal protocol: 64 val trajectories. Starts every ``frame_stride`` frames
    (default 50, also 25 or 10). Each start is scored on the full action chunk
    (all 50 steps), not the first step alone. Language is kept only for mse_full.
    """

    def __init__(
        self,
        val_ds,
        *,
        max_episodes: int = 64,
        max_frames: int = 32,
        frame_stride: int = 50,
        seed: int = 0,
        cache_dir: str | Path,
        exclude_sources: list[str] | None = None,
        max_episode_frames: int = 0,
    ):
        self.ds = val_ds
        self.seed = int(seed)
        self.max_frames = int(max_frames)
        self.frame_stride = int(frame_stride)
        self.exclude_sources = sorted({s for s in (exclude_sources or []) if s})
        self.max_episode_frames = int(max_episode_frames or 0)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # v4 记下排除源和帧数上限。旧的 selection_v3 含坏 abc，不再复用。
        self.selection_path = self.cache_dir / "selection_v4.json"
        rng = np.random.default_rng(self.seed)
        take = min(int(max_episodes), len(val_ds))
        saved = json.loads(self.selection_path.read_text()) if self.selection_path.is_file() else None
        reuse = (
            isinstance(saved, dict)
            and saved.get("exclude_sources") == self.exclude_sources
            and int(saved.get("max_episode_frames") or 0) == self.max_episode_frames
        )
        if reuse:
            self.subset = [int(i) for i in saved["query_items"]]
            if "max_frames" in saved and self.max_frames <= 0:
                self.max_frames = int(saved["max_frames"])
            self.partners = {
                name: {int(i): (str(v[0]), int(v[1])) for i, v in rows.items()}
                for name, rows in saved["partners"].items()
            }
        else:
            self.subset = self._sample_subset(val_ds, take, rng)
            self.partners = {"full": {}, "matched": {}, "alt": {}, "wrong": {}}
        for i in ([] if reuse else self.subset):
            rel, ep, _ = val_ds.items[i]
            pool = val_ds.partners[(rel, int(ep))]
            full_ep = choose_partner(pool, int(ep), self.seed + i)
            self.partners["full"][i] = (rel, full_ep)
            self.partners["matched"][i] = (rel, full_ep)
            alt_ep = choose_partner(pool, int(ep), self.seed + i + 1)
            if alt_ep == full_ep:
                alt_ep = choose_partner(pool, int(ep), self.seed + i + 2)
            if alt_ep != full_ep:
                self.partners["alt"][i] = (rel, alt_ep)
            wrong = choose_wrong_partner(
                rel, int(ep), val_ds._pool_eps, index=self.seed + i,
                tier_overrides=getattr(val_ds.cfg, "pairing_tiers", None),
            )
            if wrong is not None:
                self.partners["wrong"][i] = wrong
        if not reuse:
            payload = {
                "query_items": self.subset,
                "max_frames": self.max_frames,
                "frame_stride": self.frame_stride,
                "exclude_sources": self.exclude_sources,
                "max_episode_frames": self.max_episode_frames,
                "partners": {
                    name: {str(i): [rel, int(ep)] for i, (rel, ep) in rows.items()}
                    for name, rows in self.partners.items()
                },
            }
            self.selection_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    def _sample_subset(self, val_ds, take: int, rng: np.random.Generator) -> list[int]:
        """Drop excluded sources, then fill the quota from the shorter remaining episodes."""
        banned = set(self.exclude_sources)

        def eligible(max_len: int) -> list[int]:
            out = []
            for i, (rel, _ep, length) in enumerate(val_ds.items):
                if rel.split("/")[0] in banned:
                    continue
                if max_len and int(length) > max_len:
                    continue
                out.append(i)
            return out

        pool = eligible(self.max_episode_frames)
        if self.max_episode_frames and len(pool) < take:
            logging.warning(
                "HOM length cap %d leaves %d episodes after excluding %s; using every remaining episode",
                self.max_episode_frames, len(pool), ",".join(self.exclude_sources) or "-",
            )
            pool = eligible(0)
        if len(pool) < take:
            raise RuntimeError(
                f"formal HOM needs {take} episodes after excluding {self.exclude_sources}, found {len(pool)}"
            )
        return sorted(int(i) for i in rng.choice(pool, size=take, replace=False))

    def _episode_frames(self, length: int) -> list[int]:
        """Chunk starts: every frame_stride frames, or the legacy uniform cap."""
        return query_chunk_starts(length, frame_stride=self.frame_stride, max_frames=self.max_frames)

    def apply_shard(self, shard_id: int, num_shards: int) -> None:
        """Split episodes across GPUs by frame count so the cards finish together."""
        shard_id = int(shard_id)
        num_shards = max(1, int(num_shards))
        if not (0 <= shard_id < num_shards):
            raise ValueError(f"shard_id={shard_id} out of range for num_shards={num_shards}")
        full = list(self.subset)
        if num_shards == 1:
            self.subset = full
            return
        loads = [0] * num_shards
        buckets: list[list[int]] = [[] for _ in range(num_shards)]
        stride = max(1, int(self.frame_stride) if int(self.frame_stride) > 0 else 50)
        order = sorted(full, key=lambda i: -int(self.ds.items[i][2]))
        for i in order:
            dest = min(range(num_shards), key=lambda k: (loads[k], k))
            buckets[dest].append(i)
            loads[dest] += max(1, int(self.ds.items[i][2]) // stride)
        self.subset = buckets[shard_id]
        logging.info(
            "Stage B full-trajectory HOM shard %d/%d: %d/%d episodes, ~%d chunk starts",
            shard_id, num_shards, len(self.subset), len(full), loads[shard_id],
        )

    def _frame_batch(self, i: int, partner: tuple[str, int], frames: list[int], *, language: bool) -> dict:
        """Load or create per-frame CPU tensors reusable across conditions/checkpoints."""
        key = _full_cache_key(self.ds, i, partner, self.seed, language)
        episode_dir = self.cache_dir / key
        episode_dir.mkdir(parents=True, exist_ok=True)
        items = []
        kept: list[int] = []
        for frame in frames:
            path = episode_dir / f"frame_{int(frame):08d}.pt"
            if not path.is_file():
                try:
                    item = self.ds.assemble(
                        i, partner[1], [int(frame)], demo_rel=partner[0],
                        mask_text=False, pad_language=not language,
                    )
                except Exception as exc:
                    # A few cleaned videos miss every camera at one timestamp.
                    # Drop that chunk start instead of aborting the shard.
                    logging.warning("HOM skip undecodable frame item=%s frame=%s: %s", i, frame, exc)
                    continue
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                torch.save(item, tmp)
                tmp.replace(path)
            items.append(torch.load(path, map_location="cpu", weights_only=True))
            kept.append(int(frame))
        if not items:
            return None
        return collate_bpv5(items), kept

    @torch.inference_mode()
    def __call__(self, policy, *, step: int | None = None, batch_size: int = 1) -> dict:
        import time

        t0 = time.time()
        was = policy.training
        policy.eval()
        per_condition: dict[str, dict[int, float]] = {k: {} for k in ("full", "matched", "blank", "alt", "wrong")}
        frames_count: dict[str, int] = {k: 0 for k in per_condition}
        action_dim = int(policy.config.max_action_dim)
        chunk = int(policy.config.chunk_size)
        for condition in per_condition:
            idxs = [i for i in self.subset if condition not in {"alt", "wrong"} or i in self.partners[condition]]
            for i in idxs:
                partner = self.partners["full" if condition in {"blank", "matched"} else condition][i]
                length = int(self.ds.items[i][2])
                all_frames = self._episode_frames(length)
                frame_errors: list[float] = []
                for lo in range(0, len(all_frames), max(1, int(batch_size))):
                    frames = all_frames[lo : lo + max(1, int(batch_size))]
                    language = condition == "full"
                    loaded = self._frame_batch(i, partner, frames, language=language)
                    if loaded is None:
                        continue
                    batch, frames = loaded
                    batch = to_device(batch)
                    noise = torch.stack([
                        torch.randn((chunk, action_dim), generator=torch.Generator().manual_seed(
                            self.seed * 1_000_003 + i * 100_003 + f
                        )) for f in frames
                    ]).to(device="cuda")
                    blank_flag = torch.ones(len(frames), dtype=torch.bool, device=noise.device) if condition == "blank" else None
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = policy.model.sample_segments(batch, noise=noise, blank_demo=blank_flag).float()
                    # Full chunk: every one of the H predicted steps, not step 0 alone.
                    target = batch[ACTION].reshape(len(frames), chunk, -1)
                    step_ok = batch[ACTION_VALID_MASK].reshape(len(frames), chunk).bool()
                    dim_mask = batch["action.dim_mask"]
                    if dim_mask.ndim == 3:
                        dim_mask = dim_mask.reshape(len(frames), -1)
                    if pred.shape[0] != target.shape[0] or pred.shape[1] != target.shape[1]:
                        raise RuntimeError(
                            f"chunk MSE shape pred={tuple(pred.shape)} target={tuple(target.shape)}"
                        )
                    per_chunk = masked_error_dims(pred, target, step_ok, dim_mask)
                    frame_errors.extend(float(x) for x in per_chunk.cpu())
                per_condition[condition][i] = float(np.mean(frame_errors)) if frame_errors else float("nan")
                frames_count[condition] += len(frame_errors)
        if was:
            policy.train()
        result = {
            "step": step, "episodes": len(self.subset), "segments": frames_count["full"], "seed": self.seed,
            "cache_dir": str(self.cache_dir), "seconds": round(time.time() - t0, 1),
            "query_items": self.subset,
            "demo_items": {k: {str(i): [v[0], int(v[1])] for i, v in values.items()} for k, values in self.partners.items()},
            "language": "full only for mse_full; dropped otherwise",
            "mse_scope": "full_chunk",
            "chunk_size": chunk,
            "frame_stride": int(self.frame_stride),
            "granularity": (
                f"stride_{int(self.frame_stride)}_full_chunk"
                if int(self.frame_stride) > 0
                else ("uniform_query_frames_full_chunk" if self.max_frames > 0 else "all_query_frames_full_chunk")
            ),
            "max_frames": self.max_frames,
            "frame_counts": frames_count,
            "mse_full": float(np.nanmean(list(per_condition["full"].values()))),
            "mse_blank": float(np.nanmean(list(per_condition["blank"].values()))),
            "mse_alt": float(np.nanmean(list(per_condition["alt"].values()))) if per_condition["alt"] else None,
            "mse_wrong": float(np.nanmean(list(per_condition["wrong"].values()))) if per_condition["wrong"] else None,
            "mse_full_ci95": bootstrap_mean(np.asarray(list(per_condition["full"].values()), dtype=np.float64)),
        }
        result["mse_matched"] = float(np.nanmean(list(per_condition["matched"].values())))
        result["mse_alternate"] = result["mse_alt"]
        for condition in ("blank", "alt", "wrong"):
            common = [i for i in per_condition["matched"] if i in per_condition[condition]]
            if len(common) >= 2:
                num = np.asarray([per_condition[condition][i] for i in common], dtype=np.float64)
                den = np.asarray([per_condition["matched"][i] for i in common], dtype=np.float64)
                ratio = paired_bootstrap_ratio(num, den, np.asarray(common))
                result[f"{condition}_over_matched"] = ratio
                result[f"mse_{condition}_ci95"] = bootstrap_mean(num)
                result[f"{condition}_over_match"] = ratio
            else:
                result[f"{condition}_over_match"] = None
                result[f"{condition}_over_matched"] = None
        result["full_over_matched"] = paired_bootstrap_ratio(
            np.asarray([per_condition["full"][i] for i in self.subset], dtype=np.float64),
            np.asarray([per_condition["matched"][i] for i in self.subset], dtype=np.float64),
            np.asarray(self.subset),
        ) if len(self.subset) >= 2 else None
        result["alt_over_match"] = result.get("alt_over_matched")
        result["wrong_over_match"] = result.get("wrong_over_matched")
        result["blank_over_match"] = result.get("blank_over_matched")
        return result

def main() -> None:
    """Offline Stage B HOM. Example:

    python -m lerobot.policies.BPV5StageB.heldout_monitor \\
      --run .../pb3/2026-11-20_10-00 --steps 10000 --pad_language \\
      --out_name heldout_monitor_nolang.jsonl
    """
    # Import configs so DatasetConfig / PreTrainedConfig registries include Stage B v2.
    import lerobot.policies.BPV5StageB.configuration_bpv5stageb  # noqa: F401
    import lerobot.policies.BPV5StageB.configuration_bpv5stageb_v2  # noqa: F401
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.BPV5StageB.dataset import make_bpv5_stageb_dataset
    from lerobot.policies.factory import get_policy_class

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training run dir with checkpoints/<step>/pretrained_model")
    ap.add_argument("--max_episodes", type=int, default=64, help="formal offline default: 64 trajectories")
    ap.add_argument("--max_frames", type=int, default=32, help="legacy uniform cap, used only when --frame_stride 0; <=0 means every frame")
    ap.add_argument(
        "--frame_stride",
        type=int,
        default=50,
        help="chunk starts every N frames (formal: 50, 25, or 10). Each start is scored on the full action chunk. 0 = legacy uniform max_frames",
    )
    ap.add_argument("--out_name", default="heldout_monitor_nolang.jsonl")
    ap.add_argument("--steps", default="", help="comma-separated steps (default: every saved step)")
    ap.add_argument("--pad_language", action="store_true", help="zero demo+current text attention")
    ap.add_argument("--keep_language", action="store_true", help="full task text (legacy HOM)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--full_trajectory", action="store_true", help="offline HOM: stride chunk starts, full-chunk MSE")
    ap.add_argument("--cache_dir", default="", help="reusable preprocessed frame cache for full-trajectory mode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=1, help="number of query frames per inference batch")
    ap.add_argument("--shard_id", type=int, default=0, help="worker shard id for multi-GPU episode split")
    ap.add_argument("--num_shards", type=int, default=1, help="total worker shards / GPUs")
    ap.add_argument("--exclude-sources", default="", help="comma-separated sources left out of formal HOM; the quota is refilled from the other sources")
    ap.add_argument("--max-episode-frames", type=int, default=0, help="skip val episodes longer than this when sampling; 0 keeps every eligible episode")
    args = ap.parse_args()
    if args.pad_language and args.keep_language:
        raise SystemExit("pass only one of --pad_language / --keep_language")
    pad = bool(args.pad_language) or not bool(args.keep_language)
    # default: pad_language=True for offline identity probe unless --keep_language
    if not args.pad_language and not args.keep_language:
        pad = True

    run = Path(args.run)
    if args.steps:
        wanted = {int(s) for s in args.steps.split(",")}
        ckpts = [run / "checkpoints" / f"{step:06d}" / "pretrained_model" for step in sorted(wanted)]
        ckpts = [p for p in ckpts if p.is_dir()]
    else:
        ckpts = sorted(
            (p for p in (run / "checkpoints").glob("*/pretrained_model") if p.parent.name.isdigit()),
            key=lambda p: int(p.parent.name),
        )
    if not ckpts:
        raise SystemExit(f"no requested checkpoints under {run}")

    # Register policy/dataset configs used by TrainPipelineConfig.from_pretrained.
    import lerobot.policies.BPV5EX.configuration_bpv5ex  # noqa: F401
    import lerobot.policies.BPV5StageB.configuration_bpv5stageb  # noqa: F401
    import lerobot.policies.BPV5StageB.configuration_bpv5stageb_v2  # noqa: F401

    cfg = TrainPipelineConfig.from_pretrained(str(ckpts[-1] / "train_config.json"))
    cfg.dataset.heldout_monitor = True
    cfg.dataset.heldout_monitor_max_episodes = args.max_episodes
    cfg.dataset.heldout_monitor_alternate = True
    cfg.dataset.heldout_monitor_wrong = True
    # Offline HOM only needs partner lookup; shared buckets avoid the list-materialization blowup.
    if getattr(cfg.dataset, "pairing_storage", None) != "shared_bucket":
        logging.info("offline HOM: forcing dataset.pairing_storage=shared_bucket (was %s)", getattr(cfg.dataset, "pairing_storage", None))
        cfg.dataset.pairing_storage = "shared_bucket"
    if hasattr(cfg.dataset, "init_timing"):
        cfg.dataset.init_timing = True
    # Formal offline HOM only evaluates val holdouts. Build that split directly so we
    # do not pay full-train pairing cost (especially BPV5EX L1 over hundreds of k items).
    cfg.dataset.split = "val"
    if hasattr(cfg.dataset, "dist_loading"):
        cfg.dataset.dist_loading = False
    if hasattr(cfg.dataset, "segment_mode"):
        cfg.dataset.segment_mode = "fixed"
    policy_type = str(getattr(cfg.policy, "type", "") or "")
    dataset_type = str(getattr(cfg.dataset, "type", "") or "")
    logging.info(
        "building offline HOM dataset (policy=%s dataset=%s split=val max_episodes=%s full_trajectory=%s)",
        policy_type,
        dataset_type,
        args.max_episodes,
        args.full_trajectory,
    )
    if policy_type == "bpv5ex" or dataset_type == "bpv5ex":
        from lerobot.policies.BPV5EX.dataset import make_bpv5ex_dataset

        val_ds, _ = make_bpv5ex_dataset(cfg)
    else:
        val_ds, _ = make_bpv5_stageb_dataset(cfg)
    logging.info("dataset ready: val=%d items", len(val_ds))
    if args.full_trajectory:
        cache_dir = args.cache_dir or str(run / "hom_full_frame_cache" / f"seed_{args.seed}")
        monitor = StageBFullTrajectoryHOM(
            val_ds,
            max_episodes=args.max_episodes,
            max_frames=args.max_frames,
            frame_stride=args.frame_stride,
            seed=args.seed,
            cache_dir=cache_dir,
            exclude_sources=[s for s in args.exclude_sources.split(",") if s],
            max_episode_frames=args.max_episode_frames,
        )
        if int(args.num_shards) > 1:
            monitor.apply_shard(args.shard_id, args.num_shards)
    else:
        monitor = StageBHeldoutMonitor(val_ds, pad_language=True)

    if args.full_trajectory and args.out_name == "heldout_monitor_nolang.jsonl":
        args.out_name = "heldout_monitor_full_trajectory.jsonl"
    if args.full_trajectory and int(args.num_shards) > 1:
        stem = Path(args.out_name).stem
        args.out_name = f"{stem}.shard{args.shard_id:02d}of{args.num_shards:02d}.jsonl"
    out = run / args.out_name
    if args.overwrite and out.is_file():
        out.unlink()
    history = [json.loads(line) for line in out.read_text().splitlines()] if out.is_file() else []
    with out.open("a", encoding="utf-8") as f:
        for ck in ckpts:
            step = int(ck.parent.name)
            policy_cls = get_policy_class(cfg.policy.type)
            policy = policy_cls.from_pretrained(str(ck), config=cfg.policy).cuda().eval()
            if args.full_trajectory:
                m = monitor(policy, step=step, batch_size=args.batch_size)
            else:
                m = monitor(policy, None, step)
            if not args.full_trajectory:
                decay = int(getattr(cfg.policy, "scheduler_decay_steps", 0) or 0)
                m["advice"] = trend_advice(history, m, lr_at_floor=bool(decay and step >= decay))
            m["source"] = "offline_full_trajectory" if args.full_trajectory else "offline_sync_style"
            m["pad_language"] = True
            if args.full_trajectory:
                m["shard_id"] = int(args.shard_id)
                m["num_shards"] = int(args.num_shards)
                m["batch_size"] = int(args.batch_size)
                m["max_frames"] = int(args.max_frames)
                m["frame_stride"] = int(args.frame_stride)
            history.append(m)
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
            write_g9_json(run, m, step, ckpt=str(ck.resolve()))
            if args.full_trajectory:
                print(step, f"mse_full={m['mse_full']:.5f}",
                      *(f"{k}/matched={m[k]['ratio']:.4f}" for k in ("blank_over_matched", "alt_over_matched", "wrong_over_matched") if m.get(k)),
                      f"scope={m.get('mse_scope')} stride={m.get('frame_stride')} chunk={m.get('chunk_size')}",
                      f"episodes={m['episodes']} chunks={m['frame_counts']}", flush=True)
            else:
                print(step, log_line(m), "pad_language=True", flush=True)
            del policy
            torch.cuda.empty_cache()
    print(out)


__all__ = ["StageBHeldoutMonitor", "StageBFullTrajectoryHOM", "log_line", "trend_advice", "write_g9_json", "main"]


if __name__ == "__main__":
    main()
