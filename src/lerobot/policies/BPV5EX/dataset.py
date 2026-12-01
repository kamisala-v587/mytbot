"""BPV5EX samples: P5 demonstration cache, online current frames, native 32-D actions.

The user prefix does not contain an instruction. The bucket sentence is only the
query-slot label. Pairing stays the Stage B map; the train config sets every
source to L1.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from lerobot.policies.BPV5EX.action32 import WIDTH, spec_for
from lerobot.policies.BPV5EX.configuration_bpv5ex import BPV5EXDatasetConfig
from lerobot.policies.BPV5QFormer import data80d as D
from lerobot.policies.BPV5QFormer.dataset import collate_bpv5
from lerobot.policies.BPV5StageB.dataset import BPV5StageBDataset
from lerobot.policies.q35.transform_q35 import ACTION_VALID_MASK
from lerobot.utils.constants import ACTION, OBS_STATE

ACTION_DIM_MASK = "action.dim_mask"


def column_2d(column: pa.ChunkedArray, dim: int) -> np.ndarray:
    array = column.combine_chunks()
    if pa.types.is_fixed_size_list(array.type) and int(array.type.list_size) == dim:
        values = np.asarray(array.values.to_numpy(zero_copy_only=False), dtype=np.float32)
        return values.reshape(-1, dim)
    rows = array.to_pylist()
    out = np.empty((len(rows), dim), dtype=np.float32)
    for i, value in enumerate(rows):
        flat = np.asarray(value, dtype=np.float32).reshape(-1)
        if flat.size != dim:
            raise ValueError(f"field width {flat.size} != {dim}")
        out[i] = flat
    return out


class Action32Reader:
    """Packed native joints and gripper. Keeps two parquet files in memory."""

    def __init__(self) -> None:
        self._files: dict[Path, tuple] = {}
        self._spec: dict[str, object] = {}

    def spec(self, rel: str):
        if rel not in self._spec:
            robot = str(D.info(rel).get("robot_type") or "")
            self._spec[rel] = spec_for(rel.split("/", 1)[0], robot)
        return self._spec[rel]

    def _load(self, path: Path, spec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if path not in self._files:
            if len(self._files) >= 2:
                self._files.pop(next(iter(self._files)))
            columns = ["index", *(field.key for field in spec.action), *(field.key for field in spec.state)]
            table = pq.read_table(path, columns=columns)
            index = table.column("index").to_numpy()
            self._files[path] = (index, self._pack(table, spec.action), self._pack(table, spec.state))
        return self._files[path]

    @staticmethod
    def _pack(table: pa.Table, fields) -> np.ndarray:
        parts = [column_2d(table.column(field.key), field.dim) for field in fields]
        filled = np.concatenate(parts, axis=1)
        out = np.zeros((len(filled), WIDTH), dtype=np.float32)
        out[:, : filled.shape[1]] = filled
        return out

    def episode(self, rel: str, ep: dict) -> tuple[np.ndarray, np.ndarray]:
        spec = self.spec(rel)
        files = D.data_files(rel)
        pos = files.index(D.data_path(rel, *ep["data"]))
        states, actions, need = [], [], ep["from"]
        while need < ep["to"]:
            if pos >= len(files):
                raise ValueError(f"{rel}: rows {need}..{ep['to']} missing")
            index, action, state = self._load(files[pos], spec)
            lo = int(np.searchsorted(index, need))
            hi = int(np.searchsorted(index, ep["to"]))
            if lo >= len(index) or index[lo] != need or (hi - lo) != int(index[hi - 1] - need + 1):
                raise ValueError(f"{rel}: rows {need}..{ep['to']} not contiguous in {files[pos].name}")
            actions.append(action[lo:hi])
            states.append(state[lo:hi])
            need += hi - lo
            pos += 1
        return np.concatenate(states), np.concatenate(actions)


class Action32Norm:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.index = json.loads((self.root / "stats_index.json").read_text())
        self._cache: dict[str, tuple] = {}

    def for_leaf(self, rel: str):
        if rel not in self._cache:
            if rel not in self.index:
                raise KeyError(f"{rel} is not in {self.root / 'stats_index.json'}")
            stats = json.loads((self.root / self.index[rel]).read_text())
            meta = stats["metadata"]
            floor = float(meta["std_eps"])
            self._cache[rel] = (
                np.asarray(stats["action"]["mean"], dtype=np.float32),
                np.maximum(np.asarray(stats["action"]["std"], dtype=np.float32), floor),
                np.asarray(stats["state"]["mean"], dtype=np.float32),
                np.maximum(np.asarray(stats["state"]["std"], dtype=np.float32), floor),
                np.asarray(meta["delta_mask"], dtype=np.float32) > 0.5,
                np.asarray(meta["action_mask"], dtype=np.float32) > 0.5,
            )
        return self._cache[rel]


def action_chunk(
    state: np.ndarray,
    action: np.ndarray,
    starts: list[int],
    horizon: int,
    delta: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    state_mean: np.ndarray,
    state_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    length = int(action.shape[0])
    actions, valids, states = [], [], []
    for start in starts:
        start = min(int(start), max(0, length - 1))
        base = np.where(delta, state[start], 0.0).astype(np.float32)
        out = np.zeros((horizon, WIDTH), dtype=np.float32)
        step_valid = np.zeros(horizon, dtype=bool)
        last = np.zeros(WIDTH, dtype=np.float32)
        for k in range(horizon):
            t = start + k
            if t >= length:
                out[k] = last
            else:
                last = (action[t] - base).astype(np.float32)
                out[k] = last
                step_valid[k] = True
        actions.append((out - action_mean) / action_std)
        valids.append(step_valid)
        states.append(((state[start] - state_mean) / state_std).astype(np.float32))
    return np.stack(actions), np.stack(valids), np.stack(states)


class BPV5EXDataset(BPV5StageBDataset):
    cfg: BPV5EXDatasetConfig

    def _apply_split(self, by_repo: dict) -> None:
        from lerobot.policies.BPV5StageB.pairing import build_partner_map

        min_n = int(self.cfg.min_repo_episodes)
        by_repo = {rel: rows for rel, rows in by_repo.items() if len(rows) >= min_n}
        self._pool_eps = {rel: [int(ep) for _, ep, _ in rows] for rel, rows in by_repo.items()}
        super(BPV5StageBDataset, self)._apply_split(by_repo)
        if self._restore_val_items_cache():
            return
        partners, stats = build_partner_map(
            self.items,
            self._pool_eps,
            min_bucket=int(self.cfg.pairing_min_bucket),
            tier_overrides=self.cfg.pairing_tiers,
            storage=getattr(self.cfg, "pairing_storage", "list"),
            timing=getattr(self.cfg, "init_timing", False),
            l1_fallback=False,
        )
        before = len(self.items)
        self.items = [(rel, ep, length) for rel, ep, length in self.items if (rel, int(ep)) in partners]
        self.partners = partners
        self.num_episodes = len(self.items)
        self.num_frames = sum(length for _, _, length in self.items)
        self._split_eps = {}
        for rel, ep, _ in self.items:
            self._split_eps.setdefault(rel, []).append(int(ep))
        if not self.items:
            raise RuntimeError(
                "bpv5ex empty after L1 pairing "
                f"(before={before}, kept={stats['kept']}, dropped={stats['dropped']})"
            )
        logging.info(
            "bpv5ex split=%s L1: %d→%d items (kept=%d dropped=%d)",
            self.cfg.split,
            before,
            len(self.items),
            stats["kept"],
            stats["dropped"],
        )
        self._write_val_items_cache()

    def _val_items_cache_path(self) -> Path | None:
        raw = os.environ.get("BPV5EX_VAL_ITEMS_CACHE", "").strip()
        return Path(raw) if raw else None

    def _val_items_cache_meta(self) -> dict:
        tiers = getattr(self.cfg, "pairing_tiers", None) or {}
        return {
            "version": 1,
            "split": str(self.cfg.split),
            "min_repo_episodes": int(self.cfg.min_repo_episodes),
            "min_bucket": int(self.cfg.pairing_min_bucket),
            "tiers": {str(k): str(v) for k, v in sorted(tiers.items())},
            "l1_fallback": False,
        }

    def _restore_val_items_cache(self) -> bool:
        path = self._val_items_cache_path()
        if path is None or not path.is_file():
            return False
        saved = json.loads(path.read_text(encoding="utf-8"))
        meta = self._val_items_cache_meta()
        if any(saved.get(key) != value for key, value in meta.items()):
            logging.warning("bpv5ex val items cache ignored (meta mismatch): %s", path)
            return False
        self.items = [(str(rel), int(ep), int(length)) for rel, ep, length in saved["items"]]
        self.partners = {}
        self.num_episodes = len(self.items)
        self.num_frames = sum(length for _, _, length in self.items)
        self._split_eps = {}
        for rel, ep, _ in self.items:
            self._split_eps.setdefault(rel, []).append(int(ep))
        logging.info("bpv5ex val items cache hit: %s (%d items)", path, len(self.items))
        return True

    def _write_val_items_cache(self) -> None:
        path = self._val_items_cache_path()
        if path is None:
            return
        payload = self._val_items_cache_meta()
        payload["items"] = [[rel, int(ep), int(length)] for rel, ep, length in self.items]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        logging.info("bpv5ex val items cache written: %s (%d items)", path, len(self.items))

    def __init__(self, cfg: BPV5EXDatasetConfig, chunk_size: int) -> None:
        super().__init__(cfg, chunk_size)
        self.collate_fn = collate_bpv5
        self._frames32 = Action32Reader()
        self._norm32 = Action32Norm(cfg.action32_stats_root)

    def tokens(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        if text not in self._text_cache:
            if self._tokenizer is None:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.cfg.qwen3_5_processor_path)
            out = self._tokenizer(
                text,
                add_special_tokens=False,
                max_length=int(self.cfg.language_max_length),
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            self._text_cache[text] = (out["input_ids"][0].long(), out["attention_mask"][0].bool())
        return self._text_cache[text]

    def assemble(
        self,
        query_i: int,
        demo_ep: int,
        starts: list[int],
        *,
        demo_rel: str | None = None,
        mask_text: bool = True,
        pad_language: bool = False,
    ) -> dict:
        del mask_text, pad_language
        rel, ep, _ = self.items[query_i]
        ep_meta = D.episodes(rel)[int(ep)]
        state, action = self._frames32.episode(rel, ep_meta)
        a_mean, a_std, s_mean, s_std, delta, action_mask = self._norm32.for_leaf(rel)
        actions, valids, states = action_chunk(
            state,
            action,
            starts,
            self.chunk_size,
            delta,
            a_mean,
            a_std,
            s_mean,
            s_std,
        )
        demo_rel = demo_rel or rel
        demo = self._demo_episode(demo_rel, int(demo_ep))
        label_ids, label_attn = self.tokens(D.task_text(demo_rel, int(demo_ep)))
        s = len(starts)
        return {
            **demo,
            ACTION: torch.from_numpy(actions),
            ACTION_VALID_MASK: torch.from_numpy(valids),
            ACTION_DIM_MASK: torch.from_numpy(action_mask.copy()),
            OBS_STATE: torch.from_numpy(states),
            "query_label.input_ids": label_ids[None].expand(s, -1).clone(),
            "query_label.attention_mask": label_attn[None].expand(s, -1).clone(),
            "demo.episode": torch.tensor(int(demo_ep), dtype=torch.long),
            "demo.repo": demo_rel,
            "query.episode": torch.tensor(int(ep), dtype=torch.long),
            "query.repo": rel,
            "query.robot": str(D.info(rel).get("robot_type") or rel.split("/")[0]),
            **self.current_images(rel, int(ep), [int(frame) for frame in starts]),
        }


def make_bpv5ex_dataset(train_cfg) -> tuple[BPV5EXDataset, dict]:
    cfg = train_cfg.dataset
    for key in ("num_slots", "spatial_tokens"):
        if int(getattr(cfg, key)) != int(getattr(train_cfg.policy, key)):
            raise ValueError(f"dataset.{key} != policy.{key}")
    if int(train_cfg.policy.max_action_dim) != WIDTH or int(train_cfg.policy.max_state_dim) != WIDTH:
        raise ValueError("BPV5EX policy width is 32")
    ds = BPV5EXDataset(cfg, chunk_size=int(train_cfg.policy.chunk_size))
    return ds, ds.stats
