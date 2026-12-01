#!/usr/bin/env python3
"""Merge Stage B / BPV5EX formal HOM shard jsonl into one episode-weighted file."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


RATIO_KEYS = ("blank_over_matched", "alt_over_matched", "wrong_over_matched", "full_over_matched")
MSE_KEYS = ("mse_full", "mse_matched", "mse_blank", "mse_alternate", "mse_alt", "mse_wrong")


def _as_float(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, dict):
        if value.get("ratio") is None:
            return None
        return float(value["ratio"])
    return float(value)


def merge_step(rows: list[dict]) -> dict:
    episodes = [int(r.get("episodes") or 0) for r in rows]
    total_ep = sum(episodes) or len(rows)
    out = {
        "step": rows[0]["step"],
        "episodes": total_ep,
        "shards": len(rows),
        "source": "offline_full_trajectory_merged",
        "seed": rows[0].get("seed"),
        "max_frames": rows[0].get("max_frames"),
        "frame_stride": rows[0].get("frame_stride"),
        "chunk_size": rows[0].get("chunk_size"),
        "mse_scope": rows[0].get("mse_scope"),
        "granularity": rows[0].get("granularity"),
    }
    for key in MSE_KEYS:
        vals = []
        weights = []
        for row, ep in zip(rows, episodes, strict=False):
            val = _as_float(row.get(key))
            if val is None:
                continue
            vals.append(val)
            weights.append(max(ep, 1))
        if vals:
            out[key] = sum(v * w for v, w in zip(vals, weights, strict=False)) / sum(weights)
        else:
            out[key] = None
    for key in RATIO_KEYS:
        ratios = []
        weights = []
        for row, ep in zip(rows, episodes, strict=False):
            val = _as_float(row.get(key))
            if val is None:
                continue
            ratios.append(val)
            weights.append(max(ep, 1))
        if not ratios:
            out[key] = None
            out[f"{key}_ci_env"] = None
            continue
        out[key] = sum(v * w for v, w in zip(ratios, weights, strict=False)) / sum(weights)
        out[f"{key}_ci_env"] = [min(ratios), max(ratios)]
    out["seconds"] = round(sum(float(r.get("seconds") or 0.0) for r in rows), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stem", default="heldout_monitor_formal_v1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    shards = sorted(run.glob(f"{args.stem}.shard*of*.jsonl"))
    if not shards:
        raise SystemExit(f"no shards matched {args.stem}.shard*of*.jsonl under {run}")
    by_step: dict[int, list[dict]] = defaultdict(list)
    for path in shards:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            by_step[int(row["step"])].append(row)
    out_path = Path(args.out) if args.out else run / f"{args.stem}.merged.jsonl"
    rows = [merge_step(by_step[step]) for step in sorted(by_step)]
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(out_path)
    for row in rows:
        print(
            row["step"],
            f"mse_full={row.get('mse_full')}",
            f"blank={row.get('blank_over_matched')}",
            f"wrong={row.get('wrong_over_matched')}",
            f"shards={row.get('shards')}",
        )


if __name__ == "__main__":
    main()
