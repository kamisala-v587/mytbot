#!/usr/bin/env python3
"""32-D norm stats for BPV5EX.

One stats file per (source, robot_type). Values are the packed joint/gripper
layout from ``lerobot.policies.BPV5EX.action32``.

Action targets use non-overlapping chunks of 50:
  joints, and AgiBot waist/head: action[t+k] - state[t]
  gripper / effector: action[t+k]
  MolmoAct: the stored 7-D is already an end-effector delta, so it is not
  subtracted again.

State stats are the raw packed state at every frame. Padding dims stay zero
and are masked off. Consumers should divide by max(std, 1e-2).

Example:
  python tools/bpv5/compute_action32_norm_stats.py \\
    --root /vla/workspace/cache/bpv5_cleaned_root \\
    --output-dir norm_stats_bpv5_pt/bpv5ex_action32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
sys.path[:0] = [str(TOOLS), str(REPO / "src")]

from lerobot.policies.BPV5EX.action32 import WIDTH, ActionSpec, spec_for  # noqa: E402
from norm_stats.core import RunningStats  # noqa: E402

SOURCES = ("interndata", "agibot", "droid", "molmoact")
CHUNK = 50
STD_EPS = 1e-2


def delta_and_abs(spec: ActionSpec) -> tuple[list[int], list[int]]:
    """Indices inside the packed vector. MolmoAct is stored as a delta already."""
    delta: list[int] = []
    absolute: list[int] = []
    cursor = 0
    for field in spec.action:
        dims = list(range(cursor, cursor + field.dim))
        cursor += field.dim
        if spec.source == "molmoact" or "gripper" in field.key or "effector" in field.key:
            absolute.extend(dims)
        else:
            delta.extend(dims)
    return delta, absolute


def discover_leaves(root: Path, sources: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for source in sources:
        src = root / source
        if not src.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(src, followlinks=True):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            if "info.json" in filenames and Path(dirpath).name == "meta":
                leaf = str(Path(dirpath).parent.relative_to(root))
                out.append(leaf)
                dirnames.clear()
    return sorted(out)


def list_parquets(repo: Path) -> list[Path]:
    data = repo / "data"
    if not data.is_dir():
        return []
    files: list[Path] = []
    for dirpath, _, filenames in os.walk(data, followlinks=True):
        for name in filenames:
            if name.endswith(".parquet"):
                files.append(Path(dirpath) / name)
    return sorted(files)


def column_2d(column: pa.ChunkedArray, dim: int) -> np.ndarray:
    array = column.combine_chunks()
    if pa.types.is_fixed_size_list(array.type) and int(array.type.list_size) == dim:
        values = np.asarray(array.values.to_numpy(zero_copy_only=False), dtype=np.float64)
        return values.reshape(-1, dim)
    rows = array.to_pylist()
    out = np.empty((len(rows), dim), dtype=np.float64)
    for i, value in enumerate(rows):
        flat = np.asarray(value, dtype=np.float64).reshape(-1)
        if flat.size != dim:
            raise ValueError(f"field width {flat.size} != {dim}")
        out[i] = flat
    return out


def load_packed(table: pa.Table, keys: tuple[str, ...], dims: tuple[int, ...]) -> np.ndarray:
    parts = [column_2d(table.column(key), dim) for key, dim in zip(keys, dims, strict=True)]
    return np.concatenate(parts, axis=1)


def window_targets(
    action: np.ndarray,
    state: np.ndarray,
    *,
    delta_idx: list[int],
    chunk: int,
    stride: int,
) -> np.ndarray:
    length = len(action)
    if length < chunk:
        return np.zeros((0, action.shape[1]), dtype=np.float64)
    if stride == chunk:
        usable = (length // chunk) * chunk
        windows = action[:usable].reshape(-1, chunk, action.shape[1]).copy()
        base = state[:usable:chunk]
    else:
        starts = np.arange(0, length - chunk + 1, stride, dtype=np.int64)
        windows = np.stack([action[t : t + chunk] for t in starts], axis=0)
        base = state[starts]
    if delta_idx:
        windows[:, :, delta_idx] -= base[:, None, delta_idx]
    return windows.reshape(-1, action.shape[1])


def _payload(stats: RunningStats, width: int) -> dict[str, Any]:
    mean = np.zeros(width, dtype=np.float64)
    mean_sq = np.zeros(width, dtype=np.float64)
    vmin = np.zeros(width, dtype=np.float64)
    vmax = np.zeros(width, dtype=np.float64)
    if stats.count:
        filled = stats.mean.shape[0]
        mean[:filled] = stats.mean
        mean_sq[:filled] = stats.mean_sq
        vmin[:filled] = stats.min
        vmax[:filled] = stats.max
    return {
        "count": int(stats.count),
        "filled": int(stats.mean.shape[0]) if stats.count else 0,
        "mean": mean.tolist(),
        "mean_sq": mean_sq.tolist(),
        "min": vmin.tolist(),
        "max": vmax.tolist(),
    }


def _compute(
    path: Path,
    robot: str,
    *,
    source: str,
    chunk: int,
    stride: int,
    max_episodes: int | None,
) -> dict[str, Any]:
    spec = spec_for(source, robot)
    delta_idx, abs_idx = delta_and_abs(spec)
    action_keys = tuple(field.key for field in spec.action)
    state_keys = tuple(field.key for field in spec.state)
    action_dims = tuple(field.dim for field in spec.action)
    state_dims = tuple(field.dim for field in spec.state)
    action_stats = RunningStats()
    state_stats = RunningStats()
    files = list_parquets(path)
    if not files:
        raise FileNotFoundError(f"no parquet under {path}/data")

    pending_ep: int | None = None
    pending_a: list[np.ndarray] = []
    pending_s: list[np.ndarray] = []
    n_ep = 0
    n_frames = 0
    n_win = 0
    columns = ["episode_index", *action_keys, *state_keys]

    def flush() -> None:
        nonlocal n_ep, n_win, pending_ep, pending_a, pending_s
        if pending_ep is None or not pending_a:
            pending_ep, pending_a, pending_s = None, [], []
            return
        action = np.concatenate(pending_a, axis=0)
        state = np.concatenate(pending_s, axis=0)
        state_stats.update(state)
        target = window_targets(action, state, delta_idx=delta_idx, chunk=chunk, stride=stride)
        if len(target):
            action_stats.update(target)
            n_win += len(target) // chunk
        n_ep += 1
        pending_ep, pending_a, pending_s = None, [], []

    for file in files:
        if max_episodes is not None and n_ep >= max_episodes:
            break
        table = pq.read_table(file, columns=columns)
        episode = np.asarray(table.column("episode_index").to_numpy(), dtype=np.int64)
        if len(episode) == 0:
            continue
        action = load_packed(table, action_keys, action_dims)
        state = load_packed(table, state_keys, state_dims)
        n_frames += int(len(episode))
        cuts = np.flatnonzero(episode[1:] != episode[:-1]) + 1
        bounds = np.concatenate(([0], cuts, [len(episode)]))
        for lo, hi in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
            ep = int(episode[lo])
            a_seg, s_seg = action[lo:hi], state[lo:hi]
            if pending_ep is None:
                pending_ep, pending_a, pending_s = ep, [a_seg], [s_seg]
                continue
            if ep == pending_ep:
                pending_a.append(a_seg)
                pending_s.append(s_seg)
                continue
            flush()
            if max_episodes is not None and n_ep >= max_episodes:
                pending_ep = None
                break
            pending_ep, pending_a, pending_s = ep, [a_seg], [s_seg]
        if max_episodes is not None and n_ep >= max_episodes:
            pending_ep = None
            break
    flush()
    return {
        "robot": robot,
        "source": source,
        "filled": spec.filled,
        "episodes": n_ep,
        "frames": n_frames,
        "windows": n_win,
        "delta_idx": delta_idx,
        "abs_idx": abs_idx,
        "action_fields": list(action_keys),
        "state_fields": list(state_keys),
        "action_payload": _payload(action_stats, WIDTH),
        "state_payload": _payload(state_stats, WIDTH),
    }


def compute_job(leaf: str, root: str, source: str, robot: str, chunk: int, stride: int, max_episodes: int | None) -> dict[str, Any]:
    part = _compute(
        Path(root) / leaf,
        robot,
        source=source,
        chunk=chunk,
        stride=stride,
        max_episodes=max_episodes,
    )
    part["leaf"] = leaf
    return part


def _merge_payloads(parts: list[dict[str, Any]], key: str) -> dict[str, list]:
    mean = np.zeros(WIDTH, dtype=np.float64)
    mean_sq = np.zeros(WIDTH, dtype=np.float64)
    vmin = np.full(WIDTH, np.inf, dtype=np.float64)
    vmax = np.full(WIDTH, -np.inf, dtype=np.float64)
    count = np.zeros(WIDTH, dtype=np.float64)
    filled = int(parts[0]["filled"])
    for part in parts:
        payload = part[key]
        c = float(payload["count"])
        if c <= 0:
            continue
        m = np.asarray(payload["mean"], dtype=np.float64)
        ms = np.asarray(payload["mean_sq"], dtype=np.float64)
        mn = np.asarray(payload["min"], dtype=np.float64)
        mx = np.asarray(payload["max"], dtype=np.float64)
        sl = slice(0, filled)
        total = count[sl] + c
        both = count[sl] > 0
        only = ~both
        mean[sl][only] = m[sl][only]
        mean_sq[sl][only] = ms[sl][only]
        mean[sl][both] = (mean[sl][both] * count[sl][both] + m[sl][both] * c) / total[both]
        mean_sq[sl][both] = (mean_sq[sl][both] * count[sl][both] + ms[sl][both] * c) / total[both]
        vmin[sl] = np.minimum(vmin[sl], mn[sl])
        vmax[sl] = np.maximum(vmax[sl], mx[sl])
        count[sl] = total
    never = count == 0
    vmin[never] = 0.0
    vmax[never] = 0.0
    std = np.sqrt(np.maximum(mean_sq - np.square(mean), 0.0))
    return {
        "min": vmin.tolist(),
        "max": vmax.tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "count": [int(count[:filled].max()) if filled and count[:filled].max() > 0 else 0],
    }


def build_output(parts: list[dict[str, Any]], *, chunk: int, stride: int) -> dict[str, Any]:
    filled = int(parts[0]["filled"])
    mask = [1.0] * filled + [0.0] * (WIDTH - filled)
    delta = [0.0] * WIDTH
    absolute = [0.0] * WIDTH
    for index in parts[0]["delta_idx"]:
        delta[index] = 1.0
    for index in parts[0]["abs_idx"]:
        absolute[index] = 1.0
    return {
        "action": _merge_payloads(parts, "action_payload"),
        "state": _merge_payloads(parts, "state_payload"),
        "metadata": {
            "source": parts[0]["source"],
            "robot_type": parts[0]["robot"],
            "width": WIDTH,
            "filled": filled,
            "action_fields": parts[0]["action_fields"],
            "state_fields": parts[0]["state_fields"],
            "chunk_size": chunk,
            "window_stride": stride,
            "std_eps": STD_EPS,
            "action_definition": (
                "delta dims: action[t+k]-state[t]; "
                "abs dims: action[t+k]; "
                "MolmoAct abs dims are the stored end-effector delta and are not subtracted"
            ),
            "delta_mask": delta,
            "abs_mask": absolute,
            "action_mask": mask,
            "state_mask": mask,
            "episodes": int(sum(p["episodes"] for p in parts)),
            "frames": int(sum(p["frames"] for p in parts)),
            "windows": int(sum(p["windows"] for p in parts)),
            "leaves": len(parts),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("/vla/workspace/cache/bpv5_cleaned_root"))
    parser.add_argument("--output-dir", type=Path, default=REPO / "norm_stats_bpv5_pt/bpv5ex_action32")
    parser.add_argument("--sources", nargs="*", default=list(SOURCES))
    parser.add_argument("--chunk-size", type=int, default=CHUNK)
    parser.add_argument("--window-stride", type=int, default=None)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-episodes-per-leaf", type=int, default=None)
    parser.add_argument("--leaf-limit", type=int, default=None)
    args = parser.parse_args()

    root = args.root.resolve()
    stride = int(args.window_stride or args.chunk_size)
    leaves = discover_leaves(root, tuple(args.sources))
    if args.leaf_limit is not None:
        leaves = leaves[: args.leaf_limit]
    if not leaves:
        raise SystemExit(f"no leaves under {root}")

    jobs: list[tuple[str, str, str]] = []
    for leaf in leaves:
        info = json.loads((root / leaf / "meta" / "info.json").read_text())
        robot = str(info.get("robot_type") or "")
        source = leaf.split("/", 1)[0]
        try:
            spec_for(source, robot)
        except ValueError as exc:
            print(f"[skip] {leaf}: {exc}", flush=True)
            continue
        jobs.append((leaf, source, robot))
    print(f"leaves={len(jobs)} workers={args.workers} stride={stride}", flush=True)

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                compute_job,
                leaf,
                str(root),
                source,
                robot,
                args.chunk_size,
                stride,
                args.max_episodes_per_leaf,
            ): leaf
            for leaf, source, robot in jobs
        }
        for future in as_completed(futures):
            part = future.result()
            groups[f"{part['source']}__{part['robot']}"].append(part)
            done += 1
            if done % 25 == 0 or done == len(futures):
                print(
                    f"[{done}/{len(futures)}] {part['leaf']} eps={part['episodes']} frames={part['frames']}",
                    flush=True,
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    index: dict[str, str] = {}
    summary: dict[str, Any] = {"root": str(root), "groups": {}}
    for name, parts in sorted(groups.items()):
        output = build_output(parts, chunk=args.chunk_size, stride=stride)
        path = args.output_dir / name / "stats.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output))
        rel_stats = str(path.relative_to(args.output_dir))
        for part in parts:
            index[part["leaf"]] = rel_stats
        action = output["action"]
        filled = output["metadata"]["filled"]
        print(f"wrote {path} eps={output['metadata']['episodes']} frames={output['metadata']['frames']}", flush=True)
        for dim in range(filled):
            kind = "delta" if output["metadata"]["delta_mask"][dim] > 0.5 else "abs"
            print(
                f"  d{dim:02d} {kind:5} mean={action['mean'][dim]: .5f} std={action['std'][dim]:.5f}",
                flush=True,
            )
        summary["groups"][name] = {
            "stats": rel_stats,
            "episodes": output["metadata"]["episodes"],
            "frames": output["metadata"]["frames"],
            "windows": output["metadata"]["windows"],
            "filled": filled,
            "leaves": output["metadata"]["leaves"],
        }
    (args.output_dir / "stats_index.json").write_text(json.dumps(index))
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", args.output_dir / "summary.json", flush=True)


if __name__ == "__main__":
    main()
