"""Copy V2 episodes that already have a p5 file into 400M_selected_p5, then write the full item list.

Hits:
  agibot, interndata — same episode index, path taken from meta/gakia_clean.json `repo`
  droid — new episode_index, file taken from the old single-repo cache at source_episode_index

The GPU build reads _items.json and skips any ep*.pt already present.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DATA = Path("/physical-ai-data/GakiaCleanData/data")
RECIPE = Path("/physical-ai-data/GakiaCleanData/recipes/v2/repos.json")
OLD = Path("/vla/workspace/cache/AIDM_p5_cache")
NEW = Path("/vla/workspace/cache/450M_selected_p5")
LOGS = NEW / "_logs"
DROID_OLD = OLD / "droid" / "full"


def copy_one(pair: tuple[str, str]) -> tuple[int, int]:
    src, dst = pair
    size = os.path.getsize(src)
    dest = Path(dst)
    if dest.is_file() and dest.stat().st_size == size:
        return size, 0
    os.makedirs(dest.parent, exist_ok=True)
    shutil.copy2(src, dest)
    return size, 1


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    repos = json.loads(RECIPE.read_text())
    items: list[list] = []
    pairs: list[tuple[str, str]] = []
    frames = 0
    by_src = Counter()
    hit_src = Counter()
    missing_old = []
    t0 = time.time()

    def note(msg: str) -> None:
        line = f"[{time.strftime('%F %T')}] phase=copy {msg}\n"
        (LOGS / "PROGRESS.txt").write_text(line)
        print(line, end="", flush=True)

    note(f"scanning {len(repos)} repos")
    for i, rel in enumerate(repos):
        info = json.loads((DATA / rel / "meta/info.json").read_text())
        n = int(info.get("total_episodes") or 0)
        frames += int(info.get("total_frames") or 0)
        src = rel.split("/")[0]
        by_src[src] += n
        items.extend([rel, e] for e in range(n))
        if src in {"agibot", "interndata"}:
            gc = json.loads((DATA / rel / "meta/gakia_clean.json").read_text())
            old_dir = OLD / src / gc["repo"]
            if not old_dir.is_dir():
                missing_old.append(rel)
                continue
            for name in os.listdir(old_dir):
                if name.startswith("ep") and name.endswith(".pt"):
                    pairs.append((str(old_dir / name), str(NEW / rel / name)))
                    hit_src[src] += 1
        elif src == "droid":
            mem = DATA / rel / "meta/gakia_leaf_members.jsonl"
            if not mem.is_file():
                missing_old.append(rel)
                continue
            for line in mem.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                src_ep = int(row["source_episode_index"])
                new_ep = int(row["episode_index"])
                old_pt = DROID_OLD / f"ep{src_ep:06d}.pt"
                if old_pt.is_file():
                    pairs.append((str(old_pt), str(NEW / rel / f"ep{new_ep:06d}.pt")))
                    hit_src["droid"] += 1
                else:
                    missing_old.append(f"{rel}#{new_ep}")
        if (i + 1) % 200 == 0:
            note(f"scanned {i+1}/{len(repos)} copy_pairs={len(pairs)}")

    items_path = NEW / "_items.json"
    tmp = items_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items))
    os.replace(tmp, items_path)
    totals = {
        "repos": len(repos),
        "episodes": len(items),
        "frames": frames,
        "episodes_by_source": dict(by_src),
        "copy_pairs": len(pairs),
        "copy_hits_by_source": dict(hit_src),
        "missing_old_samples": missing_old[:20],
        "missing_old": len(missing_old),
    }
    (LOGS / "totals.json").write_text(json.dumps(totals, indent=2))
    note(
        f"scan_done repos={len(repos)} episodes={len(items)} frames={frames} "
        f"to_copy={len(pairs)} hits={dict(hit_src)}"
    )

    copied = skipped = nbytes = 0
    workers = 24
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, (size, did) in enumerate(pool.map(copy_one, pairs, chunksize=32), 1):
            nbytes += size
            if did:
                copied += 1
            else:
                skipped += 1
            if k % 2000 == 0 or k == len(pairs):
                elapsed = max(1e-6, time.time() - t0)
                rate = nbytes / elapsed
                left = (len(pairs) - k) * (nbytes / k) if k else 0
                eta_h = (left / rate) / 3600 if rate else -1
                note(
                    f"files={k}/{len(pairs)} copied={copied} existed={skipped} "
                    f"bytes={nbytes/2**30:.1f}GiB rate={rate/2**20:.0f}MiB/s eta={eta_h:.2f}h"
                )
    note(f"copy_done copied={copied} existed={skipped} bytes={nbytes/2**30:.1f}GiB")


if __name__ == "__main__":
    main()
