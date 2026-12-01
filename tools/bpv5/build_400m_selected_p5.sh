#!/bin/bash
# Copy p5 hits into /vla/workspace/cache/450M_selected_p5, then build the rest of the V2 selection on 4 local GPUs.
# Progress: tail -f /vla/workspace/cache/450M_selected_p5/_logs/PROGRESS.txt
set -u
CACHE=/vla/workspace/cache/450M_selected_p5
REPO=/vla/workspace/my_tbot
Q35=/vla/workspace/shiliangchao/env/q35va
cd "$REPO" || exit 1
source tools/bpv4cdxb/env.local.sh
export LD_LIBRARY_PATH=$Q35/lib:${LD_LIBRARY_PATH:-}
export BPV5_DATA_ROOT=/physical-ai-data/GakiaCleanData/data
export BPV5_STATS_ROOT=/physical-ai-data/GakiaCleanData/norm_stats/full-v1/delta
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_MAX_THREADS=2
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CACHE_LOG_EVERY=50

mkdir -p "$CACHE/_logs"
echo "[$(date '+%F %T')] phase=copy starting" > "$CACHE/_logs/PROGRESS.txt"

python3 tools/bpv5/prepare_400m_selected_p5.py > "$CACHE/_logs/prepare.log" 2>&1 \
  || { echo "prepare failed; see $CACHE/_logs/prepare.log"; exit 1; }

ITEMS=$CACHE/_items.json
[ -f "$ITEMS" ] || { echo "missing $ITEMS"; exit 1; }

GPUS=(0 1 2 3)
PROCS=2
WORKERS=8
WORLD=$(( ${#GPUS[@]} * PROCS ))
rank=0
pids=()
for g in "${GPUS[@]}"; do
  for _p in $(seq 1 "$PROCS"); do
    log=$CACHE/_logs/rank${rank}.log
    CUDA_VISIBLE_DEVICES=$g \
      "$Q35/bin/python" -m lerobot.policies.BPV5QFormer.build_cache \
      --cache_dir "$CACHE" --items_file "$ITEMS" \
      --rank "$rank" --world "$WORLD" --num_workers "$WORKERS" --episodes_per_batch 8 \
      > "$log" 2>&1 &
    pids+=($!)
    rank=$((rank + 1))
  done
done
echo "[$(date '+%F %T')] phase=build started world=$WORLD pids=${pids[*]}" >> "$CACHE/_logs/launcher.log"

python3 - << 'PY' "$CACHE" "$WORLD" "${pids[@]}" &
import json, os, re, sys, time
from pathlib import Path
cache = Path(sys.argv[1])
world = int(sys.argv[2])
pids = [int(x) for x in sys.argv[3:]]
logs = cache / "_logs"
totals = json.loads((logs / "totals.json").read_text())
out = logs / "PROGRESS.txt"

def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

while True:
    rows = []
    for p in sorted(logs.glob("progress_rank*.txt")):
        t = p.read_text().strip().splitlines()[-1] if p.stat().st_size else ""
        m = re.search(
            r"rank=(\d+) status=(\w+) pending=(\d+) done=(\d+) failed=(\d+) rate=([0-9.]+) eta_h=([0-9.\-]+)",
            t,
        )
        if m:
            rows.append(m.groups())
    rows.sort(key=lambda r: int(r[0]))
    tot_pend = sum(int(r[2]) for r in rows)
    tot_done = sum(int(r[3]) for r in rows)
    tot_fail = sum(int(r[4]) for r in rows)
    rate = sum(float(r[5]) for r in rows)
    left = max(0, tot_pend - tot_done - tot_fail)
    eta = left / rate / 3600 if rate > 0 else -1
    up = sum(1 for pid in pids if alive(pid))
    lines = [
        f"[{time.strftime('%F %T')}] phase=build gpus=4 world={world} alive={up}/{len(pids)} "
        f"total_ep={totals['episodes']} frames={totals['frames']} copied={totals['copy_pairs']} "
        f"shard_pending={tot_pend} built={tot_done} failed={tot_fail} "
        f"rate={rate:.2f}ep/s left={left} eta={eta:.2f}h",
    ]
    for r in rows:
        lines.append(
            f"  rank{r[0]:>2} {r[1]:5} {r[3]}/{r[2]} fail={r[4]} {float(r[5]):.2f}ep/s eta={r[6]}h"
        )
    out.write_text("\n".join(lines) + "\n")
    if up == 0:
        break
    time.sleep(30)
PY
prog_pid=$!

fails=0
for pid in "${pids[@]}"; do
  wait "$pid" || fails=$((fails + 1))
done
wait "$prog_pid" 2>/dev/null || true
echo "[$(date '+%F %T')] phase=build finished failed_shards=$fails" >> "$CACHE/_logs/launcher.log"
exit "$fails"
