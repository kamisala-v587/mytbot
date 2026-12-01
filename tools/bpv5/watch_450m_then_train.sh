#!/bin/bash
# After 450M_selected_p5 finishes, train DemoFirst-equivalent for 5000 steps
# (save every 1k), then formal full-chunk HOM on those checkpoints.
set -u
ROOT=/vla/workspace/my_tbot
CACHE=/vla/workspace/cache/450M_selected_p5
LOG=$CACHE/_logs/watch_train.log
mkdir -p "$CACHE/_logs"
exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] watch start; waiting for build_400m_selected_p5.sh"
cd "$ROOT"
export BPV5_DATA_ROOT=/physical-ai-data/GakiaCleanData/data
export BPV5_STATS_ROOT=/physical-ai-data/GakiaCleanData/norm_stats/full-v1/delta

LAUNCH=$CACHE/_logs/launcher.log
ok=0
for attempt in 1 2 3; do
  while pgrep -f 'bash /vla/workspace/my_tbot/tools/bpv5/build_400m_selected_p5.sh' >/dev/null; do
    sleep 60
  done
  if grep -q 'phase=build finished failed_shards=0' "$LAUNCH"; then
    ok=1
    break
  fi
  echo "[$(date '+%F %T')] cache attempt $attempt did not finish cleanly; relaunch"
  tail -n 30 "$LAUNCH" || true
  tail -n 15 "$CACHE/_logs/PROGRESS.txt" || true
  if [ "$attempt" -eq 3 ]; then
    break
  fi
  setsid nohup bash "$ROOT/tools/bpv5/build_400m_selected_p5.sh" >> "$CACHE/_logs/launcher.nohup" 2>&1 < /dev/null &
  echo "[$(date '+%F %T')] relaunched cache pid=$!"
  sleep 20
done
if [ "$ok" -ne 1 ]; then
  echo "[$(date '+%F %T')] cache still failed after retries; not starting training"
  exit 1
fi

echo "[$(date '+%F %T')] cache finished; checking per-source pt coverage"
python3 - << 'PY'
import json, os, sys
from pathlib import Path
root = Path("/vla/workspace/cache/450M_selected_p5")
expect = json.loads((root / "_logs" / "totals.json").read_text())["episodes_by_source"]
bad = []
for src, n_exp in expect.items():
    n = 0
    base = root / src
    if base.is_dir():
        for dirpath, _dirs, files in os.walk(base):
            n += sum(1 for f in files if f.startswith("ep") and f.endswith(".pt"))
    ratio = n / n_exp if n_exp else 1.0
    print(f"coverage {src} {n}/{n_exp} {ratio:.4f}", flush=True)
    if ratio < 0.95:
        bad.append(src)
if bad:
    print("coverage below 0.95:", ",".join(bad), flush=True)
    sys.exit(1)
PY
cov=$?
if [ "$cov" -ne 0 ]; then
  echo "[$(date '+%F %T')] coverage gate failed; not starting training"
  exit 1
fi

echo "[$(date '+%F %T')] cache finished; starting DemoFirst gakia450 for 5000 steps"
# train_stage_b.sh backgrounds unless FOREGROUND=1. HOM must wait until step 5000 exists.
CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 PORT=29745 FOREGROUND=1 \
  bash tools/bpv5/train_stage_b.sh configs/bpv5/stage_b/v2/stage_b_v2_demo_first_gakia450.json
status=$?
echo "[$(date '+%F %T')] train exit $status"
if [ "$status" -ne 0 ]; then
  exit "$status"
fi

RUN=$(ls -td "$ROOT/outputs/BPv5/bv2/demo_first_gakia450"/*/ 2>/dev/null | head -1)
if [ -z "$RUN" ] || [ ! -d "$RUN/checkpoints/005000" ]; then
  echo "[$(date '+%F %T')] missing 005000 under $RUN; skip HOM"
  exit 1
fi
echo "[$(date '+%F %T')] formal HOM $RUN steps 1000,2000,3000,4000,5000"
CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 \
  bash tools/bpv5/run_stage_b_offline_hom_full_4gpu.sh \
  "$RUN" 1000,2000,3000,4000,5000 \
  64 20261126 64 heldout_monitor_formal_v2_chunk.jsonl 32 50
echo "[$(date '+%F %T')] hom exit $?"
