#!/usr/bin/env bash
# Overnight formal HOM pipeline for the BPV5EX vs full vs prefix report.
set -euo pipefail
ROOT=/vla/workspace/my_tbot
cd "$ROOT"
source "$ROOT/tools/bpv4cdxb/env.local.sh"
export LD_LIBRARY_PATH=/vla/workspace/shiliangchao/env/q35va/lib:${LD_LIBRARY_PATH:-}
PY=/vla/workspace/shiliangchao/env/q35va/bin/python
EX_RUN=$ROOT/outputs/BPV5EX/pretrain/2026-11-28_05-49
FULL_RUN=$ROOT/outputs/BPv5/bv2/full/2026-11-25_17-12
REPORT_DIR=$ROOT/outputs/reports/bpv5-B
mkdir -p "$EX_RUN/logs" "$FULL_RUN/logs" "$REPORT_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=$REPORT_DIR/overnight_hom_pipeline_${STAMP}.log
exec > >(tee -a "$LOG") 2>&1
echo "pipeline start $(date) log=$LOG"

echo "[1/4] BPV5EX formal HOM 10k/20k/30k/40k"
bash "$ROOT/tools/bpv5/run_stage_b_offline_hom_full_4gpu.sh" \
  "$EX_RUN" \
  10000,20000,30000,40000 \
  64 20261126 64 \
  heldout_monitor_formal_v1.jsonl \
  32
"$PY" "$ROOT/tools/bpv5/merge_stage_b_hom_shards.py" \
  --run "$EX_RUN" \
  --stem heldout_monitor_formal_v1 \
  --out "$EX_RUN/heldout_monitor_formal_v1.merged.jsonl"

echo "[2/4] full formal HOM 40k/50k/60k/70k/80k/90k"
bash "$ROOT/tools/bpv5/run_stage_b_offline_hom_full_4gpu.sh" \
  "$FULL_RUN" \
  40000,50000,60000,70000,80000,90000 \
  64 20261126 64 \
  heldout_monitor_formal_v1_ext4090.jsonl \
  32
"$PY" "$ROOT/tools/bpv5/merge_stage_b_hom_shards.py" \
  --run "$FULL_RUN" \
  --stem heldout_monitor_formal_v1_ext4090 \
  --out "$FULL_RUN/heldout_monitor_formal_v1_ext4090.merged.jsonl"

"$PY" - <<'PY'
import json
from pathlib import Path
run = Path("/vla/workspace/my_tbot/outputs/BPv5/bv2/full/2026-11-25_17-12")
rows = {}
for path in [
    run / "heldout_monitor_formal_v1.merged.jsonl",
    run / "heldout_monitor_formal_v1_ext4090.merged.jsonl",
]:
    if not path.exists():
        continue
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rows[int(obj["step"])] = obj
out = run / "heldout_monitor_formal_v1_to90k.merged.jsonl"
out.write_text("\n".join(json.dumps(rows[k], ensure_ascii=False) for k in sorted(rows)) + "\n")
print("combined", out, "steps", sorted(rows))
PY

echo "[3/4] prefix 5k already present; sanity check"
ls -l /vla/workspace/my_tbot/outputs/BPv5/bv2/full_demo_before/2026-11-27_01-50/heldout_monitor_formal_v1.merged.jsonl

echo "[4/4] write ready marker"
date > "$REPORT_DIR/overnight_hom_ready.flag"
echo "pipeline done $(date)"
EOF
chmod +x /vla/workspace/my_tbot/tools/bpv5/run_overnight_hom_report_pipeline.sh
# kill leftover queue waiters
pkill -f 'queue_full_hom_40_90k' 2>/dev/null || true
nohup bash /vla/workspace/my_tbot/tools/bpv5/run_overnight_hom_report_pipeline.sh \
  > /vla/workspace/my_tbot/outputs/reports/bpv5-B/overnight_hom_pipeline_nohup.log 2>&1 &
echo "pipeline_pid=$!"
sleep 2
head -n 20 /vla/workspace/my_tbot/outputs/reports/bpv5-B/overnight_hom_pipeline_nohup.log
pgrep -af 'run_overnight_hom|run_stage_b_offline_hom' | head -10