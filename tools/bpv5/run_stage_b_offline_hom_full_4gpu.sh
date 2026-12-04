#!/usr/bin/env bash
# 正式 HOM 有多张卡就同时跑，不要一张卡算完再换下一张。
# 64 条轨迹按帧数分到各卡，四张卡一起算同一批 checkpoint。
# abc 的视频时间戳对不齐，整源退出正式测评；缺的名额从其他数据源里抽较短的轨迹补满。
# Multi-GPU formal offline Stage B HOM (episode sharding).
# Formal protocol: 64 trajectories, chunk starts every frame_stride frames, full-chunk MSE, batch=64, 4 GPUs.
# Usage:
#   bash tools/bpv5/run_stage_b_offline_hom_full_4gpu.sh \
#     <run_dir> <steps_csv> [max_ep=64] [seed=20261126] [batch=64] [out_name] [max_frames=32] [frame_stride=50]
# Each start is one full action chunk (all steps). frame_stride 50/25/10; 0 = legacy uniform max_frames.
# Default stride 50 matches chunk_size, so chunks do not overlap.
set -euo pipefail
ROOT=/vla/workspace/my_tbot
cd "$ROOT"
source "$ROOT/tools/bpv4cdxb/env.local.sh"
export LD_LIBRARY_PATH=/vla/workspace/shiliangchao/env/q35va/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export BPV5_DATA_ROOT=${BPV5_DATA_ROOT:-/vla/workspace/cache/bpv5_cleaned_root}
export BPV5_STATS_ROOT=${BPV5_STATS_ROOT:-/vla/workspace/my_tbot/norm_stats_bpv5_pt/stage_a_pretrain_mixed_80d}
PY=/vla/workspace/shiliangchao/env/q35va/bin/python

RUN="${1:?run dir}"
STEPS="${2:?comma-separated steps}"
MAX_EP="${3:-64}"
SEED="${4:-20261126}"
BATCH="${5:-64}"
OUT_NAME="${6:-heldout_monitor_full_trajectory.jsonl}"
MAX_FRAMES="${7:-32}"
FRAME_STRIDE="${8:-50}"
NUM_GPUS="${NUM_GPUS:-4}"
# Physical devices. Default is 0..NUM_GPUS-1, the old four-card run.
# HOM_GPU_IDS=2,3 uses only those cards. HOM_NUM_SHARDS plus HOM_SHARD_OFFSET
# keep the of04 shard files when two cards take the four shards in two waves.
if [[ -n "${HOM_GPU_IDS:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<< "${HOM_GPU_IDS}"
else
  GPU_IDS=()
  for ((g=0; g<NUM_GPUS; g++)); do
    GPU_IDS+=("$g")
  done
fi
NUM_SHARDS="${HOM_NUM_SHARDS:-${#GPU_IDS[@]}}"
SHARD_OFFSET="${HOM_SHARD_OFFSET:-0}"
# abc 整源不进正式 HOM。单条超过这个帧数的轨迹也不抽，避免一条超长视频占住一张卡。
EXCLUDE_SOURCES="${EXCLUDE_SOURCES:-abc}"
MAX_EPISODE_FRAMES="${MAX_EPISODE_FRAMES:-1200}"
LOG_DIR="$RUN/logs"
mkdir -p "$LOG_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
CACHE_DIR="$RUN/hom_full_frame_cache/seed_${SEED}_ep${MAX_EP}_f${MAX_FRAMES}"
echo "run=$RUN steps=$STEPS max_ep=$MAX_EP max_frames=$MAX_FRAMES frame_stride=$FRAME_STRIDE seed=$SEED batch=$BATCH gpus=${GPU_IDS[*]} shards=${SHARD_OFFSET}..$((SHARD_OFFSET + ${#GPU_IDS[@]} - 1)) of ${NUM_SHARDS} exclude=$EXCLUDE_SOURCES max_episode_frames=$MAX_EPISODE_FRAMES out=$OUT_NAME cache=$CACHE_DIR mse_scope=full_chunk"

# Rank0 builds selection first to avoid races. Use the first listed card, not a busy one.
CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" "$PY" -u - <<PY
import logging
from pathlib import Path
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
import lerobot.policies.BPV5EX.configuration_bpv5ex  # noqa: F401
import lerobot.policies.BPV5StageB.configuration_bpv5stageb  # noqa: F401
import lerobot.policies.BPV5StageB.configuration_bpv5stageb_v2  # noqa: F401
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.BPV5StageB.heldout_monitor import StageBFullTrajectoryHOM
run = Path("$RUN")
wanted = [int(s) for s in "$STEPS".split(",") if s.strip()]
ckpts = [run / "checkpoints" / f"{step:06d}" / "pretrained_model" for step in wanted]
ckpts = [p for p in ckpts if p.is_dir()]
ck = ckpts[-1] if ckpts else sorted((run / "checkpoints").glob("*/pretrained_model"))[-1]
cfg = TrainPipelineConfig.from_pretrained(str(ck / "train_config.json"))
cfg.dataset.heldout_monitor = True
cfg.dataset.heldout_monitor_max_episodes = int("$MAX_EP")
cfg.dataset.heldout_monitor_alternate = True
cfg.dataset.heldout_monitor_wrong = True
cfg.dataset.pairing_storage = "shared_bucket"
cfg.dataset.split = "val"
if hasattr(cfg.dataset, "dist_loading"):
    cfg.dataset.dist_loading = False
if hasattr(cfg.dataset, "segment_mode"):
    cfg.dataset.segment_mode = "fixed"
policy_type = str(getattr(cfg.policy, "type", "") or "")
dataset_type = str(getattr(cfg.dataset, "type", "") or "")
if policy_type == "bpv5ex" or dataset_type == "bpv5ex":
    from lerobot.policies.BPV5EX.dataset import make_bpv5ex_dataset
    val_ds, _ = make_bpv5ex_dataset(cfg)
else:
    from lerobot.policies.BPV5StageB.dataset import make_bpv5_stageb_dataset
    val_ds, _ = make_bpv5_stageb_dataset(cfg)
monitor = StageBFullTrajectoryHOM(
    val_ds,
    max_episodes=int("$MAX_EP"),
    max_frames=int("$MAX_FRAMES"),
    frame_stride=int("$FRAME_STRIDE"),
    seed=int("$SEED"),
    cache_dir="$CACHE_DIR",
    exclude_sources=[s for s in "$EXCLUDE_SOURCES".split(",") if s],
    max_episode_frames=int("$MAX_EPISODE_FRAMES"),
)
from collections import Counter
sources = Counter(val_ds.items[i][0].split("/")[0] for i in monitor.subset)
lengths = [int(val_ds.items[i][2]) for i in monitor.subset]
print("selection", len(monitor.subset), "sources", dict(sources), "frames", min(lengths), max(lengths), "policy", policy_type, "val_items", len(val_ds))
PY

# Default keeps the old behavior. Incremental evals set HOM_OVERWRITE=0 so a new
# step is appended and earlier steps in the shard jsonl stay put.
OW=()
if [[ "${HOM_OVERWRITE:-1}" != "0" ]]; then
  OW=(--overwrite)
fi
PIDS=()
for ((i=0; i<${#GPU_IDS[@]}; i++)); do
  g="${GPU_IDS[$i]}"
  shard=$((SHARD_OFFSET + i))
  if (( shard >= NUM_SHARDS )); then
    echo "shard $shard is outside num_shards=$NUM_SHARDS" >&2
    exit 1
  fi
  LOG="$LOG_DIR/offline_hom_full_${STAMP}_gpu${g}_shard${shard}.log"
  echo "launch gpu=$g shard=$shard/$NUM_SHARDS log=$LOG"
  CUDA_VISIBLE_DEVICES="$g" "$PY" -u -m lerobot.policies.BPV5StageB.heldout_monitor \
    --run "$RUN" \
    --full_trajectory \
    --steps "$STEPS" \
    --max_episodes "$MAX_EP" \
    --max_frames "$MAX_FRAMES" \
    --frame_stride "$FRAME_STRIDE" \
    --seed "$SEED" \
    --batch_size "$BATCH" \
    --shard_id "$shard" \
    --num_shards "$NUM_SHARDS" \
    --exclude-sources "$EXCLUDE_SOURCES" \
    --max-episode-frames "$MAX_EPISODE_FRAMES" \
    --cache_dir "$CACHE_DIR" \
    "${OW[@]}" \
    --out_name "$OUT_NAME" \
    >"$LOG" 2>&1 &
  PIDS+=("$!")
done

echo "pids=${PIDS[*]}"
printf '%s\n' "${PIDS[@]}" > "$LOG_DIR/offline_hom_full_${STAMP}.pids"
fail=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    echo "worker pid=$pid failed"
    fail=1
  fi
done
if [[ "$fail" -ne 0 ]]; then
  echo "one or more shards failed" >&2
  exit 1
fi
echo "all shards finished stamp=$STAMP"
