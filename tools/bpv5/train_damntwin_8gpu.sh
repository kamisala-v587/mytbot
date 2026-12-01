#!/bin/bash
# BPv5 Stage B v2 · DamnTwin 后训练（8 卡 / 多机），对齐 BP 350k (b4_350k_sft) 口径。
#
# 配置：configs/bpv5/stage_b/v2/stage_b_v2_damntwin.jsonc
#   起点 = bv2/full@100000；数据 = robotwin25；100k 步；有效 batch 8×2×4=64
#
# 用法：
#   # 平台 / 单机 8 卡（默认前台；平台任务必须前台）
#   bash tools/bpv5/train_damntwin_8gpu.sh
#
#   # 两机 × 4 卡（每节点各跑一次）
#   NNODES=2 NODE_RANK=0 NPROC_PER_NODE=4 MASTER_ADDR=<ip> MASTER_PORT=29734 \
#     bash tools/bpv5/train_damntwin_8gpu.sh
#   NNODES=2 NODE_RANK=1 NPROC_PER_NODE=4 MASTER_ADDR=<ip> MASTER_PORT=29734 \
#     bash tools/bpv5/train_damntwin_8gpu.sh
#
#   # 本机后台
#   FOREGROUND=0 bash tools/bpv5/train_damntwin_8gpu.sh
#
# 环境变量（与 train_stage_a_dist.sh 相同）：
#   NNODES / PET_NNODES / WORLD_SIZE
#   NODE_RANK / PET_NODE_RANK / RANK
#   MASTER_ADDR / PET_MASTER_ADDR   (default 127.0.0.1)
#   MASTER_PORT / PET_MASTER_PORT / PORT  (default 29734)
#   NPROC_PER_NODE   (default = nvidia-smi GPU count)
#   MIXED_PRECISION  (default no)
#   FOREGROUND       (default 1)
#   CONFIG           覆盖配置路径（可选）
#
# 日志：outputs/BPv5/bv2/logs/train_damntwin_node<rank>_<stamp>.log
# 闭环：训完后把 run 目录挂到 damntwin/eval/models.yml（仿 bp350），再 eval_report_sweep。
set -u
REPO=/vla/workspace/my_tbot
Q35=/vla/workspace/shiliangchao/env/q35va
CONFIG=${CONFIG:-configs/bpv5/stage_b/v2/stage_b_v2_damntwin.jsonc}
NAME=damntwin
DEFAULT_PORT=29734

cd "$REPO" || exit 1
source tools/bpv4cdxb/env.local.sh
export LD_LIBRARY_PATH=$Q35/lib:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export TOKENIZERS_PARALLELISM=false
unset NCCL_DEBUG NCCL_SOCKET_IFNAME NCCL_IB_DISABLE

[ -f "$CONFIG" ] || { echo "missing config: $CONFIG"; exit 1; }

NNODES=${NNODES:-${PET_NNODES:-${WORLD_SIZE:-1}}}
NODE_RANK=${NODE_RANK:-${PET_NODE_RANK:-${RANK:-0}}}
MASTER_ADDR=${MASTER_ADDR:-${PET_MASTER_ADDR:-127.0.0.1}}
MASTER_PORT=${MASTER_PORT:-${PET_MASTER_PORT:-${PORT:-$DEFAULT_PORT}}}
MIXED_PRECISION=${MIXED_PRECISION:-no}

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NGPU" -ge 1 ] || { echo "no GPU (nvidia-smi -L empty)"; exit 1; }
NPROC_PER_NODE=${NPROC_PER_NODE:-$NGPU}
NUM_PROCESSES=$((NNODES * NPROC_PER_NODE))

[ "$NODE_RANK" -lt "$NNODES" ] || { echo "NODE_RANK=$NODE_RANK >= NNODES=$NNODES"; exit 1; }

export BPV5_DATA_ROOT=${BPV5_DATA_ROOT:-/vla/workspace/cache/bpv5_cleaned_root}
export BPV5_STATS_ROOT=${BPV5_STATS_ROOT:-/vla/workspace/my_tbot/norm_stats_bpv5_pt/stage_a_pretrain_mixed_80d}
DATA_ROOT=$BPV5_DATA_ROOT
STATS_FILE=/vla/workspace/my_tbot/norm_stats_bpv5_pt/robotwin_clean_mixed_80d/aloha/stats.json
PRETRAINED=/vla/workspace/my_tbot/outputs/BPv5/bv2/full/2026-11-25_17-12/checkpoints/100000/pretrained_model
CACHE_DIR=${BPV5_CACHE_DIR:-/vla/workspace/cache/bpv5_cleaned_p5}

for d in "$DATA_ROOT/robotwin25" \
         "$STATS_FILE" \
         "$PRETRAINED/model.safetensors" \
         /vla/workspace/models/wall-oss/wall-oss-1.0-lite-vlm \
         "$Q35/bin/python"; do
  [ -e "$d" ] || { echo "missing: $d (mount it)"; exit 1; }
done
[ -e "$CACHE_DIR" ] || echo "WARN: missing cache_dir $CACHE_DIR (build before long run)"

python -c "import torch, transformers; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count())" || exit 1

LOG_DIR=$REPO/outputs/BPv5/bv2/logs
mkdir -p "$LOG_DIR" "$REPO/outputs/BPv5/bv2/damntwin"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=$LOG_DIR/train_${NAME}_node${NODE_RANK}_${STAMP}.log
ln -sfn "$(basename "$LOG")" "$LOG_DIR/train_${NAME}_node${NODE_RANK}_latest.log"

echo "[node $NODE_RANK/$NNODES] host=$(hostname) gpus=$NGPU nproc_per_node=$NPROC_PER_NODE world=$NUM_PROCESSES"
echo "[node $NODE_RANK/$NNODES] master=$MASTER_ADDR:$MASTER_PORT config=$CONFIG"
echo "[node $NODE_RANK/$NNODES] log=$LOG"
echo "[node $NODE_RANK/$NNODES] pretrained=$PRETRAINED"
echo "[node $NODE_RANK/$NNODES] data_root=$DATA_ROOT cache=$CACHE_DIR"
echo "[node $NODE_RANK/$NNODES] extras=$*"

CMD=(
  accelerate launch
  --multi_gpu
  --num_processes "$NUM_PROCESSES"
  --num_machines "$NNODES"
  --machine_rank "$NODE_RANK"
  --main_process_ip "$MASTER_ADDR"
  --main_process_port "$MASTER_PORT"
  --mixed_precision "$MIXED_PRECISION"
  -m lerobot.scripts.lerobot_train
  --config_path="$CONFIG"
)

if [ "${FOREGROUND:-1}" = "0" ]; then
  setsid nohup "${CMD[@]}" "$@" >"$LOG" 2>&1 < /dev/null &
  echo "started pid=$! -> $LOG (background; FOREGROUND=0)"
  echo "tail:  tail -f $LOG"
  if [ "$NODE_RANK" -eq 0 ]; then
    echo "tail node0 latest:  tail -f $LOG_DIR/train_${NAME}_node0_latest.log"
  fi
else
  echo "[node $NODE_RANK/$NNODES] FOREGROUND=1 → blocking until train exits; log=$LOG"
  "${CMD[@]}" "$@" 2>&1 | tee "$LOG"
  exit "${PIPESTATUS[0]}"
fi
