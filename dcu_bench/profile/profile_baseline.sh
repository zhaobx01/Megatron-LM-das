#!/usr/bin/env bash
# Capture rank-0 PyTorch Profiler trace (steps 34-35) for M1 (DP=8 FSDP2 + FP32 reduce)
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="${REPO_ROOT}/dcu_bench"
MEGATRON_ROOT="${MEGATRON_ROOT:-${REPO_ROOT}/Megatron-LM-das}"
WAIT_SCRIPT="${WAIT_SCRIPT:-${BENCH_DIR}/env/wait_for_dcu.sh}"
DATA_PATH="${DATA_PATH:-${REPO_ROOT}/data/fixed_2048/fixed_2048_qwen3_text_document}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${REPO_ROOT}/Qwen3-8B-tokenizer}"

OUT_DIR="${BENCH_DIR}/results/prof_M1_fsdp2_fp32"
mkdir -p "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/prof_M1.log"

source /opt/dtk/env.sh
source "${MEGATRON_ROOT}/requirements/env.sh"

ulimit -s 8192
export MEGATRON_ROOT
export PYTHONPATH="${MEGATRON_ROOT}:${MEGATRON_ROOT}/3rdparty/Megatron-LM:${MEGATRON_ROOT}/3rdparty/Megatron-Bridge/src"
export PYTORCH_ALLOC_CONF="expandable_segments:False"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export GPU_MAX_HW_QUEUES=4
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MEGATRON_FSDP2_REDUCE_DTYPE="fp32"
export CUDA_DEVICE_MAX_CONNECTIONS="8"
export MEGATRON_LAUNCH_BACKEND="torchrun"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for 8 DCUs idle before M1 profiler..."
bash "${WAIT_SCRIPT}" || exit $?

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting M1 37-step PyTorch Profiler run (active steps 34-35)..."
cd "${MEGATRON_ROOT}"
torchrun \
  --nproc_per_node=8 \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --master_port=29620 \
  "${BENCH_DIR}/train/launch_pretrain.py" \
  --seq-length 2048 \
  --max-position-embeddings 40960 \
  --num-layers 36 \
  --hidden-size 4096 \
  --ffn-hidden-size 12288 \
  --num-attention-heads 32 \
  --num-query-groups 8 \
  --group-query-attention \
  --kv-channels 128 \
  --swiglu \
  --qk-layernorm \
  --normalization RMSNorm \
  --norm-epsilon 1e-6 \
  --position-embedding-type rope \
  --rotary-base 1000000 \
  --untie-embeddings-and-output-weights \
  --disable-bias-linear \
  --attention-dropout 0 \
  --hidden-dropout 0 \
  --padded-vocab-size 151936 \
  --transformer-impl transformer_engine \
  --use-mcore-models \
  --bf16 \
  --use-flash-attn \
  --micro-batch-size 1 \
  --global-batch-size 8 \
  --train-iters 37 \
  --lr 3.0e-4 \
  --min-lr 3.0e-5 \
  --lr-decay-style linear \
  --lr-warmup-iters 5 \
  --weight-decay 0.1 \
  --adam-beta1 0.9 \
  --adam-beta2 0.95 \
  --init-method-std 0.02 \
  --clip-grad 1.0 \
  --num-workers 2 \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model "${TOKENIZER_PATH}" \
  --data-path "${DATA_PATH}" \
  --split 90,5,5 \
  --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 \
  --use-torch-fsdp2 \
  --no-gradient-accumulation-fusion \
  --ckpt-format torch_dist \
  --log-interval 1 \
  --log-throughput \
  --eval-iters 0 \
  --eval-interval 10000 \
  --save-interval 10000 \
  --profile \
  --profile-ranks 0 \
  --profile-step-start 34 \
  --profile-step-end 36 \
  --use-pytorch-profiler \
  --profile-dir "${OUT_DIR}" \
  > "${LOG_FILE}" 2>&1
rc=$?
echo "[$(date '+%Y-%m-%d %H:%M:%S')] M1 profiler finished with rc=${rc}"
ls -lh "${OUT_DIR}"
exit "${rc}"
