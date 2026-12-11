#!/usr/bin/env bash
# Capture rank-0 PyTorch Profiler trace (steps 34-35) for the winning tuned Megatron 0.19.2 config.
# Usage:
#   bash dcu_bench/profile/profile_tuned.sh \
#     --name M_opt_B --tp 1 --mbs 4 --gbs 64 --norm LightopRMSNorm \
#     --extra-env "CUDA_DEVICE_MAX_CONNECTIONS=1" \
#     --extra-args "--cross-entropy-loss-fusion ..."
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="${REPO_ROOT}/dcu_bench"
MEGATRON_ROOT="${MEGATRON_ROOT:-${REPO_ROOT}/Megatron-LM-das}"
WAIT_SCRIPT="${WAIT_SCRIPT:-${BENCH_DIR}/env/wait_for_dcu.sh}"
DATA_PATH="${DATA_PATH:-${REPO_ROOT}/data/fixed_2048/fixed_2048_qwen3_text_document}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${REPO_ROOT}/Qwen3-8B-tokenizer}"

NAME="M_opt_best"
TP="2"
MBS="1"
GBS="8"
NORM="RMSNorm"
USE_SP="1"
EXTRA_ENV=""
EXTRA_ARGS=""
PORT="29690"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --tp) TP="$2"; shift 2 ;;
    --mbs) MBS="$2"; shift 2 ;;
    --gbs) GBS="$2"; shift 2 ;;
    --norm) NORM="$2"; shift 2 ;;
    --no-sp) USE_SP="0"; shift ;;
    --extra-env) EXTRA_ENV="$2"; shift 2 ;;
    --extra-args) EXTRA_ARGS="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

OUT_DIR="${BENCH_DIR}/results/prof_${NAME}"
mkdir -p "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/prof_${NAME}.log"

source /opt/dtk/env.sh
source "${MEGATRON_ROOT}/requirements/env.sh"

ulimit -s 8192
export MEGATRON_ROOT
export PYTHONPATH="${MEGATRON_ROOT}:${MEGATRON_ROOT}/3rdparty/Megatron-LM:${MEGATRON_ROOT}/3rdparty/Megatron-Bridge/src"
export PYTORCH_ALLOC_CONF="expandable_segments:False"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export GPU_MAX_HW_QUEUES=4
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MEGATRON_LAUNCH_BACKEND="torchrun"
export MEGATRON_FSDP2_REDUCE_DTYPE="none"
export CUDA_DEVICE_MAX_CONNECTIONS=1

if [[ -n "${EXTRA_ENV}" ]]; then
  for kv in ${EXTRA_ENV}; do
    if [[ "${kv}" == UNSET:* ]]; then
      unset "${kv#UNSET:}"
    else
      export "${kv}"
    fi
  done
fi

SP_FLAG=""
if [[ "${USE_SP}" == "1" && "${TP}" -gt 1 ]]; then
  SP_FLAG="--sequence-parallel"
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for 8 DCUs idle before ${NAME} profiler..."
bash "${WAIT_SCRIPT}" || exit $?

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting ${NAME} 37-step PyTorch Profiler run (active steps 34-35)..."
cd "${MEGATRON_ROOT}"
# shellcheck disable=SC2086
torchrun \
  --nproc_per_node=8 \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --master_port="${PORT}" \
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
  --normalization "${NORM}" \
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
  --micro-batch-size "${MBS}" \
  --global-batch-size "${GBS}" \
  --train-iters "${PROF_ITERS:-37}" \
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
  --tensor-model-parallel-size "${TP}" \
  --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 \
  --use-distributed-optimizer \
  --overlap-grad-reduce \
  --overlap-param-gather \
  --ddp-average-in-collective \
  ${SP_FLAG} \
  --ckpt-format torch_dist \
  --log-interval 1 \
  --log-throughput \
  --eval-iters 0 \
  --eval-interval 10000 \
  --save-interval 10000 \
  --profile \
  --profile-ranks 0 \
  --profile-step-start "${PROF_START:-34}" \
  --profile-step-end "${PROF_END:-36}" \
  --use-pytorch-profiler \
  --profile-dir "${OUT_DIR}" \
  ${EXTRA_ARGS} \
  > "${LOG_FILE}" 2>&1
rc=$?
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${NAME} profiler finished with rc=${rc}"
ls -lh "${OUT_DIR}"

if [[ "${rc}" -eq 0 ]]; then
  TRACE_FILE=$(ls -t "${OUT_DIR}"/*.json 2>/dev/null | head -n 1 || true)
  if [[ -n "${TRACE_FILE}" ]]; then
    python3 "${BENCH_DIR}/analysis/analyze_profile.py" "${TRACE_FILE}" \
      --step "ProfilerStep#${PROF_START:-34}" \
      --out "${OUT_DIR}/${NAME}_profiler_breakdown.json"
  fi
fi
exit "${rc}"
