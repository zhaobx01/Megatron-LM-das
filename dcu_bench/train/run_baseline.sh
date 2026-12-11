#!/usr/bin/env bash
# Megatron-LM-das (core_v0.19.2) vs TorchTitan Qwen3-8B Aligned Benchmark Suite
# Run inside container `megatron0.19.2-dtk2610-vstitan`:
#   bash dcu_bench/train/run_baseline.sh                 # run M1a M1b M2
#   bash dcu_bench/train/run_baseline.sh M1a M2          # run selected groups
#   TRAIN_ITERS=200 MAX_MEM_PCT=1 bash dcu_bench/train/run_baseline.sh
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="${REPO_ROOT}/dcu_bench"
MEGATRON_ROOT="${MEGATRON_ROOT:-${REPO_ROOT}/Megatron-LM-das}"
WAIT_SCRIPT="${WAIT_SCRIPT:-${BENCH_DIR}/env/wait_for_dcu.sh}"
DATA_PATH="${DATA_PATH:-${REPO_ROOT}/data/fixed_2048/fixed_2048_qwen3_text_document}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${REPO_ROOT}/Qwen3-8B-tokenizer}"

TRAIN_ITERS="${TRAIN_ITERS:-200}"
COOLDOWN_SEC="${COOLDOWN_SEC:-15}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29610}"

if [ "$#" -gt 0 ]; then
  BENCH_GROUPS=("$@")
else
  BENCH_GROUPS=("M1a_fsdp2_fp32" "M1b_fsdp2_bf16" "M2_native_tp2_distopt")
fi

TS="$(date '+%Y%m%d_%H%M%S')"
OUT_DIR="${BENCH_DIR}/results/run_${TS}"
mkdir -p "${OUT_DIR}"
STATUS_LOG="${OUT_DIR}/runner.log"

log_msg() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${STATUS_LOG}"
}

source /opt/dtk/env.sh
source "${MEGATRON_ROOT}/requirements/env.sh"

ulimit -s 8192
export MEGATRON_ROOT
export PYTHONPATH="${MEGATRON_ROOT}:${MEGATRON_ROOT}/3rdparty/Megatron-LM:${MEGATRON_ROOT}/3rdparty/Megatron-Bridge/src"
export PYTORCH_ALLOC_CONF="expandable_segments:False"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export GPU_MAX_HW_QUEUES=4
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

COMMON_MODEL_ARGS=(
  --seq-length 2048
  --max-position-embeddings 40960
  --num-layers 36
  --hidden-size 4096
  --ffn-hidden-size 12288
  --num-attention-heads 32
  --num-query-groups 8
  --group-query-attention
  --kv-channels 128
  --swiglu
  --qk-layernorm
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --position-embedding-type rope
  --rotary-base 1000000
  --untie-embeddings-and-output-weights
  --disable-bias-linear
  --attention-dropout 0
  --hidden-dropout 0
  --padded-vocab-size 151936
)

COMMON_TRAIN_ARGS=(
  --transformer-impl transformer_engine
  --use-mcore-models
  --bf16
  --use-flash-attn
  --micro-batch-size 1
  --global-batch-size 8
  --train-iters "${TRAIN_ITERS}"
  --lr 3.0e-4
  --min-lr 3.0e-5
  --lr-decay-style linear
  --lr-warmup-iters 5
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.95
  --init-method-std 0.02
  --clip-grad 1.0
  --num-workers 2
)

COMMON_DATA_ARGS=(
  --tokenizer-type HuggingFaceTokenizer
  --tokenizer-model "${TOKENIZER_PATH}"
  --data-path "${DATA_PATH}"
  --split 90,5,5
)

COMMON_LOG_ARGS=(
  --log-interval 1
  --log-throughput
  --log-memory-interval 50
  --eval-iters 0
  --eval-interval 10000
  --save-interval 10000
)

run_group() {
  local group="$1"
  local port="$2"
  local log_file="${OUT_DIR}/${group}.log"

  local extra_args=()
  local fsdp2_reduce="none"
  local max_conns="1"

  case "${group}" in
    M1a|M1a_fsdp2_fp32)
      group="M1a_fsdp2_fp32"
      log_file="${OUT_DIR}/${group}.log"
      fsdp2_reduce="fp32"
      max_conns="8"
      extra_args=(
        --tensor-model-parallel-size 1
        --pipeline-model-parallel-size 1
        --context-parallel-size 1
        --use-torch-fsdp2
        --no-gradient-accumulation-fusion
        --ckpt-format torch_dist
      )
      ;;
    M1b|M1b_fsdp2_bf16)
      group="M1b_fsdp2_bf16"
      log_file="${OUT_DIR}/${group}.log"
      fsdp2_reduce="none"
      max_conns="8"
      extra_args=(
        --tensor-model-parallel-size 1
        --pipeline-model-parallel-size 1
        --context-parallel-size 1
        --use-torch-fsdp2
        --no-gradient-accumulation-fusion
        --ckpt-format torch_dist
      )
      ;;
    M2|M2_native_tp2_distopt)
      group="M2_native_tp2_distopt"
      log_file="${OUT_DIR}/${group}.log"
      fsdp2_reduce="none"
      max_conns="1"
      extra_args=(
        --tensor-model-parallel-size 2
        --pipeline-model-parallel-size 1
        --context-parallel-size 1
        --sequence-parallel
        --use-distributed-optimizer
        --overlap-grad-reduce
        --overlap-param-gather
        --ddp-average-in-collective
        --ckpt-format torch
      )
      ;;
    *)
      log_msg "ERROR: unknown group '${group}'"
      return 2
      ;;
  esac

  log_msg "=== Waiting for 8 DCUs idle before ${group} ==="
  bash "${WAIT_SCRIPT}" 2>&1 | tee -a "${STATUS_LOG}"
  local wait_rc=${PIPESTATUS[0]}
  if [ "${wait_rc}" -ne 0 ]; then
    log_msg "ERROR: wait_for_dcu.sh failed with rc=${wait_rc} before ${group}"
    return "${wait_rc}"
  fi

  log_msg "=== START ${group} (iters=${TRAIN_ITERS}, fsdp2_reduce=${fsdp2_reduce}, CUDA_DEVICE_MAX_CONNECTIONS=${max_conns}, port=${port}) ==="
  local t0 t1 elapsed rc
  t0=$(date +%s)

  (
    cd "${MEGATRON_ROOT}"
    export MEGATRON_FSDP2_REDUCE_DTYPE="${fsdp2_reduce}"
    export CUDA_DEVICE_MAX_CONNECTIONS="${max_conns}"
    export MEGATRON_LAUNCH_BACKEND="torchrun"

    torchrun \
      --nproc_per_node=8 \
      --nnodes=1 \
      --node_rank=0 \
      --master_addr=127.0.0.1 \
      --master_port="${port}" \
      "${BENCH_DIR}/train/launch_pretrain.py" \
      "${COMMON_MODEL_ARGS[@]}" \
      "${COMMON_TRAIN_ARGS[@]}" \
      "${COMMON_DATA_ARGS[@]}" \
      "${COMMON_LOG_ARGS[@]}" \
      "${extra_args[@]}"
  ) > "${log_file}" 2>&1
  rc=$?

  t1=$(date +%s)
  elapsed=$((t1 - t0))
  log_msg "=== END ${group} | rc=${rc} | elapsed=${elapsed}s | log=${log_file} ==="
  return "${rc}"
}

log_msg "Benchmark output directory: ${OUT_DIR}"
log_msg "Host=$(hostname) | Groups=(${BENCH_GROUPS[*]}) | TRAIN_ITERS=${TRAIN_ITERS}"
log_msg "Megatron repo git status dirty files: $(git -c safe.directory="${MEGATRON_ROOT}" -C "${MEGATRON_ROOT}" status -s | wc -l)"

OVERALL_RC=0
idx=0
for g in "${BENCH_GROUPS[@]}"; do
  port=$((MASTER_PORT_BASE + idx))
  run_group "${g}" "${port}" || OVERALL_RC=$?
  idx=$((idx + 1))
  if [ "${idx}" -lt "${#BENCH_GROUPS[@]}" ] && [ "${COOLDOWN_SEC}" -gt 0 ]; then
    log_msg "Cooldown ${COOLDOWN_SEC}s before next group..."
    sleep "${COOLDOWN_SEC}"
  fi
done

log_msg "=== Parsing results ==="
python3 "${BENCH_DIR}/analysis/parse_baseline.py" "${OUT_DIR}" 2>&1 | tee -a "${STATUS_LOG}"
log_msg "=== ALL DONE (overall_rc=${OVERALL_RC}, summary=${OUT_DIR}/summary.md) ==="
exit "${OVERALL_RC}"
