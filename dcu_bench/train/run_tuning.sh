#!/usr/bin/env bash
# Zero-invasion Megatron-LM-das v0.19.2 tuning harness on bw45 (8x BW1000 64G, Qwen3-8B, SEQ=2048).
# Runs inside container `megatron0.19.2-dtk2610-vstitan`.
#
# Usage:
#   bash dcu_bench/train/run_tuning.sh --stage 1a
#   bash dcu_bench/train/run_tuning.sh --stage 1a --only T1A_1_tp1_distopt,T1A_2_tp2_distopt_ref
#   bash dcu_bench/train/run_tuning.sh --stage custom \
#       --case-id T1B_1_ce_te --tp 1 --mbs 1 --gbs 8 --iters 40 \
#       --extra-args "--cross-entropy-loss-fusion --cross-entropy-fusion-impl te" \
#       --extra-env "CUDA_DEVICE_MAX_CONNECTIONS=1"
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="${REPO_ROOT}/dcu_bench"
MEGATRON_ROOT="${MEGATRON_ROOT:-${REPO_ROOT}/Megatron-LM-das}"
WAIT_SCRIPT="${WAIT_SCRIPT:-${BENCH_DIR}/env/wait_for_dcu.sh}"
DATA_PATH="${DATA_PATH:-${REPO_ROOT}/data/fixed_2048/fixed_2048_qwen3_text_document}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${REPO_ROOT}/Qwen3-8B-tokenizer}"

STAGE=""
ONLY_FILTER=""
TRAIN_ITERS=""
OUT_DIR=""
SKIP_WAIT="0"
BASE_PORT="29650"

# Custom single-case parameters
CUSTOM_CASE_ID=""
CUSTOM_TP="2"
CUSTOM_MBS="1"
CUSTOM_GBS="8"
CUSTOM_EXTRA_ARGS=""
CUSTOM_EXTRA_ENV=""
CUSTOM_DESC=""
CUSTOM_NORM="RMSNorm"
CUSTOM_NO_SP="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --only) ONLY_FILTER="$2"; shift 2 ;;
    --iters) TRAIN_ITERS="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --skip-wait) SKIP_WAIT="1"; shift ;;
    --port) BASE_PORT="$2"; shift 2 ;;
    --case-id) CUSTOM_CASE_ID="$2"; shift 2 ;;
    --tp) CUSTOM_TP="$2"; shift 2 ;;
    --mbs) CUSTOM_MBS="$2"; shift 2 ;;
    --gbs) CUSTOM_GBS="$2"; shift 2 ;;
    --norm) CUSTOM_NORM="$2"; shift 2 ;;
    --no-sp) CUSTOM_NO_SP="1"; shift ;;
    --extra-args) CUSTOM_EXTRA_ARGS="$2"; shift 2 ;;
    --extra-env) CUSTOM_EXTRA_ENV="$2"; shift 2 ;;
    --desc) CUSTOM_DESC="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${STAGE}" ]]; then
  echo "Usage: $0 --stage <1a|1b|1c|1d|2|custom> [--only id1,id2] [--iters N] [--out-dir DIR]" >&2
  exit 2
fi

if [[ -z "${TRAIN_ITERS}" ]]; then
  if [[ "${STAGE}" == "2" || "${STAGE}" == "verify" ]]; then
    TRAIN_ITERS="200"
  else
    TRAIN_ITERS="40"
  fi
fi

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${BENCH_DIR}/results/tuning_stage_${STAGE}"
fi
mkdir -p "${OUT_DIR}"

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

# Verify repo cleanliness
GIT_STATUS=$(git -C "${MEGATRON_ROOT}" status --porcelain 2>/dev/null || true)
if [[ -n "${GIT_STATUS}" ]]; then
  echo "[WARN] Megatron-LM-das has uncommitted changes:"
  echo "${GIT_STATUS}"
fi

FIRST_WAIT_DONE=0
PORT_OFFSET=0

should_run() {
  local cid="$1"
  if [[ -z "${ONLY_FILTER}" ]]; then
    return 0
  fi
  [[ ",${ONLY_FILTER}," == *",${cid},"* ]]
}

wait_dcu_if_needed() {
  if [[ "${SKIP_WAIT}" == "1" ]]; then
    return 0
  fi
  if [[ "${FIRST_WAIT_DONE}" == "0" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for 8 DCUs idle (3 consecutive checks)..."
    until bash "${WAIT_SCRIPT}"; do
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] [wait_dcu] wait_for_dcu.sh exited non-zero (driver reset/transient), retrying in 15s..."
      sleep 15
    done
    FIRST_WAIT_DONE=1
  else
    # Fast safety check between back-to-back cases in the same batch (2 checks x 8s avoids inter-reset gaps)
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Quick DCU idle check before next case..."
    until REQUIRED_STREAK=2 INTERVAL_SEC=8 bash "${WAIT_SCRIPT}"; do
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] [wait_dcu] wait_for_dcu.sh exited non-zero (driver reset/transient), retrying in 15s..."
      sleep 15
    done
  fi
}

run_case() {
  local case_id="$1"
  local tp="$2"
  local mbs="$3"
  local gbs="$4"
  local norm="$5"
  local use_sp="$6"
  local extra_env="$7"
  local extra_args="$8"
  local desc="$9"

  if ! should_run "${case_id}"; then
    return 0
  fi

  wait_dcu_if_needed

  local log_file="${OUT_DIR}/${case_id}.log"
  local meta_file="${OUT_DIR}/${case_id}.meta.json"
  local port=$((BASE_PORT + PORT_OFFSET))
  PORT_OFFSET=$((PORT_OFFSET + 1))

  local sp_flag=""
  if [[ "${use_sp}" == "1" && "${tp}" -gt 1 ]]; then
    sp_flag="--sequence-parallel"
  fi

  local warmup_iters=5
  if [[ "${TRAIN_ITERS}" -lt 20 ]]; then
    warmup_iters=2
  fi

  echo "=================================================================="
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] RUN ${case_id} | TP=${tp} SP=${use_sp} MBS=${mbs} GBS=${gbs} NORM=${norm} ITERS=${TRAIN_ITERS}"
  echo "  DESC: ${desc}"
  echo "  ENV : ${extra_env:-<default>}"
  echo "  ARGS: ${extra_args:-<none>}"
  echo "  LOG : ${log_file}"
  echo "=================================================================="

  local start_ts
  start_ts=$(date +%s)

  cd "${MEGATRON_ROOT}"

  # Execute in a subshell so per-case env vars do not leak to subsequent cases
  (
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    export GPU_MAX_HW_QUEUES=4
    export NCCL_ALGO=Ring
    if [[ -n "${extra_env}" ]]; then
      for kv in ${extra_env}; do
        if [[ "${kv}" == UNSET:* ]]; then
          unset "${kv#UNSET:}"
        else
          export "${kv}"
        fi
      done
    fi

    # shellcheck disable=SC2086
    torchrun \
      --nproc_per_node=8 \
      --nnodes=1 \
      --node_rank=0 \
      --master_addr=127.0.0.1 \
      --master_port="${port}" \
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
      --normalization "${norm}" \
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
      --micro-batch-size "${mbs}" \
      --global-batch-size "${gbs}" \
      --train-iters "${TRAIN_ITERS}" \
      --lr 3.0e-4 \
      --min-lr 3.0e-5 \
      --lr-decay-style linear \
      --lr-warmup-iters "${warmup_iters}" \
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
      --tensor-model-parallel-size "${tp}" \
      --pipeline-model-parallel-size 1 \
      --context-parallel-size 1 \
      --use-distributed-optimizer \
      --overlap-grad-reduce \
      --overlap-param-gather \
      --ddp-average-in-collective \
      ${sp_flag} \
      --ckpt-format torch_dist \
      --log-interval 1 \
      --log-throughput \
      --eval-iters 0 \
      --eval-interval 10000 \
      --save-interval 10000 \
      ${extra_args}
  ) > "${log_file}" 2>&1
  local rc=$?

  local end_ts
  end_ts=$(date +%s)
  local dur=$((end_ts - start_ts))

  python3 - <<PYEOF
import json
meta = {
    "case_id": ${case_id@Q},
    "stage": ${STAGE@Q},
    "tp": int(${tp}),
    "use_sp": bool(int(${use_sp}) and int(${tp}) > 1),
    "mbs": int(${mbs}),
    "gbs": int(${gbs}),
    "seq_len": 2048,
    "norm": ${norm@Q},
    "train_iters": int(${TRAIN_ITERS}),
    "extra_env": ${extra_env@Q},
    "extra_args": ${extra_args@Q},
    "desc": ${desc@Q},
    "rc": int(${rc}),
    "duration_s": int(${dur}),
}
with open(${meta_file@Q}, "w") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
PYEOF

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE ${case_id} | rc=${rc} | duration=${dur}s"
  if [[ "${rc}" -ne 0 ]]; then
    echo "  Tail of ${log_file}:"
    tail -n 12 "${log_file}" | sed 's/^/    /'
  fi
  # Give KFD/RCCL a brief cooldown between runs
  sleep 3
}

case "${STAGE}" in
  1a)
    # Stage 1A: Parallelism & Memory Layout Baseline (Track A: GBS=8, MBS=1, SEQ=2048)
    run_case "T1A_1_tp1_distopt" \
      1 1 8 "RMSNorm" 0 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "" \
      "DP=8 TP=1 + DistOpt + overlap-grad-reduce + overlap-param-gather + ddp-avg"

    run_case "T1A_2_tp2_distopt_ref" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "" \
      "TP=2 SP + DistOpt + overlap-grad-reduce + overlap-param-gather + ddp-avg (Native TP2 ref)"

    run_case "T1A_3_tp1_bf16grad" \
      1 1 8 "RMSNorm" 0 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "--use-precision-aware-optimizer --main-grads-dtype bf16" \
      "T1A_1 + precision-aware-optimizer (main-grads bf16)"

    run_case "T1A_4_tp1_reusefp32" \
      1 1 8 "RMSNorm" 0 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "--use-optimizer-feature --reuse-fp32-param" \
      "T1A_1 + Hygon param reuse (BF16+residual)"

    run_case "T1A_5_tp2_bf16grad" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "--use-precision-aware-optimizer --main-grads-dtype bf16" \
      "T1A_2 + precision-aware-optimizer (main-grads bf16)"

    run_case "T1A_6_tp2_reusefp32" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "--use-optimizer-feature --reuse-fp32-param" \
      "T1A_2 + Hygon param reuse (BF16+residual)"
    ;;

  1b)
    # Stage 1B: Single-knob ablations on top of Stage 1A winner (T1A_5: TP=2 + SP + DistOpt + bf16 main-grads)
    BASE_1B="--use-precision-aware-optimizer --main-grads-dtype bf16"

    run_case "T1B_1_ce_te" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "${BASE_1B} --cross-entropy-loss-fusion --cross-entropy-fusion-impl te" \
      "T1A_5 + TE fused cross-entropy"

    run_case "T1B_2_ce_native" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "${BASE_1B} --cross-entropy-loss-fusion --cross-entropy-fusion-impl native" \
      "T1A_5 + native fused cross-entropy"

    run_case "T1B_3_lightop_rms" \
      2 1 8 "LightopRMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "${BASE_1B}" \
      "T1A_5 + Hygon LightopRMSNorm"

    run_case "T1B_4_manual_gc" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "${BASE_1B} --manual-gc --manual-gc-interval 100" \
      "T1A_5 + manual-gc (interval 100)"

    run_case "T1B_5_flux_tp" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "${BASE_1B} --parallel-linear-impl flux" \
      "T1A_5 + Hygon Flux TP comm-GEMM overlap"

    run_case "T1B_6_cudagraph_local" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "${BASE_1B} --cuda-graph-impl local" \
      "T1A_5 + local CUDA/HIP Graph"

    run_case "T1B_7_cudagraph_te" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "${BASE_1B} --cuda-graph-impl transformer_engine" \
      "T1A_5 + TE CUDA/HIP Graph"

    run_case "T1B_8_opt_bf16_states" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "${BASE_1B} --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16" \
      "T1A_5 + bf16 Adam states (exp_avg & exp_avg_sq)"

    run_case "T1B_9_tp_comm_overlap" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "${BASE_1B} --tp-comm-overlap" \
      "T1A_5 + TE tp-comm-overlap"

    run_case "T1B_10_conn8_ncclauto" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=8 UNSET:NCCL_ALGO" \
      "${BASE_1B}" \
      "T1A_5 + CUDA_DEVICE_MAX_CONNECTIONS=8 & NCCL_ALGO=auto"
    ;;

  1b2)
    # Stage 1B-2: Combine Stage 1B winners + test UB_SKIPMC=1, NCCL auto, HWQ=8, TP=1(conn=8), TP=4
    BASE_1B2="--use-precision-aware-optimizer --main-grads-dtype bf16 --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16 --manual-gc --manual-gc-interval 100"

    run_case "T1B2_1_combo_base" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "${BASE_1B2}" \
      "TP=2 SP + DistOpt + bf16 grads/states + manual-gc"

    run_case "T1B2_2_nccl_auto" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1B2}" \
      "T1B2_1 + NCCL_ALGO=auto (unset Ring)"

    run_case "T1B2_3_tp_overlap_ipc" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UB_SKIPMC=1" \
      "${BASE_1B2} --tp-comm-overlap" \
      "T1B2_1 + TE --tp-comm-overlap with UB_SKIPMC=1"

    run_case "T1B2_4_hwq8" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 GPU_MAX_HW_QUEUES=8" \
      "${BASE_1B2}" \
      "T1B2_1 + GPU_MAX_HW_QUEUES=8"

    run_case "T1B2_5_tp1_bf16all_conn8" \
      1 1 8 "RMSNorm" 0 \
      "CUDA_DEVICE_MAX_CONNECTIONS=8" \
      "${BASE_1B2}" \
      "TP=1 DP=8 + DistOpt + bf16 grads/states + manual-gc + MAX_CONN=8"

    run_case "T1B2_6_tp4_bf16all" \
      4 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "${BASE_1B2}" \
      "TP=4 SP DP=2 + DistOpt + bf16 grads/states + manual-gc"
    ;;

  1c)
    # Stage 1C: Track B — Peak Throughput (MBS / GBS unlocked, TP=2 vs TP=1, cheap SwiGLU recompute)
    BASE_1C="--use-precision-aware-optimizer --main-grads-dtype bf16 --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16 --manual-gc --manual-gc-interval 100"

    run_case "T1C_1_tp2_m2_g16" \
      2 2 16 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1C}" \
      "Track B: TP=2 SP, MBS=2, GBS=16 (GA=2, AC=OFF)"

    run_case "T1C_2_tp2_m2_g64" \
      2 2 64 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1C}" \
      "Track B: TP=2 SP, MBS=2, GBS=64 (GA=8, AC=OFF)"

    run_case "T1C_3_tp2_m4_g64" \
      2 4 64 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1C}" \
      "Track B: TP=2 SP, MBS=4, GBS=64 (GA=4, AC=OFF)"

    run_case "T1C_4_tp2_m4_g128" \
      2 4 128 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1C}" \
      "Track B: TP=2 SP, MBS=4, GBS=128 (GA=8, AC=OFF)"

    run_case "T1C_5_tp2_m8_g64_actrecomp" \
      2 8 64 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1C} --recompute-activation-function" \
      "Track B: TP=2 SP, MBS=8, GBS=64 (GA=2) + SwiGLU activation recompute"

    run_case "T1C_6_tp1_m1_g64" \
      1 1 64 "RMSNorm" 0 \
      "CUDA_DEVICE_MAX_CONNECTIONS=8 UNSET:NCCL_ALGO" \
      "${BASE_1C}" \
      "Track B: TP=1 DP=8, MBS=1, GBS=64 (GA=8, AC=OFF)"

    run_case "T1C_7_tp1_m2_g64" \
      1 2 64 "RMSNorm" 0 \
      "CUDA_DEVICE_MAX_CONNECTIONS=8 UNSET:NCCL_ALGO" \
      "${BASE_1C}" \
      "Track B: TP=1 DP=8, MBS=2, GBS=64 (GA=4, AC=OFF)"

    run_case "T1C_8_tp1_m2_g64_actrecomp" \
      1 2 64 "RMSNorm" 0 \
      "CUDA_DEVICE_MAX_CONNECTIONS=8 UNSET:NCCL_ALGO" \
      "${BASE_1C} --recompute-activation-function" \
      "Track B: TP=1 DP=8, MBS=2, GBS=64 (GA=4) + SwiGLU activation recompute"

    run_case "T1C_9_tp1_m4_g64_selattn" \
      1 4 64 "RMSNorm" 0 \
      "CUDA_DEVICE_MAX_CONNECTIONS=8 UNSET:NCCL_ALGO" \
      "${BASE_1C} --recompute-granularity selective --recompute-modules core_attn" \
      "Track B: TP=1 DP=8, MBS=4, GBS=64 (GA=2) + selective core_attn recompute"
    ;;

  1cd)
    # Stage 1C-2 (Track B peak push: MBS=5/6/8 & TP=1 with NCCL_ALGO=Ring) + Stage 1D (FP8 exploration)
    BASE_1CD="--use-precision-aware-optimizer --main-grads-dtype bf16 --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16 --manual-gc --manual-gc-interval 100"

    run_case "T1C2_1_tp2_m5_g120" \
      2 5 120 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1CD}" \
      "Track B: TP=2 SP, MBS=5, GBS=120 (GA=6, AC=OFF)"

    run_case "T1C2_2_tp2_m6_g120" \
      2 6 120 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1CD}" \
      "Track B: TP=2 SP, MBS=6, GBS=120 (GA=5, AC=OFF)"

    run_case "T1C2_3_tp2_m8_g128_selattn" \
      2 8 128 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1CD} --recompute-granularity selective --recompute-modules core_attn" \
      "Track B: TP=2 SP, MBS=8, GBS=128 (GA=4) + selective core_attn recompute"

    run_case "T1C2_4_tp1_m1_g128_ring" \
      1 1 128 "RMSNorm" 0 \
      "CUDA_DEVICE_MAX_CONNECTIONS=8 NCCL_ALGO=Ring" \
      "${BASE_1CD}" \
      "Track B: TP=1 DP=8, MBS=1, GBS=128 (GA=16, AC=OFF, Ring)"

    run_case "T1C2_5_tp1_m2_g128_ring" \
      1 2 128 "RMSNorm" 0 \
      "CUDA_DEVICE_MAX_CONNECTIONS=8 NCCL_ALGO=Ring" \
      "${BASE_1CD}" \
      "Track B: TP=1 DP=8, MBS=2, GBS=128 (GA=8, AC=OFF, Ring)"

    run_case "T1C2_6_tp1_m2_g128_selattn" \
      1 2 128 "RMSNorm" 0 \
      "CUDA_DEVICE_MAX_CONNECTIONS=8 NCCL_ALGO=Ring" \
      "${BASE_1CD} --recompute-granularity selective --recompute-modules core_attn" \
      "Track B: TP=1 DP=8, MBS=2, GBS=128 (GA=8, Ring) + selective core_attn recompute"

    run_case "T1D_1_fp8_blockwise" \
      2 4 128 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1CD} --fp8-format hybrid --fp8-recipe blockwise --fp8-param-gather" \
      "Stage 1D FP8: TP=2 SP, MBS=4, GBS=128 + FP8 hybrid blockwise + fp8-param-gather"

    run_case "T1D_2_fp8_tensorwise" \
      2 4 128 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1CD} --fp8-format hybrid --fp8-recipe tensorwise --fp8-param-gather" \
      "Stage 1D FP8: TP=2 SP, MBS=4, GBS=128 + FP8 hybrid tensorwise + fp8-param-gather"
    ;;

  1d2)
    # Stage 1D-2: Hygon INT8-simulated FP8 (official aibenchmark env) + --use-quantize-comm probe
    BASE_1D2="--use-precision-aware-optimizer --main-grads-dtype bf16 --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16 --manual-gc --manual-gc-interval 100"

    run_case "T1D2_1_fp8_int8sim_m4_g128" \
      2 4 128 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO NVTE_INT8_SIM_FP8=1 NVTE_INT8_SIM_FP8_TENSORWISE=1 NVTE_DISABLE_NVRTC=1" \
      "${BASE_1D2} --fp8-format hybrid --fp8-recipe tensorwise --fp8-param-gather" \
      "Stage 1D FP8: Hygon INT8-sim FP8 tensorwise + fp8-param-gather (MBS=4, GBS=128)"

    run_case "T1D2_2_bf16_qcomm_m5_g120" \
      2 5 120 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_1D2} --use-quantize-comm" \
      "Track B BF16 + --use-quantize-comm (TP=2, MBS=5, GBS=120)"
    ;;

  verify)
    # One-click cross-node verification: Native TP=2 baseline + Stage 2 champions (200 steps by default)
    BASE_S2="--use-precision-aware-optimizer --main-grads-dtype bf16 --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16 --manual-gc --manual-gc-interval 100"

    run_case "M_ref_tp2_distopt" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "" \
      "Reference Baseline (Native TP=2 SP + DistOpt, FP32 grads/states, GBS=8)"

    run_case "M_opt_A_gbs8_bf16" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_S2}" \
      "Track A Winner (GBS=8 aligned, BF16, AC=OFF): TP=2 SP + DistOpt + bf16 grads/states + manual-gc + NCCL auto"

    run_case "M_opt_B_peak_bf16" \
      2 5 120 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_S2}" \
      "Track B Winner (Peak BF16, AC=OFF): TP=2 SP, MBS=5, GBS=120 + DistOpt + bf16 grads/states + manual-gc + NCCL auto"

    run_case "M_opt_FP8_peak_int8sim" \
      2 6 120 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO NVTE_INT8_SIM_FP8=1 NVTE_INT8_SIM_FP8_TENSORWISE=1 NVTE_DISABLE_NVRTC=1" \
      "${BASE_S2} --fp8-format hybrid --fp8-recipe tensorwise --fp8-param-gather" \
      "Stage 1D FP8 Winner (Peak INT8-sim FP8, AC=OFF): TP=2 SP, MBS=6, GBS=120 + FP8 hybrid tensorwise + fp8-param-gather"
    ;;

  2)
    # Stage 2: Full 200-step official verification (Step 30-200 stats, no Profiler)
    BASE_S2="--use-precision-aware-optimizer --main-grads-dtype bf16 --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16 --manual-gc --manual-gc-interval 100"

    run_case "M_opt_A_gbs8_bf16" \
      2 1 8 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_S2}" \
      "Track A Winner (GBS=8 aligned, BF16, AC=OFF): TP=2 SP + DistOpt + bf16 grads/states + manual-gc + NCCL auto"

    run_case "M_opt_B_peak_bf16" \
      2 5 120 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO" \
      "${BASE_S2}" \
      "Track B Winner (Peak BF16, AC=OFF): TP=2 SP, MBS=5, GBS=120 + DistOpt + bf16 grads/states + manual-gc + NCCL auto"

    run_case "M_opt_FP8_peak_int8sim" \
      2 6 120 "RMSNorm" 1 \
      "CUDA_DEVICE_MAX_CONNECTIONS=1 UNSET:NCCL_ALGO NVTE_INT8_SIM_FP8=1 NVTE_INT8_SIM_FP8_TENSORWISE=1 NVTE_DISABLE_NVRTC=1" \
      "${BASE_S2} --fp8-format hybrid --fp8-recipe tensorwise --fp8-param-gather" \
      "Stage 1D FP8 Winner (Peak INT8-sim FP8, AC=OFF): TP=2 SP, MBS=6, GBS=120 + FP8 hybrid tensorwise + fp8-param-gather"
    ;;

  custom)
    if [[ -z "${CUSTOM_CASE_ID}" ]]; then
      echo "--case-id is required for --stage custom" >&2
      exit 2
    fi
    use_sp=1
    if [[ "${CUSTOM_NO_SP}" == "1" ]]; then
      use_sp=0
    fi
    run_case "${CUSTOM_CASE_ID}" \
      "${CUSTOM_TP}" "${CUSTOM_MBS}" "${CUSTOM_GBS}" "${CUSTOM_NORM}" "${use_sp}" \
      "${CUSTOM_EXTRA_ENV}" "${CUSTOM_EXTRA_ARGS}" "${CUSTOM_DESC}"
    ;;

  *)
    echo "Stage '${STAGE}' not yet populated in harness (use 1a or custom)" >&2
    exit 2
    ;;
esac

START_ITER=15
if [[ "${TRAIN_ITERS}" -ge 100 ]]; then
  START_ITER=30
fi
python3 "${BENCH_DIR}/analysis/parse_tuning.py" "${OUT_DIR}" \
  --start-iter "${START_ITER}" \
  --title "Megatron-LM-das v0.19.2 调优结果 (Stage ${STAGE})"
chmod -R a+rwX "${OUT_DIR}" 2>/dev/null || true
