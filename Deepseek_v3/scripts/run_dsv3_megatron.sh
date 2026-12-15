#!/usr/bin/env bash
# Unified Megatron-LM-das (v0.19.2) runner for DeepSeek-V3 671B reduced-layer
# baseline experiments (aligned with TorchTitan v0.4.0 on 8x BW1000 64G).
#
# Usage (inside container `megatron-v01921204-dcu`):
#   bash /workspace/Deepseek_v3/scripts/run_dsv3_megatron.sh --mode bench --config b1
#   bash /workspace/Deepseek_v3/scripts/run_dsv3_megatron.sh --mode bench --config b2
#   bash /workspace/Deepseek_v3/scripts/run_dsv3_megatron.sh --mode bench --config b3
#   bash /workspace/Deepseek_v3/scripts/run_dsv3_megatron.sh --mode bench --config b4
#   (also supports legacy config names such as stage_a_bf16mom_mbs1, 3d1m_t1, 3d2m_t1_tp2)
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DSV3_ROOT="${REPO_ROOT}/Deepseek_v3"
MEGATRON_ROOT="${MEGATRON_ROOT:-${REPO_ROOT}/Megatron-LM-das}"
WAIT_SCRIPT="${REPO_ROOT}/dcu_bench/env/wait_for_dcu.sh"
LAUNCHER="${DSV3_ROOT}/patches/launch_megatron_dsv3.py"
DATA_PATH="${DSV3_ROOT}/datasets/c4_test_text_document"
TOKENIZER_PATH="${DSV3_ROOT}/datasets/tokenizer"
PARSE_SCRIPT="${DSV3_ROOT}/tools/parse_megatron_baseline.py"
ANALYZE_PROF="${DSV3_ROOT}/tools/analyze_8rank_profile.py"

MODE=""
CONFIG_NAME=""
STEPS_OVERRIDE=""
MASTER_PORT="${MASTER_PORT:-29710}"
GATE_INTERVAL_SEC="${GATE_INTERVAL_SEC:-15}"
GATE_REQUIRED_STREAK="${GATE_REQUIRED_STREAK:-2}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)   MODE="$2"; shift 2 ;;
    --config) CONFIG_NAME="$2"; shift 2 ;;
    --steps)  STEPS_OVERRIDE="$2"; shift 2 ;;
    --port)   MASTER_PORT="$2"; shift 2 ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${MODE}" || -z "${CONFIG_NAME}" ]]; then
  echo "Usage: $0 --mode <smoke|bench|profile> --config <b1|b2|b3|b4> [--steps N] [--port P]" >&2
  exit 2
fi

# Map unified B1-B4 (and legacy) aliases to the 4 canonical baseline configs
case "${CONFIG_NAME}" in
  b1|B1|stage_a|stage_a_bf16mom_mbs1) CONFIG_NAME="b1_1d1m_256e" ;;
  b2|B2|stage_b|stage_b_bf16mom)      CONFIG_NAME="b2_1d7m_32e" ;;
  b3|B3|3d1m_t1)                      CONFIG_NAME="b3_3d1m_256e" ;;
  b4|B4|3d2m_t1_tp2)                  CONFIG_NAME="b4_3d2m_256e" ;;
esac

CFG_FILE="${DSV3_ROOT}/configs/${CONFIG_NAME}.env"
if [[ ! -f "${CFG_FILE}" ]]; then
  echo "Config not found: ${CFG_FILE}" >&2
  exit 2
fi
# shellcheck disable=SC1090
source "${CFG_FILE}"
TP="${TP:-1}"
SP="${SP:-0}"

if [[ "${MODE}" == "smoke" ]]; then
  TRAIN_ITERS="${STEPS_OVERRIDE:-10}"
elif [[ "${MODE}" == "bench" ]]; then
  TRAIN_ITERS="${STEPS_OVERRIDE:-200}"
elif [[ "${MODE}" == "profile" ]]; then
  TRAIN_ITERS="${STEPS_OVERRIDE:-16}"
else
  echo "Invalid mode: ${MODE}" >&2
  exit 2
fi

# Wait for 8 DCUs idle
if [[ "${SKIP_PREFLIGHT:-0}" != "1" ]]; then
  echo "[run_dsv3_megatron] Waiting for 8 DCUs idle before ${MODE}/${CASE_NAME}..."
  INTERVAL_SEC="${GATE_INTERVAL_SEC}" REQUIRED_STREAK="${GATE_REQUIRED_STREAK}" MAX_MEM_PCT=1 \
    bash "${WAIT_SCRIPT}"
fi

source /opt/dtk/env.sh
source "${MEGATRON_ROOT}/requirements/env.sh"

ulimit -s 8192
export MEGATRON_ROOT
export PYTHONPATH="${MEGATRON_ROOT}:${MEGATRON_ROOT}/3rdparty/Megatron-LM:${MEGATRON_ROOT}/3rdparty/Megatron-Bridge/src"
export PYTORCH_ALLOC_CONF="expandable_segments:False"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export GPU_MAX_HW_QUEUES=4
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NVTE_USE_HIPBLASLT_GROUPEDGEMM=1
export MEGATRON_LAUNCH_BACKEND="torchrun"
# Keep RCCL/HIP debug logging off for clean baseline measurement
unset NCCL_DEBUG NCCL_DEBUG_SUBSYS AMD_LOG_LEVEL HIP_TRACE_API

TS="$(date '+%Y%m%d_%H%M%S')"
RUN_ID="${CASE_NAME}_${MODE}_${TS}"
LOG_DIR="${DSV3_ROOT}/logs/${MODE}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${RUN_ID}.log"
META_FILE="${LOG_DIR}/${RUN_ID}.meta.json"
CMD_FILE="${LOG_DIR}/${RUN_ID}.cmd.txt"

MODEL_ARGS=(
  --use-mcore-models
  --transformer-impl transformer_engine
  --disable-bias-linear
  --seq-length 2048
  --max-position-embeddings 2048
  --num-layers "${NUM_LAYERS}"
  --moe-layer-freq "${MOE_LAYER_FREQ}"
  --hidden-size 7168
  --ffn-hidden-size 18432
  --num-attention-heads 128
  --kv-channels 128
  --init-method-std 0.02
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --position-embedding-type rope
  --swiglu
  --untie-embeddings-and-output-weights
  --rotary-base 10000
  --rotary-scaling-factor 40
  --mscale 1.0
  --mscale-all-dim 1.0
  --use-flash-attn
  --multi-latent-attention
  --qk-layernorm
  --q-lora-rank 1536
  --kv-lora-rank 512
  --qk-head-dim 128
  --qk-pos-emb-head-dim 64
  --v-head-dim 128
  --padded-vocab-size 129280
  --no-create-attention-mask-in-dataloader
)

MOE_ARGS=(
  --num-experts "${NUM_EXPERTS}"
  --moe-ffn-hidden-size 2048
  --moe-shared-expert-intermediate-size 2048
  --moe-router-topk 8
  --moe-router-group-topk 4
  --moe-router-num-groups 8
  --moe-router-topk-scaling-factor 2.5
  --moe-router-dtype fp32
  --moe-router-pre-softmax
  --moe-router-score-function sigmoid
  --moe-router-load-balancing-type seq_aux_loss
  --moe-aux-loss-coeff 1e-3
  --moe-token-dispatcher-type alltoall
  --moe-grouped-gemm
)

PARALLEL_ARGS=(
  --tensor-model-parallel-size "${TP}"
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size "${EP}"
  --expert-tensor-parallel-size 1
  --use-distributed-optimizer
)
if [[ "${SP}" == "1" ]]; then
  PARALLEL_ARGS+=(--sequence-parallel)
fi

OPT_PRECISION_ARGS=()
if [[ "${USE_BF16_MOMENTS}" == "1" ]]; then
  OPT_PRECISION_ARGS+=(
    --use-precision-aware-optimizer
    --main-grads-dtype fp32
    --main-params-dtype fp32
    --exp-avg-dtype bf16
    --exp-avg-sq-dtype bf16
  )
fi

RECOMPUTE_ARGS=()
if [[ "${RECOMPUTE_MODE}" == "full" ]]; then
  RECOMPUTE_ARGS+=(
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
  )
elif [[ "${RECOMPUTE_MODE}" == "selective" ]]; then
  RECOMPUTE_ARGS+=(
    --recompute-granularity selective
    --recompute-modules moe_act
  )
fi

TRAIN_ARGS=(
  --bf16
  --micro-batch-size "${MBS}"
  --global-batch-size "${GBS}"
  --train-iters "${TRAIN_ITERS}"
  --lr 2.2e-4
  --min-lr 0.0
  --lr-warmup-iters 2
  --lr-decay-style linear
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.95
  --clip-grad 1.0
  --num-workers 2
  --ckpt-format torch
)

DATA_ARGS=(
  --tokenizer-type HuggingFaceTokenizer
  --tokenizer-model "${TOKENIZER_PATH}"
  --data-path "${DATA_PATH}"
  --split 99,1,0
)

LOG_ARGS=(
  --log-interval 1
  --log-throughput
  --eval-iters 0
  --eval-interval 10000
  --save-interval 10000
)

PROF_ARGS=()
TRACE_RUN_DIR=""
if [[ "${MODE}" == "profile" ]]; then
  TRACE_RUN_DIR="${DSV3_ROOT}/traces/${RUN_ID}"
  mkdir -p "${TRACE_RUN_DIR}/tb"
  PROF_ARGS+=(
    --profile
    --profile-ranks 0 1 2 3 4 5 6 7
    --profile-step-start 14
    --profile-step-end 15
    --profile-dir "${TRACE_RUN_DIR}"
    --use-pytorch-profiler
    --tensorboard-dir "${TRACE_RUN_DIR}/tb"
  )
fi

FULL_CMD=(
  torchrun
  --nproc_per_node=8
  --nnodes=1
  --node_rank=0
  --master_addr=127.0.0.1
  --master_port="${MASTER_PORT}"
  "${LAUNCHER}"
  "${MODEL_ARGS[@]}"
  "${MOE_ARGS[@]}"
  "${PARALLEL_ARGS[@]}"
  "${OPT_PRECISION_ARGS[@]}"
  "${RECOMPUTE_ARGS[@]}"
  "${TRAIN_ARGS[@]}"
  "${DATA_ARGS[@]}"
  "${LOG_ARGS[@]}"
  "${PROF_ARGS[@]}"
)

printf '%s\n' "${FULL_CMD[*]}" > "${CMD_FILE}"

echo "=================================================================="
echo "[$(date '+%Y-%m-%d %H:%M:%S')] RUN Megatron ${CASE_NAME} (mode=${MODE}, iters=${TRAIN_ITERS})"
echo "  config=${CFG_FILE}"
echo "  log=${LOG_FILE}"
echo "=================================================================="

t0=$(date +%s)
(
  cd "${MEGATRON_ROOT}"
  "${FULL_CMD[@]}"
) > "${LOG_FILE}" 2>&1
rc=$?
t1=$(date +%s)
dur=$((t1 - t0))

python3 - "${META_FILE}" "${CASE_NAME}" "${CONFIG_NAME}" "${MODE}" \
  "${NUM_LAYERS}" "${MOE_LAYER_FREQ}" "${NUM_EXPERTS}" "${MBS}" "${GBS}" "${EP}" \
  "${USE_BF16_MOMENTS}" "${RECOMPUTE_MODE}" "${TRAIN_ITERS}" "${rc}" "${dur}" \
  "${LOG_FILE}" "${TRACE_RUN_DIR}" <<'PYEOF'
import json
import sys

(
    meta_path, case_name, config_name, mode,
    num_layers, moe_layer_freq, num_experts, mbs, gbs, ep,
    use_bf16_mom, recompute_mode, train_iters, rc, dur,
    log_file, trace_dir,
) = sys.argv[1:]
meta = {
    "case_id": case_name,
    "config_name": config_name,
    "mode": mode,
    "num_layers": int(num_layers),
    "moe_layer_freq": moe_layer_freq,
    "num_experts": int(num_experts),
    "mbs": int(mbs),
    "gbs": int(gbs),
    "seq_len": 2048,
    "tokens_per_rank": (int(gbs) * 2048) // 8,
    "ep": int(ep),
    "use_bf16_moments": bool(int(use_bf16_mom)),
    "recompute_mode": recompute_mode,
    "steps": int(train_iters),
    "num_gpus": 8,
    "rc": int(rc),
    "duration_s": int(dur),
    "log": log_file,
    "trace_dir": trace_dir,
}
with open(meta_path, "w") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
PYEOF

if [[ "${rc}" -eq 0 ]]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE ${CASE_NAME} (${MODE}) rc=0 in ${dur}s"
  if [[ "${MODE}" == "profile" && -n "${TRACE_RUN_DIR}" && -f "${ANALYZE_PROF}" ]]; then
    # Move any hcu_megatron default trace_rank*_step*.json if dropped in MEGATRON_ROOT
    mv "${MEGATRON_ROOT}"/trace_rank*_step*.json* "${TRACE_RUN_DIR}/" 2>/dev/null || true
    local_trace_dir="${TRACE_RUN_DIR}"
    if [[ -d "${TRACE_RUN_DIR}/torch_profile" ]]; then
      local_trace_dir="${TRACE_RUN_DIR}/torch_profile"
    fi
    echo "[run_dsv3_megatron] Analyzing 8-rank profiler traces in ${local_trace_dir}..."
    python3 "${ANALYZE_PROF}" --trace-dir "${local_trace_dir}" --out-dir "${TRACE_RUN_DIR}" || true
  fi
else
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED ${CASE_NAME} (${MODE}) rc=${rc} in ${dur}s"
  grep -aE "OutOfMemoryError|HIP out of memory|AssertionError|RuntimeError|ValueError|Traceback" "${LOG_FILE}" | tail -10 | sed 's/^/    /'
fi

if [[ -f "${PARSE_SCRIPT}" ]]; then
  python3 "${PARSE_SCRIPT}" --logs-dir "${DSV3_ROOT}/logs" --out-dir "${DSV3_ROOT}/results" || true
fi

exit "${rc}"
