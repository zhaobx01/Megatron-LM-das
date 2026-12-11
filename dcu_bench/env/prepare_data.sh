#!/usr/bin/env bash
# Generate deterministic SEQ=2048 dataset (fixed_2048) and preprocess to Megatron mmap (.bin/.idx).
# Usage:
#   TOKENIZER_PATH=/path/to/Qwen3-8B-tokenizer bash dcu_bench/env/prepare_data.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MEGATRON_ROOT="${MEGATRON_ROOT:-${REPO_ROOT}/Megatron-LM-das}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/fixed_2048}"
OUT_PREFIX="${DATA_PREFIX:-${DATA_DIR}/fixed_2048_qwen3}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${REPO_ROOT}/Qwen3-8B-tokenizer}"
WORKERS="${WORKERS:-8}"

if [[ ! -d "${TOKENIZER_PATH}" ]]; then
  echo "ERROR: TOKENIZER_PATH not found: ${TOKENIZER_PATH}" >&2
  echo "Please place Qwen3-8B tokenizer files at ${REPO_ROOT}/Qwen3-8B-tokenizer or export TOKENIZER_PATH=/path/to/tokenizer" >&2
  exit 2
fi

mkdir -p "${DATA_DIR}"
JSONL_FILE="${DATA_DIR}/fixed_2048.jsonl"

if [[ ! -f "${JSONL_FILE}" ]]; then
  echo "=== [1/2] Generating deterministic exact-2049-token JSONL -> ${JSONL_FILE} ==="
  python3 - "${TOKENIZER_PATH}" "${JSONL_FILE}" <<'PY'
import json, random, sys
from pathlib import Path
from transformers import AutoTokenizer

tok_dir, out_file = sys.argv[1], Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
words = [
    "apple", "river", "stone", "cloud", "light", "music", "ocean", "paper",
    "plant", "radio", "scale", "table", "train", "water", "world", "earth",
    "field", "glass", "green", "heart", "house", "image", "level", "metal",
    "model", "night", "north", "order", "paint", "phase", "place", "point",
]
rng = random.Random(20261203)
target = 2049
base_docs = []
for _ in range(64):
    raw = " ".join(rng.choices(words, k=1600))
    ids = tok.encode(raw, add_special_tokens=False)
    while len(ids) < target:
        raw += " " + " ".join(rng.choices(words, k=400))
        ids = tok.encode(raw, add_special_tokens=False)
    text = tok.decode(ids[:target], skip_special_tokens=True)
    re_ids = tok.encode(text, add_special_tokens=False)
    while len(re_ids) < target:
        text += " a"
        re_ids = tok.encode(text, add_special_tokens=False)
    while len(re_ids) > target:
        text = text[:-1]
        re_ids = tok.encode(text, add_special_tokens=False)
    assert len(re_ids) == target
    base_docs.append(text)

with open(out_file, "w", encoding="utf-8") as f:
    for i in range(2000):
        f.write(json.dumps({"text": base_docs[i % len(base_docs)]}) + "\n")
print(f"Generated 2000 docs (64 unique, {target} tok/doc) -> {out_file}")
PY
else
  echo "Found existing JSONL: ${JSONL_FILE}"
fi

if [[ ! -f "${OUT_PREFIX}_text_document.bin" || ! -f "${OUT_PREFIX}_text_document.idx" ]]; then
  echo "=== [2/2] Preprocessing JSONL -> Megatron mmap (${OUT_PREFIX}_text_document.{bin,idx}) ==="
  PREPROC="${MEGATRON_ROOT}/3rdparty/Megatron-LM/tools/preprocess_data.py"
  if [[ ! -f "${PREPROC}" ]]; then
    PREPROC="${MEGATRON_ROOT}/tools/preprocess_data.py"
  fi
  export PYTHONPATH="${MEGATRON_ROOT}:${MEGATRON_ROOT}/3rdparty/Megatron-LM:${MEGATRON_ROOT}/3rdparty/Megatron-Bridge/src:${PYTHONPATH:-}"
  python3 "${PREPROC}" \
    --input "${JSONL_FILE}" \
    --output-prefix "${OUT_PREFIX}" \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model "${TOKENIZER_PATH}" \
    --workers "${WORKERS}" \
    --append-eod
else
  echo "Found existing Megatron mmap dataset: ${OUT_PREFIX}_text_document.{bin,idx}"
fi
echo "=== Data preparation complete ==="
