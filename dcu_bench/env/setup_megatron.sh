#!/usr/bin/env bash
# Run inside the Hygon Megatron DCU container from workspace root (e.g. /workspace).
# Auto-clones Megatron-LM-das (core_v0.19.2) with submodules and runs an environment health check.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MEGATRON_REPO_URL="${MEGATRON_REPO_URL:-https://github.com/zhaobx01/Megatron-LM-das.git}"
MEGATRON_BRANCH="${MEGATRON_BRANCH:-core_v0.19.2}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${REPO_ROOT}/Megatron-LM-das}"

echo "=== [1/2] Ensuring Megatron-LM-das (${MEGATRON_BRANCH}) is cloned at ${MEGATRON_ROOT} ==="
if [ ! -d "${MEGATRON_ROOT}/.git" ]; then
  git clone --depth 1 --branch "${MEGATRON_BRANCH}" --recursive "${MEGATRON_REPO_URL}" "${MEGATRON_ROOT}"
else
  echo "Found existing Megatron-LM-das checkout at ${MEGATRON_ROOT} ($(git -C "${MEGATRON_ROOT}" rev-parse --short HEAD 2>/dev/null || true))"
  git -C "${MEGATRON_ROOT}" submodule update --init --recursive || true
fi

echo "=== [2/2] Checking container PyTorch / Transformer Engine / DCU visibility ==="
if [ -f "${MEGATRON_ROOT}/requirements/env.sh" ]; then
  # shellcheck disable=SC1090
  source "${MEGATRON_ROOT}/requirements/env.sh"
fi
export PYTHONPATH="${MEGATRON_ROOT}:${MEGATRON_ROOT}/3rdparty/Megatron-LM:${MEGATRON_ROOT}/3rdparty/Megatron-Bridge/src:${PYTHONPATH:-}"

python3 - <<'PY'
import torch
print("PyTorch:", torch.__version__, "| HIP:", torch.version.hip)
assert torch.cuda.is_available(), "No DCU devices visible via torch.cuda"
print("DCU count:", torch.cuda.device_count(), "| Device 0:", torch.cuda.get_device_name(0))
import transformer_engine
print("Transformer Engine:", getattr(transformer_engine, "__version__", "installed"))
import megatron.core
print("Megatron-Core:", getattr(megatron.core, "__version__", "installed"))
PY
echo "=== Megatron-LM-das setup & health check complete ==="
