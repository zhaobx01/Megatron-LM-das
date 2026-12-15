#!/usr/bin/env python3
"""Zero-invasion launcher for Megatron-LM-das DeepSeek-V3 baseline runs.

Responsibilities:
  1. Launch Megatron-LM-das/pretrain_gpt.py without modifying upstream source.
  2. At exit, report exact peak reserved & allocated HBM (GiB) per rank so
     memory measurements align 1:1 with TorchTitan's max_memory_reserved metric.
  3. Serve as the single traceable hook point if any DCU compatibility patch is
     later required (none enabled by default).
"""

from __future__ import annotations

import atexit
import os
import runpy
import sys
from pathlib import Path


def _register_memory_summary() -> None:
    def _print_mem() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                rank = int(os.environ.get("RANK", "0"))
                reserved_gib = torch.cuda.max_memory_reserved() / (1024**3)
                allocated_gib = torch.cuda.max_memory_allocated() / (1024**3)
                total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                pct = 100.0 * reserved_gib / total_gib if total_gib > 0 else 0.0
                print(
                    f"[BENCH_MEM_SUMMARY] rank={rank} "
                    f"max_memory_reserved_gib={reserved_gib:.2f} ({pct:.2f}%) "
                    f"max_memory_allocated_gib={allocated_gib:.2f}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[BENCH_MEM_SUMMARY] failed: {exc}", flush=True)

    atexit.register(_print_mem)


def main() -> None:
    megatron_root = os.environ.get(
        "MEGATRON_ROOT",
        str(Path(__file__).resolve().parents[2] / "Megatron-LM-das"),
    )
    pretrain_script = os.path.join(megatron_root, "pretrain_gpt.py")
    if megatron_root not in sys.path:
        sys.path.insert(0, megatron_root)

    _register_memory_summary()
    sys.argv = [pretrain_script, *sys.argv[1:]]
    runpy.run_path(pretrain_script, run_name="__main__")


if __name__ == "__main__":
    main()
