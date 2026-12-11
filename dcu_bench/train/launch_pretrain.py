#!/usr/bin/env python3
"""Zero-invasion launcher for Megatron-LM-das pretrain_gpt.py.

Supports:
  1. Injecting PyTorch FSDP2 MixedPrecisionPolicy (e.g., reduce_dtype=fp32) into
     torch.distributed.fsdp.fully_shard via env var MEGATRON_FSDP2_REDUCE_DTYPE
     without modifying the Megatron-LM-das repository.
  2. Printing exact rank-0 peak reserved & allocated GPU memory (GiB) at exit,
     matching TorchTitan's max_memory_reserved reporting metric.
"""

import atexit
import os
from pathlib import Path
import runpy
import sys


def _install_fsdp2_mp_patch() -> None:
    mode = os.environ.get("MEGATRON_FSDP2_REDUCE_DTYPE", "none").strip().lower()
    if mode in ("", "none", "default"):
        return

    import torch
    import torch.distributed.fsdp as fsdp_mod
    from torch.distributed.fsdp import MixedPrecisionPolicy

    dtype_map = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if mode not in dtype_map:
        raise ValueError(
            f"Unsupported MEGATRON_FSDP2_REDUCE_DTYPE={mode!r} "
            f"(expected one of: none, fp32, bf16)"
        )

    reduce_dtype = dtype_map[mode]
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=reduce_dtype,
    )

    orig_fully_shard = fsdp_mod.fully_shard
    logged = {"done": False}

    def patched_fully_shard(*args, **kwargs):
        if "mp_policy" not in kwargs or kwargs["mp_policy"] is None:
            kwargs["mp_policy"] = mp_policy
        if not logged["done"] and int(os.environ.get("RANK", "0")) == 0:
            print(
                f"[BENCH_FSDP2_PATCH] Injected mp_policy into fully_shard: {kwargs['mp_policy']}",
                flush=True,
            )
            logged["done"] = True
        return orig_fully_shard(*args, **kwargs)

    fsdp_mod.fully_shard = patched_fully_shard
    if hasattr(fsdp_mod, "_fully_shard") and hasattr(fsdp_mod._fully_shard, "fully_shard"):
        fsdp_mod._fully_shard.fully_shard = patched_fully_shard


def _register_memory_summary() -> None:
    def _print_mem():
        try:
            import torch

            if torch.cuda.is_available() and int(os.environ.get("RANK", "0")) == 0:
                reserved_gib = torch.cuda.max_memory_reserved() / (1024**3)
                allocated_gib = torch.cuda.max_memory_allocated() / (1024**3)
                print(
                    f"[BENCH_MEM_SUMMARY] rank=0 "
                    f"max_memory_reserved_gib={reserved_gib:.2f} "
                    f"max_memory_allocated_gib={allocated_gib:.2f}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[BENCH_MEM_SUMMARY] failed: {exc}", flush=True)

    atexit.register(_print_mem)


def main() -> None:
    megatron_root = os.environ.get("MEGATRON_ROOT", str(Path(__file__).resolve().parents[2] / "Megatron-LM-das"))
    pretrain_script = os.path.join(megatron_root, "pretrain_gpt.py")

    if megatron_root not in sys.path:
        sys.path.insert(0, megatron_root)

    _install_fsdp2_mp_patch()
    _register_memory_summary()

    sys.argv = [pretrain_script, *sys.argv[1:]]
    runpy.run_path(pretrain_script, run_name="__main__")


if __name__ == "__main__":
    main()
