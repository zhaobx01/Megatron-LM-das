#!/usr/bin/env python3
"""Analyze a Megatron-LM-das PyTorch Profiler Chrome trace (ProfilerStep#34) using the same breakdown as M1."""

import argparse
import json
from pathlib import Path


def merge_intervals(intervals):
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def classify_op(name: str):
    low = name.lower()
    if any(k in low for k in ("rccl", "nccl", "allreduce", "allgather", "reducescatter", "all_gather", "reduce_scatter", "all_reduce", "broadcastkernel", "sendrecv")):
        return "comm"
    if any(k in low for k in ("cijk_", "gemm", "hipblas", "rocblas", "cublas", "matmul")):
        return "gemm_linear"
    if any(k in low for k in ("flash", "fmha", "ck_tile", "attn_fwd", "attn_bwd")):
        return "flash_attention_fwd+bwd"
    if "rmsnorm" in low or "rms_norm" in low or "lightop_rms" in low or "layernorm" in low:
        return "rms_norm_fwd+bwd"
    if "rope" in low or "rotary" in low:
        return "te_fused_rope_fwd+bwd"
    if "triton" in low:
        return "triton_fused_kernels"
    if "adam" in low or "multi_tensor_l2norm" in low or "multi_tensor_scale" in low or "multi_tensor_apply" in low or "clip_grad" in low or "amp_unscale" in low:
        return "optimizer_and_gradclip"
    if "cross_entropy" in low or "nll_loss" in low or "softmax" in low:
        return "cross_entropy_and_softmax"
    if "swiglu" in low or "silu" in low or "act_lu" in low:
        return "swiglu_activation"
    if "memcpy" in low or "memset" in low or "copy_kernel" in low or "direct_copy" in low or "unrolled_elementwise" in low:
        return "copy_and_elementwise"
    return "other_compute"


def analyze_trace(trace_path: Path, step_name: str = "ProfilerStep#34") -> dict:
    data = json.loads(trace_path.read_text(errors="replace"))
    events = data.get("traceEvents", [])

    # Find CPU ProfilerStep window
    step_ev = None
    for ev in events:
        if ev.get("ph") == "X" and ev.get("name", "").startswith(step_name):
            step_ev = ev
            break
    if step_ev is None:
        # Fallback: pick the second ProfilerStep if available
        steps = [ev for ev in events if ev.get("ph") == "X" and ev.get("name", "").startswith("ProfilerStep#")]
        steps.sort(key=lambda e: e.get("ts", 0))
        if not steps:
            raise RuntimeError(f"No ProfilerStep event found in {trace_path}")
        step_ev = steps[min(1, len(steps) - 1)]
        step_name = step_ev["name"]

    step_start = step_ev["ts"]
    step_end = step_start + step_ev["dur"]
    cpu_step_ms = step_ev["dur"] / 1000.0

    # Map GPU kernels launched within [step_start, step_end] using external id or timestamp overlap
    gpu_cats = {"kernel", "gpu_memcpy", "gpu_memset", "Kernel", "Memcpy", "Memset"}
    compute_iv = []
    comm_iv = []
    all_gpu_iv = []
    op_ms = {}
    op_cnt = {}

    # Prefer correlation via flow/ts: include GPU kernels whose start is inside [step_start, step_end + small_slack]
    # or overlap [step_start, step_end]
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = ev.get("cat", "")
        if cat not in gpu_cats:
            continue
        ts = ev.get("ts", 0)
        dur = ev.get("dur", 0)
        if dur <= 0:
            continue
        te = ts + dur
        if te < step_start or ts > step_end:
            continue
        # Clip to step window for clean union
        cs = max(ts, step_start)
        ce = min(te, step_end)
        if ce <= cs:
            continue

        all_gpu_iv.append((cs, ce))
        cls = classify_op(ev.get("name", ""))
        if cls == "comm":
            comm_iv.append((cs, ce))
        else:
            compute_iv.append((cs, ce))
        op_ms[cls] = op_ms.get(cls, 0.0) + (ce - cs) / 1000.0
        op_cnt[cls] = op_cnt.get(cls, 0) + 1

    gpu_window_ms = (max(e for _, e in all_gpu_iv) - min(s for s, _ in all_gpu_iv)) / 1000.0 if all_gpu_iv else 0.0
    gpu_busy_ms = merge_intervals(all_gpu_iv) / 1000.0
    compute_union_ms = merge_intervals(compute_iv) / 1000.0
    comm_union_ms = merge_intervals(comm_iv) / 1000.0
    exposed_comm_ms = max(0.0, gpu_busy_ms - compute_union_ms)
    idle_ms = max(0.0, gpu_window_ms - gpu_busy_ms)

    return {
        "step_profiled": f"{step_name} (rank0)",
        "trace_file": str(trace_path),
        "cpu_step_ms": round(cpu_step_ms, 2),
        "gpu_window_ms": round(gpu_window_ms, 2),
        "gpu_busy_ms": round(gpu_busy_ms, 2),
        "gpu_idle_ms": round(idle_ms, 2),
        "compute_union_ms": round(compute_union_ms, 2),
        "comm_union_ms": round(comm_union_ms, 2),
        "exposed_comm_ms": round(exposed_comm_ms, 2),
        "top_ops_ms": {k: round(v, 2) for k, v in sorted(op_ms.items(), key=lambda kv: -kv[1])},
        "top_ops_cnt": {k: op_cnt[k] for k in sorted(op_ms.keys(), key=lambda k: -op_ms[k])},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_path", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--step", type=str, default="ProfilerStep#34")
    args = parser.parse_args()

    res = analyze_trace(args.trace_path, args.step)
    out_text = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(out_text + "\n")
    print(out_text)


if __name__ == "__main__":
    main()
