#!/usr/bin/env python3
"""Unified 8-rank PyTorch Profiler Chrome trace analyzer (Megatron & TorchTitan).

Supports both Megatron (`rank-{0..7}.json.gz`) and TorchTitan (`rank{0..7}_trace.json.gz`),
correlating RCCL kernels (`ncclDevKernel_Generic_*`) via `record_param_comms` External ID
and identifying DCU Grouped GEMM (`_GG_` / `UserArgs` / `aten::_grouped_mm`), regular GEMM,
FlashAttention, EP All-to-All, DistOpt/FSDP AllGather & ReduceScatter, overlap, GPU bubble,
CPU scheduling/sync, and hipFree/hipMalloc allocator overhead.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def _open_trace(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def _total_dur(intervals: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in _merge_intervals(intervals))


def _intersect_dur(
    a: list[tuple[float, float]], b: list[tuple[float, float]]
) -> float:
    ma = _merge_intervals(a)
    mb = _merge_intervals(b)
    i = j = 0
    total = 0.0
    while i < len(ma) and j < len(mb):
        s = max(ma[i][0], mb[j][0])
        e = min(ma[i][1], mb[j][1])
        if e > s:
            total += e - s
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return total


def _classify_kernel(name: str, collective_name: str = "", cpu_op_name: str = "") -> str:
    low = name.lower()
    coll = collective_name.lower()
    op = cpu_op_name.lower()

    if coll or any(k in low for k in ("rccl", "nccl", "alltoall", "all_to_all", "allgather", "all_gather", "reducescatter", "reduce_scatter", "allreduce", "all_reduce", "sendrecv", "broadcast")):
        target = coll if coll else low
        if any(k in target for k in ("alltoall", "all_to_all", "sendrecv")):
            return "comm_ep_alltoall"
        if any(k in target for k in ("allgather", "all_gather")):
            return "comm_allgather"
        if any(k in target for k in ("reducescatter", "reduce_scatter")):
            return "comm_reducescatter"
        if any(k in target for k in ("allreduce", "all_reduce")):
            return "comm_allreduce"
        return "comm_other"
    if "_grouped_mm" in op or "grouped" in op or "_gg_" in low or "grouped" in low or "gmm" in low:
        return "compute_grouped_gemm"
    if any(k in low for k in ("gemm", "cijk_", "rocblas", "hipblas", "tensile", "cutlass", "ck_tile", "splitk", "matmul")):
        return "compute_gemm"
    if any(k in low for k in ("flash", "fmha", "sdpa", "attention")):
        return "compute_attention"
    if any(k in low for k in ("adam", "optimizer")):
        return "compute_optimizer"
    if any(k in low for k in ("memcpy", "memset")):
        return "memory_copy"
    return "compute_elementwise_other"


def analyze_rank_trace(trace_path: Path, rank: int) -> dict:
    data = _open_trace(trace_path)
    events = data.get("traceEvents", [])

    prof_steps = []
    for ev in events:
        if ev.get("ph") == "X" and str(ev.get("name", "")).startswith("ProfilerStep#"):
            ts = float(ev.get("ts", 0.0))
            dur = float(ev.get("dur", 0.0))
            if dur > 0:
                prof_steps.append((ts, ts + dur, ev["name"]))

    if prof_steps:
        step_start, step_end, step_name = max(prof_steps, key=lambda x: x[1] - x[0])
    else:
        xs = [(float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in events if e.get("ph") == "X" and float(e.get("dur", 0)) > 0]
        if not xs:
            return {"rank": rank, "error": "no duration events"}
        step_start = min(s for s, _ in xs)
        step_end = max(e for _, e in xs)
        step_name = "full_trace"

    step_wall_us = step_end - step_start

    ext_collective: dict[int, str] = {}
    ext_cpu_op: dict[int, str] = {}
    for ev in events:
        if ev.get("ph") != "X":
            continue
        args = ev.get("args") or {}
        eid = args.get("External id")
        if eid is None:
            continue
        ename = str(ev.get("name", ""))
        if ename == "record_param_comms" and "Collective name" in args:
            ext_collective[eid] = str(args["Collective name"])
        elif ev.get("cat") == "cpu_op" and eid not in ext_cpu_op:
            ext_cpu_op[eid] = ename

    gpu_all: list[tuple[float, float]] = []
    gpu_compute: list[tuple[float, float]] = []
    gpu_comm: list[tuple[float, float]] = []
    gpu_memcpy: list[tuple[float, float]] = []

    cat_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    cat_sum_us: dict[str, float] = defaultdict(float)
    cat_count: dict[str, int] = defaultdict(int)

    gemm_op_shapes: dict[str, list[float]] = defaultdict(list)
    cpu_launch_us = 0.0
    cpu_launch_calls = 0
    cpu_sync_us = 0.0
    cpu_sync_calls = 0
    cpu_alloc_us = 0.0
    cpu_alloc_calls = 0

    bwd_intervals: list[tuple[float, float]] = []
    opt_intervals: list[tuple[float, float]] = []

    for ev in events:
        if ev.get("ph") != "X":
            continue
        ts = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0))
        if dur <= 0:
            continue
        end = ts + dur
        if end <= step_start or ts >= step_end:
            continue
        cs = max(ts, step_start)
        ce = min(end, step_end)
        cdur = ce - cs

        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        low_name = name.lower()

        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu_all.append((cs, ce))
            if cat in ("gpu_memcpy", "gpu_memset"):
                ktype = "memory_copy"
                gpu_memcpy.append((cs, ce))
            else:
                eid = (ev.get("args") or {}).get("External id")
                coll_name = ext_collective.get(eid, "") if eid is not None else ""
                op_name = ext_cpu_op.get(eid, "") if eid is not None else ""
                ktype = _classify_kernel(name, collective_name=coll_name, cpu_op_name=op_name)
                if ktype.startswith("comm_"):
                    gpu_comm.append((cs, ce))
                elif ktype == "memory_copy":
                    gpu_memcpy.append((cs, ce))
                else:
                    gpu_compute.append((cs, ce))
            cat_intervals[ktype].append((cs, ce))
            cat_sum_us[ktype] += cdur
            cat_count[ktype] += 1

        elif cat in ("cuda_runtime", "hip_runtime", "runtime"):
            if "launch" in low_name:
                cpu_launch_us += cdur
                cpu_launch_calls += 1
            elif "synchronize" in low_name or "sync" in low_name:
                cpu_sync_us += cdur
                cpu_sync_calls += 1
            elif low_name in ("hipfree", "hipmalloc", "cudafree", "cudamalloc"):
                cpu_alloc_us += cdur
                cpu_alloc_calls += 1

        elif cat == "cpu_op":
            if low_name in ("aten::mm", "aten::addmm", "aten::bmm", "aten::matmul", "aten::_grouped_mm") or "grouped_gemm" in low_name or "te_gemm" in low_name:
                dims = (ev.get("args") or {}).get("Input Dims")
                key = f"{name} {dims}" if dims else name
                gemm_op_shapes[key].append(cdur)
            if "autograd::engine::evaluate_function" in low_name or low_name.startswith("backward"):
                bwd_intervals.append((cs, ce))
            if "optimizer.step" in low_name or "adam" in low_name:
                opt_intervals.append((cs, ce))

    bwd_merged = _merge_intervals(bwd_intervals)
    opt_merged = _merge_intervals(opt_intervals)
    bwd_wall_us = (bwd_merged[-1][1] - bwd_merged[0][0]) if bwd_merged else 0.0
    opt_wall_us = (opt_merged[-1][1] - opt_merged[0][0]) if opt_merged else 0.0
    fwd_wall_us = (bwd_merged[0][0] - step_start) if bwd_merged else max(0.0, step_wall_us - opt_wall_us)

    all_gpu_busy_us = _total_dur(gpu_all)
    comp_busy_us = _total_dur(gpu_compute)
    comm_busy_us = _total_dur(gpu_comm)
    memcpy_busy_us = _total_dur(gpu_memcpy)
    overlap_us = _intersect_dur(gpu_compute, gpu_comm)
    pure_comp_us = max(0.0, comp_busy_us - overlap_us)
    pure_comm_us = max(0.0, comm_busy_us - overlap_us)
    bubble_us = max(0.0, step_wall_us - all_gpu_busy_us)

    top_gemms = sorted(
        (
            {
                "op_shape": k,
                "calls": len(v),
                "total_ms": round(sum(v) / 1000.0, 3),
                "avg_us": round(sum(v) / len(v), 1),
            }
            for k, v in gemm_op_shapes.items()
        ),
        key=lambda x: x["total_ms"],
        reverse=True,
    )[:15]

    return {
        "rank": rank,
        "step_name": step_name,
        "step_wall_ms": round(step_wall_us / 1000.0, 3),
        "phases_ms": {
            "forward_approx": round(fwd_wall_us / 1000.0, 3),
            "backward_approx": round(bwd_wall_us / 1000.0, 3),
            "optimizer_approx": round(opt_wall_us / 1000.0, 3),
        },
        "device_ms": {
            "gpu_busy": round(all_gpu_busy_us / 1000.0, 3),
            "gpu_bubble": round(bubble_us / 1000.0, 3),
            "gpu_bubble_pct": round(100.0 * bubble_us / step_wall_us, 2) if step_wall_us > 0 else 0.0,
            "compute_union": round(comp_busy_us / 1000.0, 3),
            "comm_union": round(comm_busy_us / 1000.0, 3),
            "memcpy_union": round(memcpy_busy_us / 1000.0, 3),
            "overlap": round(overlap_us / 1000.0, 3),
            "pure_compute": round(pure_comp_us / 1000.0, 3),
            "pure_comm": round(pure_comm_us / 1000.0, 3),
            "overlap_of_comm_pct": round(100.0 * overlap_us / comm_busy_us, 2) if comm_busy_us > 0 else 0.0,
        },
        "kernel_categories_ms": {
            k: {
                "union_ms": round(_total_dur(cat_intervals[k]) / 1000.0, 3),
                "sum_ms": round(cat_sum_us[k] / 1000.0, 3),
                "calls": cat_count[k],
            }
            for k in sorted(cat_sum_us.keys())
        },
        "cpu_overhead_ms": {
            "launch_total": round(cpu_launch_us / 1000.0, 3),
            "launch_calls": cpu_launch_calls,
            "sync_total": round(cpu_sync_us / 1000.0, 3),
            "sync_calls": cpu_sync_calls,
            "alloc_free_total": round(cpu_alloc_us / 1000.0, 3),
            "alloc_free_calls": cpu_alloc_calls,
        },
        "top_gemm_shapes": top_gemms,
    }


def _find_rank_traces(trace_dir: Path) -> list[tuple[int, Path]]:
    iter_dirs = sorted(p for p in trace_dir.glob("iteration_*") if p.is_dir())
    search_dir = iter_dirs[-1] if iter_dirs else trace_dir
    found: list[tuple[int, Path]] = []
    for p in sorted(search_dir.glob("*.json*")):
        m = re.match(r"(?:trace_)?rank[-_]?(\d+)(?:_trace|_step\d+)?\.json(?:\.gz)?$", p.name)
        if m:
            found.append((int(m.group(1)), p))
    return sorted(found, key=lambda x: x[0])


def render_report(results: list[dict]) -> str:
    lines = [
        "# 8-Rank PyTorch Profiler 计算与通信拆解报告",
        "",
        "## 1. 各 Rank 总览（Step / 计算 / 通信 / 重叠 / 空泡 / CPU 调度与 Allocator）",
        "",
        "| Rank | Step Wall (ms) | Fwd / Bwd / Opt (ms) | Pure Compute (ms) | Pure Comm (ms) | Overlap (ms, %Comm) | GPU Bubble (ms, %) | CPU Launch (ms, calls) | CPU Sync (ms, calls) | hipFree/Malloc (ms, calls) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['rank']} | ERROR: {r['error']} | - | - | - | - | - | - | - | - |")
            continue
        p = r["phases_ms"]
        d = r["device_ms"]
        c = r["cpu_overhead_ms"]
        lines.append(
            f"| {r['rank']} | {r['step_wall_ms']:.2f} | "
            f"{p['forward_approx']:.1f} / {p['backward_approx']:.1f} / {p['optimizer_approx']:.1f} | "
            f"{d['pure_compute']:.2f} | {d['pure_comm']:.2f} | "
            f"{d['overlap']:.2f} ({d['overlap_of_comm_pct']:.1f}%) | "
            f"{d['gpu_bubble']:.2f} ({d['gpu_bubble_pct']:.1f}%) | "
            f"{c['launch_total']:.1f} ({c['launch_calls']}) | "
            f"{c['sync_total']:.1f} ({c['sync_calls']}) | "
            f"{c['alloc_free_total']:.1f} ({c['alloc_free_calls']}) |"
        )

    lines.extend([
        "",
        "## 2. 算子与通信细分（Regular GEMM / Grouped GEMM / Attention / EP All-to-All / AllGather / ReduceScatter）",
        "",
        "| Rank | Regular GEMM (ms) | Grouped GEMM (ms, calls) | Attention (ms) | EP All-to-All (ms, calls) | AllGather (ms, calls) | ReduceScatter (ms, calls) | AllReduce (ms) | Memcpy/Memset (ms) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    gmm_vals, a2a_vals = [], []
    for r in results:
        if "error" in r:
            continue
        kc = r["kernel_categories_ms"]
        gemm = kc.get("compute_gemm", {}).get("union_ms", 0.0)
        gmm = kc.get("compute_grouped_gemm", {}).get("union_ms", 0.0)
        gmm_c = kc.get("compute_grouped_gemm", {}).get("calls", 0)
        attn = kc.get("compute_attention", {}).get("union_ms", 0.0)
        a2a = kc.get("comm_ep_alltoall", {}).get("union_ms", 0.0)
        a2a_c = kc.get("comm_ep_alltoall", {}).get("calls", 0)
        ag = kc.get("comm_allgather", {}).get("union_ms", 0.0)
        ag_c = kc.get("comm_allgather", {}).get("calls", 0)
        rs = kc.get("comm_reducescatter", {}).get("union_ms", 0.0)
        rs_c = kc.get("comm_reducescatter", {}).get("calls", 0)
        ar = kc.get("comm_allreduce", {}).get("union_ms", 0.0)
        mc = kc.get("memory_copy", {}).get("union_ms", 0.0)
        gmm_vals.append(gmm)
        a2a_vals.append(a2a)
        lines.append(
            f"| {r['rank']} | {gemm:.2f} | {gmm:.2f} ({gmm_c}) | {attn:.2f} | "
            f"{a2a:.2f} ({a2a_c}) | {ag:.2f} ({ag_c}) | {rs:.2f} ({rs_c}) | {ar:.2f} | {mc:.2f} |"
        )

    lines.append("")
    lines.append("## 3. 专家负载均衡统计（跨 8 Rank）")
    if gmm_vals:
        g_mean = statistics.mean(gmm_vals)
        g_ratio = (max(gmm_vals) / g_mean) if g_mean > 0 else 0.0
        lines.append(
            f"- **Grouped GEMM GPU 耗时**：mean={g_mean:.2f} ms, min={min(gmm_vals):.2f} ms, max={max(gmm_vals):.2f} ms, **imbalance (max/mean)={g_ratio:.2f}x**"
        )
    if a2a_vals:
        a_mean = statistics.mean(a2a_vals)
        a_ratio = (max(a2a_vals) / a_mean) if a_mean > 0 else 0.0
        lines.append(
            f"- **EP All-to-All 耗时**：mean={a_mean:.2f} ms, min={min(a2a_vals):.2f} ms, max={max(a2a_vals):.2f} ms, **max/mean={a_ratio:.2f}x**"
        )

    valid = [r for r in results if "error" not in r]
    if valid and valid[0].get("top_gemm_shapes"):
        lines.extend([
            "",
            "## 4. Rank 0 Top GEMM / Grouped GEMM Size 分布（CPU Op 维度）",
            "",
            "| Op & Input Dims | Calls | Total CPU Time (ms) | Avg (us) |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for g in valid[0]["top_gemm_shapes"]:
            lines.append(f"| `{g['op_shape']}` | {g['calls']} | {g['total_ms']} | {g['avg_us']} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    traces = _find_rank_traces(args.trace_dir)
    if not traces:
        print(f"No rank*.json* files found under {args.trace_dir}")
        return

    results = [analyze_rank_trace(p, rank) for rank, p in traces]
    out_dir = args.out_dir or args.trace_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "profile_summary.json").write_text(
        json.dumps({"ranks": results}, indent=2, ensure_ascii=False)
    )
    report = render_report(results)
    (out_dir / "profile_summary.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
