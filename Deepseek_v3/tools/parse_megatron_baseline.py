#!/usr/bin/env python3
"""Parse Megatron-LM-das DeepSeek-V3 baseline logs into JSON & Markdown.

Strictly matches the TorchTitan reporting methodology:
  - For 200-step bench runs: excludes first 20 warmup steps, computes steady-state
    statistics over steps 21..200 (180 steps).
  - Reports Step Time (median/mean/p95 ms), TPS/DCU, TFLOPS/DCU, MFU (312 TF
    peak reference matching TorchTitan), peak reserved HBM (GiB & %), Loss
    (first -> last), NaN count, and OOM / error hints.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ITER_RE = re.compile(
    r"iteration\s+(\d+)\s*/\s*(\d+).*?"
    r"elapsed time per iteration \(ms\):\s*([\d.]+)"
)
TFLOPS_RE = re.compile(r"throughput per GPU \(TFLOP/s/GPU\):\s*([\d.]+)")
LOSS_RE = re.compile(r"lm loss:\s*([+-]?(?:[\d.]+(?:[Ee][+-]?\d+)?|nan|inf|NaN|Inf))")
MEM_RE = re.compile(
    r"\[BENCH_MEM_SUMMARY\]\s*rank=(\d+)\s+max_memory_reserved_gib=([\d.]+)\s*\(([\d.]+)%\)\s+max_memory_allocated_gib=([\d.]+)"
)
OOM_RE = re.compile(
    r"OutOfMemoryError|HIP out of memory|CUDA out of memory|HIPBLAS_STATUS_ALLOC_FAILED|Failed to CUDA calloc",
    re.IGNORECASE,
)

PEAK_BF16_TFLOPS = 312.0  # Same reference peak as TorchTitan's MFU denominator


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def parse_run(meta_path: Path, warmup_steps: int = 20) -> dict:
    meta = json.loads(meta_path.read_text(errors="replace"))
    log_path = meta_path.with_suffix("").with_suffix(".log")
    if not log_path.exists():
        log_path = Path(meta.get("log", ""))

    raw_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    text = ANSI_RE.sub("", raw_text)

    mode = meta.get("mode", "unknown")
    target_steps = int(meta.get("steps", 0))
    tokens_per_rank = int(meta.get("tokens_per_rank", 2048))
    start_step = (warmup_steps + 1) if (mode == "bench" and target_steps > warmup_steps) else 2

    step_records: dict[int, dict] = {}
    nan_count = 0

    for line in text.splitlines():
        m = ITER_RE.search(line)
        if not m:
            continue
        st = int(m.group(1))
        step_ms = float(m.group(3))
        tps = (tokens_per_rank * 1000.0 / step_ms) if step_ms > 0 else 0.0

        m_tf = TFLOPS_RE.search(line)
        tflops = float(m_tf.group(1)) if m_tf else 0.0
        mfu = (100.0 * tflops / PEAK_BF16_TFLOPS) if tflops > 0 else 0.0

        loss_val = None
        m_loss = LOSS_RE.search(line)
        if m_loss:
            try:
                lv = float(m_loss.group(1))
                if math.isnan(lv) or math.isinf(lv):
                    nan_count += 1
                else:
                    loss_val = lv
            except ValueError:
                nan_count += 1

        if st not in step_records:
            step_records[st] = {
                "step": st,
                "step_ms": step_ms,
                "tps": tps,
                "tflops": tflops,
                "mfu": mfu,
                "loss": loss_val,
            }

    mem_reserved_by_rank: dict[int, float] = {}
    mem_pct_by_rank: dict[int, float] = {}
    mem_alloc_by_rank: dict[int, float] = {}
    for m_mem in MEM_RE.finditer(text):
        rk = int(m_mem.group(1))
        mem_reserved_by_rank[rk] = float(m_mem.group(2))
        mem_pct_by_rank[rk] = float(m_mem.group(3))
        mem_alloc_by_rank[rk] = float(m_mem.group(4))

    ordered_steps = sorted(step_records.keys())
    last_step = ordered_steps[-1] if ordered_steps else 0
    steady = [step_records[s] for s in ordered_steps if s >= start_step]

    is_oom = bool(OOM_RE.search(text))
    rc = int(meta.get("rc", -1))
    if rc == 0 and last_step >= target_steps:
        status = "PASS"
    elif is_oom:
        status = "OOM"
    else:
        status = f"FAIL(rc={rc})"

    error_hint = ""
    if status != "PASS":
        for line in reversed(text.splitlines()):
            if any(k in line for k in ("OutOfMemoryError", "HIP out of memory", "RuntimeError", "ValueError", "AssertionError")):
                error_hint = line.strip()[:220]
                break

    def _agg(vals: list[float]) -> dict | None:
        if not vals:
            return None
        return {
            "median": round(statistics.median(vals), 3),
            "mean": round(statistics.mean(vals), 3),
            "p95": round(_percentile(vals, 95.0), 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        }

    loss_first = step_records[ordered_steps[0]]["loss"] if ordered_steps else None
    loss_last = step_records[ordered_steps[-1]]["loss"] if ordered_steps else None

    return {
        "case_id": meta.get("case_id", meta_path.stem),
        "config_name": meta.get("config_name", "?"),
        "mode": mode,
        "num_layers": meta.get("num_layers"),
        "moe_layer_freq": meta.get("moe_layer_freq"),
        "num_experts": meta.get("num_experts"),
        "mbs": meta.get("mbs"),
        "gbs": meta.get("gbs"),
        "tokens_per_rank": tokens_per_rank,
        "use_bf16_moments": meta.get("use_bf16_moments"),
        "recompute_mode": meta.get("recompute_mode"),
        "status": status,
        "rc": rc,
        "target_steps": target_steps,
        "last_step": last_step,
        "steady_window": f"{start_step}..{last_step}" if steady else "-",
        "steady_count": len(steady),
        "step_ms": _agg([r["step_ms"] for r in steady]),
        "tps_per_dcu": _agg([r["tps"] for r in steady]),
        "tflops_per_dcu": _agg([r["tflops"] for r in steady if r["tflops"] > 0]),
        "mfu_pct": _agg([r["mfu"] for r in steady if r["mfu"] > 0]),
        "peak_mem_reserved_gib": round(max(mem_reserved_by_rank.values()), 2) if mem_reserved_by_rank else None,
        "peak_mem_reserved_pct": round(max(mem_pct_by_rank.values()), 2) if mem_pct_by_rank else None,
        "peak_mem_allocated_gib": round(max(mem_alloc_by_rank.values()), 2) if mem_alloc_by_rank else None,
        "loss_first": round(loss_first, 4) if loss_first is not None else None,
        "loss_last": round(loss_last, 4) if loss_last is not None else None,
        "nan_count": nan_count,
        "duration_s": meta.get("duration_s"),
        "error_hint": error_hint,
        "log": str(log_path),
        "trace_dir": meta.get("trace_dir", ""),
    }


def _group_label(case_id: str) -> str:
    if case_id.startswith("stage_a"):
        return "B1 (1D1M-256E)"
    if case_id.startswith("stage_b"):
        return "B2 (1D7M-32E)"
    if case_id.startswith("3d1m"):
        return "B3 (3D1M-256E)"
    if case_id.startswith("3d2m"):
        return "B4 (3D2M-256E)"
    return "-"


def render_markdown(rows: list[dict], warmup_steps: int) -> str:
    lines = [
        "# Megatron-LM-das (v0.19.2) DeepSeek-V3 671B 减层基线汇总（B1~B4 · 8×BW1000 64G）",
        "",
        f"- 正式测试（`bench`）稳态统计窗口：排除前 {warmup_steps} 步 Warmup，统计后 180 步（step {warmup_steps + 1}..200）。",
        "- 数据集：与 TorchTitan 同源的 `c4_test`（4.6 MB mmap），`SEQ=2048`，`TP=1, PP=1, CP=1, DP=8, EP=8, DistributedOptimizer`（B4 为 `TP=2+SP, DP=4, EP=8`）。",
        "- MFU 统一按 312 TFLOPS/DCU 参考峰值换算（与 TorchTitan 日志口径一致）。",
        "",
        "| 实验组 | Mode | Case | 结构 / 专家 | tok/卡 | 优化器 | 状态 | 步数 (稳态窗) | Step Time 中位/均值/P95 (ms) | TPS/DCU 中位/均值 | TFLOPS/DCU | MFU (%) | 峰值显存 Reserved (Alloc) | Loss 首→末 | NaN | 用时(s) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in rows:
        st_ms = r["step_ms"]
        tps = r["tps_per_dcu"]
        tf = r["tflops_per_dcu"]
        mfu = r["mfu_pct"]

        ms_str = f"{st_ms['median']:.1f} / {st_ms['mean']:.1f} / {st_ms['p95']:.1f}" if st_ms else "-"
        tps_str = f"{tps['median']:.1f} / {tps['mean']:.1f}" if tps else "-"
        tf_str = f"{tf['median']:.2f} / {tf['mean']:.2f}" if tf else "-"
        mfu_str = f"{mfu['median']:.2f}% / {mfu['mean']:.2f}%" if mfu else "-"
        if r["peak_mem_reserved_gib"] is not None:
            mem_str = f"{r['peak_mem_reserved_gib']:.2f} GiB ({r['peak_mem_reserved_pct']:.1f}%) [{r['peak_mem_allocated_gib']:.2f}]"
        else:
            mem_str = "-"
        loss_str = f"{r['loss_first']}→{r['loss_last']}" if r["loss_first"] is not None else "-"
        step_str = f"{r['last_step']}/{r['target_steps']} ({r['steady_window']})"
        opt_str = "BF16-Mom" if r["use_bf16_moments"] else "FP32"
        arch_str = f"{r['num_layers']}L/{r['num_experts']}E"

        lines.append(
            f"| {_group_label(r['case_id'])} | {r['mode']} | `{r['case_id']}` | {arch_str} | {r['tokens_per_rank']} | {opt_str} | {r['status']} | {step_str} | "
            f"{ms_str} | {tps_str} | {tf_str} | {mfu_str} | {mem_str} | {loss_str} | {r['nan_count']} | {r['duration_s']} |"
        )

    errors = [r for r in rows if r["error_hint"]]
    if errors:
        lines.append("")
        lines.append("## 失败 / OOM 边界记录")
        for r in errors:
            lines.append(f"- **{r['mode']} `{r['case_id']}`** (`{r['status']}`): `{r['error_hint']}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--warmup-steps", type=int, default=20)
    args = ap.parse_args()

    meta_files = sorted(args.logs_dir.rglob("*.meta.json"))
    if not meta_files:
        print(f"No .meta.json files found under {args.logs_dir}")
        return

    rows = [parse_run(mf, warmup_steps=args.warmup_steps) for mf in meta_files]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "megatron_baseline_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False)
    )
    md = render_markdown(rows, warmup_steps=args.warmup_steps)
    (args.out_dir / "megatron_baseline_summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
