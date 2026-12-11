#!/usr/bin/env python3
"""Parse Megatron-LM-das tuning logs (Stage 1 40-step or Stage 2 200-step) into summary.json / summary.md."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

ITER_RE = re.compile(
    r"iteration\s+(\d+)\s*/\s*(\d+).*?"
    r"elapsed time per iteration \(ms\):\s*([\d.]+)"
)
TFLOP_RE = re.compile(r"throughput per GPU \(TFLOP/s/GPU\):\s*([\d.]+)")
LOSS_RE = re.compile(r"lm loss:\s*([+-]?(?:[\d.]+(?:[Ee][+-]?\d+)?|nan|inf|NaN|Inf))")
MEM_SUMMARY_RE = re.compile(
    r"\[BENCH_MEM_SUMMARY\].*?max_memory_reserved_gib=([\d.]+)\s+max_memory_allocated_gib=([\d.]+)"
)
REPORT_MEM_RES_RE = re.compile(r"max reserved:\s*([\d.]+)")
REPORT_MEM_ALLOC_RE = re.compile(r"max allocated:\s*([\d.]+)")
GBS_RE = re.compile(r"^\s*global_batch_size\s*\.+\s*(\d+)", re.MULTILINE)
MBS_RE = re.compile(r"^\s*micro_batch_size\s*\.+\s*(\d+)", re.MULTILINE)
SEQ_RE = re.compile(r"^\s*seq_length\s*\.+\s*(\d+)", re.MULTILINE)
TP_RE = re.compile(r"^\s*tensor_model_parallel_size\s*\.+\s*(\d+)", re.MULTILINE)
DP_RE = re.compile(r"^\s*data_parallel_size\s*\.+\s*(\d+)", re.MULTILINE)
OOM_RE = re.compile(r"OutOfMemoryError|HIP out of memory|CUDA out of memory", re.IGNORECASE)

M1_MEAN_TOK_S = 2118.9
NATIVE_TP2_MEAN_TOK_S = 2435.6


def parse_log(log_path: Path, step_start: int, step_end: int, num_gpus: int = 8) -> dict:
    meta_path = log_path.with_suffix(".meta.json")
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(errors="replace"))
        except Exception:
            meta = {}

    text = log_path.read_text(errors="replace")

    gbs = meta.get("gbs")
    mbs = meta.get("mbs")
    seq_len = meta.get("seq_len", 2048)
    tp = meta.get("tp")
    dp = None

    if gbs is None:
        m = GBS_RE.search(text)
        if m:
            gbs = int(m.group(1))
    if mbs is None:
        m = MBS_RE.search(text)
        if m:
            mbs = int(m.group(1))
    m = SEQ_RE.search(text)
    if m:
        seq_len = int(m.group(1))
    if tp is None:
        m = TP_RE.search(text)
        if m:
            tp = int(m.group(1))
    m = DP_RE.search(text)
    if m:
        dp = int(m.group(1))

    gbs = gbs or 8
    mbs = mbs or 1
    tokens_per_gpu_per_step = (gbs * seq_len) / float(num_gpus)

    times_ms = []
    tflops = []
    losses = []
    nan_count = 0
    last_iter = 0
    target_iters = meta.get("train_iters", 0)
    max_reserved_gib = None
    max_allocated_gib = None
    report_res_mb = []
    report_alloc_mb = []

    for line in text.splitlines():
        m_mem = MEM_SUMMARY_RE.search(line)
        if m_mem:
            max_reserved_gib = float(m_mem.group(1))
            max_allocated_gib = float(m_mem.group(2))

        m_rm_res = REPORT_MEM_RES_RE.search(line)
        if m_rm_res:
            report_res_mb.append(float(m_rm_res.group(1)))
        m_rm_alloc = REPORT_MEM_ALLOC_RE.search(line)
        if m_rm_alloc:
            report_alloc_mb.append(float(m_rm_alloc.group(1)))

        m_it = ITER_RE.search(line)
        if m_it:
            it = int(m_it.group(1))
            tot = int(m_it.group(2))
            ms = float(m_it.group(3))
            last_iter = max(last_iter, it)
            target_iters = max(target_iters, tot)
            if step_start <= it <= step_end:
                times_ms.append(ms)
                m_tf = TFLOP_RE.search(line)
                if m_tf:
                    tflops.append(float(m_tf.group(1)))
            m_loss = LOSS_RE.search(line)
            if m_loss:
                raw = m_loss.group(1)
                try:
                    val = float(raw)
                    if math.isnan(val) or math.isinf(val):
                        nan_count += 1
                    else:
                        losses.append((it, val))
                except ValueError:
                    nan_count += 1

    if max_reserved_gib is None and report_res_mb:
        max_reserved_gib = max(report_res_mb) / 1024.0
    if max_allocated_gib is None and report_alloc_mb:
        max_allocated_gib = max(report_alloc_mb) / 1024.0

    rc = meta.get("rc")
    oom = bool(OOM_RE.search(text))
    if oom:
        status = "OOM"
    elif rc is not None and rc != 0:
        status = f"FAIL(rc={rc})"
    elif target_iters > 0 and last_iter >= target_iters:
        status = "OK"
    elif last_iter > 0:
        status = "PARTIAL"
    else:
        status = "FAIL"

    # Extract concise error tail if failed
    error_hint = None
    if status != "OK":
        err_lines = [
            ln.strip()
            for ln in text.splitlines()
            if any(
                k in ln
                for k in (
                    "AssertionError",
                    "ValueError",
                    "RuntimeError",
                    "TypeError",
                    "OutOfMemoryError",
                    "HIP out of memory",
                    "unrecognized arguments",
                    "AttributeError",
                    "NotImplementedError",
                )
            )
        ]
        if err_lines:
            error_hint = err_lines[-1][:180]

    result = {
        "case": log_path.stem,
        "status": status,
        "rc": rc,
        "tp": tp,
        "dp": dp,
        "mbs": mbs,
        "gbs": gbs,
        "seq_len": seq_len,
        "last_iter": last_iter,
        "target_iters": target_iters,
        "window_samples": len(times_ms),
        "max_reserved_gib": round(max_reserved_gib, 2) if max_reserved_gib is not None else None,
        "max_allocated_gib": round(max_allocated_gib, 2) if max_allocated_gib is not None else None,
        "loss_first": round(losses[0][1], 4) if losses else None,
        "loss_last": round(losses[-1][1], 4) if losses else None,
        "nan_count": nan_count,
        "duration_s": meta.get("duration_s"),
        "desc": meta.get("desc", ""),
        "extra_args": meta.get("extra_args", ""),
        "extra_env": meta.get("extra_env", ""),
        "error_hint": error_hint,
        "log": str(log_path),
    }

    if times_ms:
        med = statistics.median(times_ms)
        mean = statistics.mean(times_ms)
        tps_med = tokens_per_gpu_per_step / (med / 1000.0)
        tps_mean = tokens_per_gpu_per_step / (mean / 1000.0)
        result.update(
            {
                "step_ms_median": round(med, 2),
                "step_ms_mean": round(mean, 2),
                "step_ms_min": round(min(times_ms), 2),
                "step_ms_max": round(max(times_ms), 2),
                "tok_s_gpu_median": round(tps_med, 1),
                "tok_s_gpu_mean": round(tps_mean, 1),
                "tflops_gpu_mean": round(statistics.mean(tflops), 2) if tflops else None,
                "vs_m1_pct": round((tps_mean / M1_MEAN_TOK_S - 1.0) * 100.0, 2),
                "vs_native_tp2_pct": round((tps_mean / NATIVE_TP2_MEAN_TOK_S - 1.0) * 100.0, 2),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--start-iter", type=int, default=15)
    parser.add_argument("--end-iter", type=int, default=999999)
    parser.add_argument("--title", type=str, default="Megatron-LM-das v0.19.2 调优结果")
    args = parser.parse_args()

    res_dir = args.results_dir
    logs = sorted(p for p in res_dir.glob("*.log") if p.name not in ("runner.log",))
    results = [parse_log(p, args.start_iter, args.end_iter) for p in logs]

    (res_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    lines = [
        f"# {args.title}",
        "",
        f"- 统计窗口：Step {args.start_iter}–{args.end_iter}（8× BW1000 64G，Qwen3-8B，SEQ=2048）",
        f"- 参考基线：M1 (FSDP2-FP32) = `{M1_MEAN_TOK_S} tok/s/GPU`；Native TP=2 DistOpt = `{NATIVE_TP2_MEAN_TOK_S} tok/s/GPU`",
        "",
        "| Case | 状态 | TP/MBS/GBS | 步数(窗) | 步时 中位/均值 (ms) | 单卡吞吐 中位/均值 (tok/s) | vs M1 | vs TP2 | TFLOP/s | 峰值预留/分配 (GiB) | Loss 首→末 (NaN) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in results:
        cfg = f"TP{r['tp'] or '?'}/M{r['mbs']}/G{r['gbs']}"
        iters = f"{r['last_iter']}({r['window_samples']})"
        if r["window_samples"] > 0:
            step_s = f"{r['step_ms_median']:.1f} / {r['step_ms_mean']:.1f}"
            tps_s = f"{r['tok_s_gpu_median']:.1f} / {r['tok_s_gpu_mean']:.1f}"
            vm1 = f"{r['vs_m1_pct']:+.1f}%"
            vtp2 = f"{r['vs_native_tp2_pct']:+.1f}%"
        else:
            step_s = tps_s = vm1 = vtp2 = "N/A"
        tf_s = f"{r['tflops_gpu_mean']:.2f}" if r.get("tflops_gpu_mean") is not None else "N/A"
        if r["max_reserved_gib"] is not None:
            mem_s = f"{r['max_reserved_gib']:.2f} / {r['max_allocated_gib']:.2f}"
        else:
            mem_s = "N/A"
        if r["loss_first"] is not None:
            loss_s = f"{r['loss_first']:.2f}→{r['loss_last']:.2f} ({r['nan_count']})"
        else:
            loss_s = f"N/A ({r['nan_count']})"
        lines.append(
            f"| `{r['case']}` | {r['status']} | {cfg} | {iters} | {step_s} | {tps_s} | {vm1} | {vtp2} | {tf_s} | {mem_s} | {loss_s} |"
        )

    failed = [r for r in results if r["error_hint"]]
    if failed:
        lines += ["", "## 失败/报错摘要", ""]
        for r in failed:
            lines.append(f"- `{r['case']}` ({r['status']}): `{r['error_hint']}`")

    md = "\n".join(lines) + "\n"
    (res_dir / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
