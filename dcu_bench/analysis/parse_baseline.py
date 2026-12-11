#!/usr/bin/env python3
"""Parse Megatron-LM-das benchmark logs (steps 30-200) and compare with TorchTitan baselines."""

import json
import os
import re
import statistics
import sys
from pathlib import Path

ITER_RE = re.compile(
    r"iteration\s+(\d+)\s*/\s*(\d+).*?"
    r"elapsed time per iteration \(ms\):\s*([\d.]+)"
)
TFLOP_RE = re.compile(r"throughput per GPU \(TFLOP/s/GPU\):\s*([\d.]+)")
LOSS_RE = re.compile(r"lm loss:\s*([\d.E+-]+)")
MEM_SUMMARY_RE = re.compile(
    r"\[BENCH_MEM_SUMMARY\].*?max_memory_reserved_gib=([\d.]+)\s+max_memory_allocated_gib=([\d.]+)"
)
REPORT_MEM_RES_RE = re.compile(r"max reserved:\s*([\d.]+)")
REPORT_MEM_ALLOC_RE = re.compile(r"max allocated:\s*([\d.]+)")
PARAM_RE = re.compile(r"number of parameters on \(tensor, pipeline\) model parallel rank.*?:.*?(\d+)")
TOTAL_PARAM_RE = re.compile(r"Total number of parameters in billions:\s*([\d.]+)")
FSDP_PATCH_RE = re.compile(r"\[BENCH_FSDP2_PATCH\]\s*(.*)")

TORCHTITAN_BASELINES = [
    ("TorchTitan v0.2.0 Eager (G1, PT2.15)", "— / 1,031.86 ms", "1,985.5", "38.18 GiB"),
    ("TorchTitan v0.4.0 Eager (G2, PT2.15)", "— / 1,173.23 ms", "1,746.0", "37.41 GiB"),
    ("TorchTitan v0.4.0 local_compile (G3, PT2.15)", "— / 1,051.08 ms", "1,949.5", "33.92 GiB"),
    ("TorchTitan v0.2.0 整层compile (G4, PT2.15)", "— / 934.21 ms", "2,204.5", "34.71 GiB"),
    ("历史 Megatron 0.18.2 FSDP2-FP32 (PT2.10, bw45)", "983.5 / 976.7 ms", "2,082.0", "33.85 GiB"),
]


def parse_log(log_path: Path, step_start: int = 30, step_end: int = 200, tokens_per_gpu_per_step: int = 2048):
    times_ms = []
    tflops = []
    last_loss = None
    last_iter = 0
    max_reserved_gib = None
    max_allocated_gib = None
    report_res_mb = []
    report_alloc_mb = []
    fsdp_patch_msg = None
    total_params_b = None

    text = log_path.read_text(errors="replace")
    for line in text.splitlines():
        m_patch = FSDP_PATCH_RE.search(line)
        if m_patch:
            fsdp_patch_msg = m_patch.group(1)

        m_tot = TOTAL_PARAM_RE.search(line)
        if m_tot:
            total_params_b = float(m_tot.group(1))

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
            ms = float(m_it.group(3))
            last_iter = max(last_iter, it)
            if step_start <= it <= step_end:
                times_ms.append(ms)
                m_tf = TFLOP_RE.search(line)
                if m_tf:
                    tflops.append(float(m_tf.group(1)))
            m_loss = LOSS_RE.search(line)
            if m_loss:
                last_loss = float(m_loss.group(1))

    if max_reserved_gib is None and report_res_mb:
        max_reserved_gib = max(report_res_mb) / 1024.0
    if max_allocated_gib is None and report_alloc_mb:
        max_allocated_gib = max(report_alloc_mb) / 1024.0

    result = {
        "group": log_path.stem,
        "log": str(log_path),
        "last_iter": last_iter,
        "window_samples": len(times_ms),
        "fsdp_patch": fsdp_patch_msg,
        "total_params_b": total_params_b,
        "max_reserved_gib": round(max_reserved_gib, 2) if max_reserved_gib is not None else None,
        "max_allocated_gib": round(max_allocated_gib, 2) if max_allocated_gib is not None else None,
        "last_loss": last_loss,
    }
    if times_ms:
        med = statistics.median(times_ms)
        mean = statistics.mean(times_ms)
        result.update(
            {
                "step_ms_median": round(med, 2),
                "step_ms_mean": round(mean, 2),
                "step_ms_min": round(min(times_ms), 2),
                "step_ms_max": round(max(times_ms), 2),
                "tok_s_gpu_median": round(tokens_per_gpu_per_step / (med / 1000.0), 1),
                "tok_s_gpu_mean": round(tokens_per_gpu_per_step / (mean / 1000.0), 1),
                "tflops_gpu_mean": round(statistics.mean(tflops), 2) if tflops else None,
            }
        )
    return result


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <results_dir>", file=sys.stderr)
        sys.exit(1)

    res_dir = Path(sys.argv[1])
    logs = sorted(p for p in res_dir.glob("*.log") if p.name != "runner.log")
    results = [parse_log(p) for p in logs]

    (res_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    lines = [
        "# Megatron-LM-das v0.19.2 vs TorchTitan Qwen3-8B 对比结果",
        "",
        "- 统计窗口：第 30–200 步（单卡每步 2048 tokens，8 卡 GBS=8，SEQ=2048，AC=OFF，vocab=151936）",
        "- 镜像底座：DTK 26.10 + PyTorch 2.13.0 + TE 2.17.1 + mcore 0.19.2",
        "",
        "| 测试组 | 步数 | 步时中位数 / 均值 | 单卡吞吐 (tok/s/卡, 中位数/均值) | TFLOP/s/GPU | 峰值预留显存 | 峰值实际分配 | 末步 Loss |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        if r["window_samples"] > 0:
            step_str = f"{r['step_ms_median']:.2f} / {r['step_ms_mean']:.2f} ms"
            tps_str = f"{r['tok_s_gpu_median']:.1f} / {r['tok_s_gpu_mean']:.1f}"
        else:
            step_str = "N/A"
            tps_str = "N/A"
        tf_str = f"{r['tflops_gpu_mean']:.2f}" if r.get("tflops_gpu_mean") is not None else "N/A"
        res_str = f"{r['max_reserved_gib']:.2f} GiB" if r["max_reserved_gib"] is not None else "N/A"
        alloc_str = f"{r['max_allocated_gib']:.2f} GiB" if r["max_allocated_gib"] is not None else "N/A"
        loss_str = f"{r['last_loss']:.4f}" if r["last_loss"] is not None else "N/A"
        lines.append(
            f"| {r['group']} | {r['last_iter']} ({r['window_samples']}步) | {step_str} | {tps_str} | {tf_str} | {res_str} | {alloc_str} | {loss_str} |"
        )

    lines += [
        "",
        "## 文档参考基线（Qwen3-8B, SEQ=2048, MBS=1, GBS=8, AC=OFF）",
        "",
        "| 参考组 | 步时中位数 / 均值 | 单卡吞吐 (tok/s/卡) | 峰值预留显存 |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for name, step_s, tps_s, mem_s in TORCHTITAN_BASELINES:
        lines.append(f"| {name} | {step_s} | {tps_s} | {mem_s} |")

    md = "\n".join(lines) + "\n"
    (res_dir / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
