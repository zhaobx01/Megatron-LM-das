# Megatron-LM-das (v0.19.2) DeepSeek-V3 671B 减层基线与跨框架对比技术报告

本目录在 **Megatron-LM-das（`core_v0.19.2`）** 上复现了 TorchTitan v0.4.0 的四组 DeepSeek-V3 671B 减层基准实验（**B1 (1D1M-256E)、B2 (1D7M-32E)、B3 (3D1M-256E)、B4 (3D2M-256E)**），统一运行在单机 **8×Hygon BW1000（64 GiB/卡）** 硬件环境、同源 `c4_test` 数据集与统一性能统计口径下，不引入额外性能调优，形成可追溯、可横比的跨框架 Baseline。

---

请先按 [数据集说明](datasets/README.md) 准备数据和分词器。日志、跟踪文件和结果由本地运行生成。

## 1. 目录结构与产物索引

```text
Deepseek_v3/
├── README.md        # 本技术报告（方案设计、实测结果、OOM 边界、跨框架源码级分析）
├── configs/         # 4 组正式基线实体配置（b1_1d1m_256e.env ~ b4_3d2m_256e.env）
├── scripts/         # 统一启动脚本 run_dsv3_megatron.sh（内置 8 卡空闲闸门）
├── patches/         # 零侵入启动包装器 launch_megatron_dsv3.py（全 8 Rank 显存汇总）
├── datasets/        # 与 TorchTitan 同源的 c4_test mmap 数据集与 tokenizer 说明
├── logs/            # bench / profile 各 4 组正式基线日志、.meta.json、.cmd.txt
├── traces/          # 4 组全 8-Rank PyTorch Profiler Trace 及 profile_summary.{md,json}
├── results/         # megatron_baseline_summary.{md,json}
└── tools/           # 同口径解析工具（parse_megatron_baseline.py、analyze_8rank_profile.py）
```

---

## 2. 实验环境与并行机制映射（源码级分析）

### 2.1 软硬件环境（实测）
| 项 | Megatron-LM-das | TorchTitan 对照 |
| :--- | :--- | :--- |
| 硬件平台 | 单机 8×Hygon BW1000（64 GiB/卡） | 同机 8×BW1000 |
| 运行容器 | `megatron-v01921204-dcu`（`megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-20261204-1146`） | `torchtitan-v040-dcu`（`pytorch:2.15.0-dtk2610-py3.12`） |
| 数据集与词表 | 同源 `c4_test`（4.75 MB → mmap `c4_test_text_document.{bin,idx}`），`--padded-vocab-size 129280` | `tests/assets/c4_test`，`vocab=129280` |
| 硬件安全护栏 | `GPU_MAX_HW_QUEUES=4`, `PYTORCH_ALLOC_CONF="expandable_segments:False"`, `NVTE_USE_HIPBLASLT_GROUPEDGEMM=1` | `GPU_MAX_HW_QUEUES=4`, `PYTORCH_ALLOC_CONF="expandable_segments:False"` |

### 2.2 为什么不机械照搬 `--use-torch-fsdp2`（源码实锤）
阅读 `Megatron-LM-das/3rdparty/Megatron-LM/megatron/training/arguments.py:997-1005` 可确认：
```python
if args.use_torch_fsdp2:
    assert args.expert_model_parallel_size == 1, \
        '--use-torch-fsdp2 is not supported with expert parallelism'
```
Megatron-Core v0.19.2 的 `--use-torch-fsdp2` **硬性禁止与 `EP > 1` 联用**。因此采用 Megatron 原生等价方案：
- **MoE 专家切分**：`--expert-model-parallel-size 8 --expert-tensor-parallel-size 1`（每卡持有 `num_experts / 8` 个完整专家的参数、梯度与优化器状态，与 TorchTitan `EP=8` 完全一致）。
- **Dense 参数切分**：`--use-distributed-optimizer`（ZeRO-1/2：按 DP 切分 FP32 主权重与优化器状态，BF16 权重与 FP32 梯度桶常驻）；在 `B4 (3D2M-256E)` 因 `TP=1` 下 Dense 参数+梯度桶物理超出 64 GiB 触发 step 0 OOM 后，启用 Megatron 原生 `TP=2 + --sequence-parallel` 切半 Dense 参数/梯度，同时保持 `EP=8, ETP=1` 与全局 `16,384 tokens/步` 不变。
- **优化器精度对齐（BF16-Mom）**：**BF16-Mom** 指将 AdamW 一/二阶矩状态（Moments）降为 BF16 存储、保留 FP32 主权重，单参数静态显存由 `16 B` 降至 `12 B`（省 25%）；Megatron 侧通过 `--use-precision-aware-optimizer --main-grads-dtype fp32 --main-params-dtype fp32 --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16` 实现，精确对应 TorchTitan 的 `moment_dtype="bfloat16"`。
- **零额外调优约束**：显式关闭 `--overlap-param-gather`、`--overlap-grad-reduce`、`--overlap-moe-expert-parallel-comm`、`--overlap-ep-comm-with-split-attn`、`--moe-router-force-load-balancing`（避免虚假负载均衡）、CUDA Graphs 及 RCCL/HIP Debug 日志。

---

## 3. OOM 边界与可行性探索记录（10 步冒烟，实测）

以下 OOM 边界与可行性数据均来自 10 步冒烟实测记录（目录清理后，本地仅保留 4 组最终 PASS 的 `b1~b4` 实体配置及正式基线日志）：

| 配置 / 实验组 | 结构 / 专家 | 并行 / 批量 | 优化器 / 重计算 | 终态 | 峰值显存 Reserved [Alloc] | 根因记录 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| B1 (FP32 / none) | 2L / 256E | TP=1, EP=8, MBS=4, GBS=32 | FP32 / none | **OOM** | 57.29 GiB [56.40] | step 2 `linear_fc2` 申请 1.42 GiB 失败（Dense 全量常驻 + 无重计算） |
| B1 (FP32 / remat) | 2L / 256E | TP=1, EP=8, MBS=4, GBS=32 | FP32 / selective `moe_act` | **OOM** | 57.29 GiB [55.85] | 仍差 1.10 GiB（Dense `6 B/param` 静态占比高于 FSDP2） |
| B1 (BF16-Mom / remat) | 2L / 256E | TP=1, EP=8, MBS=4, GBS=32 | BF16-Mom / selective | **OOM** | 53.26 GiB [48.83] | Alloc 仅 45.88 GiB，但 `MBS=4` 路由倾斜需申请 3.95 GiB 连续大块，受 7.36 GiB 碎片影响失败 |
| **`b1_1d1m_256e`（正式）** | 2L / 256E | TP=1, EP=8, **MBS=1, GBS=32 (GA=4)** | BF16-Mom / none | **PASS** | **48.02 GiB [42.02]** | 保持 8192 tok/卡/步，拆分为 GA=4 后彻底消除单块碎片 |
| B2 (FP32 / none) | 8L / 32E | TP=1, EP=8, MBS=1, GBS=8 | FP32 / none | **OOM** | 57.28 GiB [56.29] | 仅差 410 MiB OOM |
| B2 (FP32 / remat) | 8L / 32E | TP=1, EP=8, MBS=1, GBS=8 | FP32 / selective `moe_act` | **OOM** | 56.99 GiB [56.24] | 仍差 218 MiB OOM |
| **`b2_1d7m_32e`（正式）** | 8L / 32E | TP=1, EP=8, MBS=1, GBS=8 | BF16-Mom / none | **PASS** | **56.70 GiB [54.03]** | 切 BF16-Mom 后稳跑通（无需重计算） |
| B3 (FP32 / none) | 4L / 256E | TP=1, EP=8, MBS=1, GBS=8 | FP32 / none | **OOM** | 56.98 GiB [56.41] | 仅差 96 MiB OOM |
| **`b3_3d1m_256e`（正式）** | 4L / 256E | TP=1, EP=8, MBS=1, GBS=8 | BF16-Mom / none | **PASS** | **54.77 GiB [50.18]** | 切 BF16-Mom 后稳跑通（无需重计算） |
| B4 (TP=1, FP32 / BF16-Mom / +remat) | 5L / 256E | TP=1, EP=8, MBS=1, GBS=8 | FP32 / BF16-Mom / +remat | **OOM** | 57.37~58.27 GiB | **step 0 初始化即 OOM（差 56 MiB）**：4.0B Dense 常驻 `6 B/param` (~24 GB) + 2 MoE 本地专家 (~39.6 GB) 物理超出 64 GiB |
| **`b4_3d2m_256e`（正式）** | 5L / 256E | **TP=2+SP, EP=8, ETP=1, GBS=8** | BF16-Mom / none | **PASS** | **54.56 GiB [52.04]** | TP=2 将 Dense 参数/梯度减半（省 ~12 GB），保持 256E EP=8 与 2048 tok/卡/步 |

---

## 4. 四组 200 步端到端基准结果（后 180 步稳态：step 21..200，实测）

全部四组均跑满 **200/200 步、`rc=0`、0 NaN**，Loss 均稳定收敛至 **~2.73**（与 TorchTitan 2.66~2.74 高度一致）：

| 实验组 | 配置名 | tok/卡/步 | Step Time 中位/均值/P95 (ms) | TPS/DCU 中位/均值 | TFLOPS/DCU | MFU (312TF) | 峰值显存 Reserved [Alloc] | Loss (1→200) | 用时(s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1 (1D1M-256E)** | `b1_1d1m_256e` | 8192 | **1491.8 / 1670.9 / 1502.7** | **5491.2 / 5444.1** | 71.70 / 71.13 | **22.98%** | 46.31 GiB (72.4%) [42.38] | 13.30→2.74 | 497 |
| **B2 (1D7M-32E)** | `b2_1d7m_32e` | 2048 | **1464.8 / 1630.6 / 1525.7** | **1398.2 / 1372.1** | 49.70 / 48.82 | **15.93%** | 56.70 GiB (88.6%) [55.24] | 13.28→2.73 | 456 |
| **B3 (3D1M-256E)** | `b3_3d1m_256e` | 2048 | **814.9 / 815.6 / 817.7** | **2513.3 / 2511.2** | 51.70 / 51.66 | **16.57%** | 54.78 GiB (85.6%) [50.88] | 13.04→2.73 | 302 |
| **B4 (3D2M-256E)** | `b4_3d2m_256e` | 2048 | **959.8 / 981.9 / 1020.5** | **2133.9 / 2105.5** | 51.90 / 51.21 | **16.64%** | 54.56 GiB (85.3%) [53.21] | 13.33→2.73 | 346 |

---

## 5. 全 8-Rank PyTorch Profiler 拆解（Megatron 四组，主线程 `ProfilerStep#14`）

| 指标（跨 8 Rank） | **B1 (1D1M-256E)** (`GA=4`) | **B2 (1D7M-32E)** (`8L/32E`) | **`B3 (3D1M-256E)`** (`4L/256E`) | **`B4 (3D2M-256E)`** (`TP=2, 5L/256E`) |
| :--- | :---: | :---: | :---: | :---: |
| **Step Wall (ms)** | 1493.1 | 1408.6 | 797.6 | 1581.9 *(含 Rank0 trace 抖动)* |
| **Regular GEMM (ms)** | 350.8 ~ 353.1 | 159.2 ~ 160.5 | 140.0 ~ 141.0 | 149.9 ~ 151.6 |
| **Grouped GEMM (ms, 均值 & 不均衡度)** | 68.65 (3.0~184.4, **2.69×**) | 99.46 (56.9~182.8, **1.84×**) | 14.03 (0.0~41.9, **2.99×**) | 29.58 (0.0~58.8, **1.99×**) |
| **Attention / FlashMLA (ms)** | 218.9 ~ 219.7 | 218.9 ~ 219.7 | 109.4 ~ 109.9 | 136.4 ~ 136.6 |
| **EP All-to-All (ms, 均值)** | 290.28 (24 次) | 356.77 (42 次) | 58.01 (6 次) | 121.55 (24 次) |
| **AllGather / ReduceScatter (ms)** | AG 82~121 / RS 78~82 | AG 125~134 / RS 120~122 | AG 115~125 / RS 112~115 | AG 76~730 / RS 62~699 |
| **Overlap (%Comm)** | 0.0% | 0.0% | 0.0% | 2.1% ~ 7.0% |
| **GPU Bubble (%)** | 1.2% ~ 1.9% | 1.0% ~ 1.4% | 1.4% ~ 1.8% | 1.6% ~ 2.3% (Rank0 42.6%) |
| **Memcpy / Memset (ms)** | 1.02 ~ 1.18 | 0.76 ~ 0.99 | 0.34 ~ 0.43 | 1.38 ~ 1.56 |
| **Allocator `hipFree/hipMalloc` (ms)** | **0.0** | **0.0** | **0.0** | **0.0** |

---

## 6. 跨框架性能对比与源码级根因分析（TorchTitan vs Megatron-LM-das）

基于严格同口径的 `B3 (3D1M-256E)` 及 `B4 (3D2M-256E)`（Megatron 启用 `TP=2+SP`）实测数据，两框架呈现出 **5 个极具指导意义的源码级差异**：

1. **显存架构差异（FSDP2 ZeRO-3 vs DistributedOptimizer ZeRO-1/2）**：
   - TorchTitan 通过 FSDP2 对 Dense 与 MoE 参数全部按 8 卡切分，`B3 (3D1M-256E)` 峰值显存仅 **46.27 GiB**；
   - Megatron 因 `--use-torch-fsdp2` 不支持 `EP>1`，采用 `DistributedOptimizer`，其 Dense 参数（含 `129280×7168×2 = 1.85B` Embed/Head）在每卡常驻全量 BF16 权重 + FP32 梯度桶（`6 B/param`），使 `B3 (3D1M-256E)` 多占 **8.51 GiB**（54.78 GiB），并使 `B4 (3D2M-256E)` 在 `TP=1` 下物理超出 64 GiB（切 `TP=2+SP` 后成功降至 **54.56 GiB**）。
2. **常规 GEMM 与数据搬运效率（Megatron 显著领先）**：
   - `B3 (3D1M-256E)` 上 Megatron（Transformer Engine）的 Regular GEMM 仅 **140.5 ms**（TorchTitan **223.2 ms**，**快 1.59×**），且 `Memcpy/Memset` 仅 **0.38 ms**（TorchTitan **30.8 ms**，**少 80×**）。
3. **Attention (FlashMLA) 效率（TorchTitan 显著领先）**：
   - `B3 (3D1M-256E)` 上 TorchTitan FlashMLA 仅 **38.4 ms**，而 Megatron 达 **109.7 ms**（**慢 2.86×**）；`B4 (3D2M-256E)` 上同样为 45 ms vs 136.5 ms。这 71 ms 的差距几乎抵消了 Megatron TE GEMM 的优势，是 Megatron 侧后续专项优化的头号计算抓手。
4. **默认通信重叠与 Allocator 稳定性**：
   - **TorchTitan**：默认 FSDP2 在 `B3 (3D1M-256E)` 上自带 **44.5%~51.1%** 异步计算通信重叠，使 `B3 (3D1M-256E)` 步时略胜 Megatron（780.5 ms vs 814.9 ms）；但在 `B4 (3D2M-256E)` 上因显存达 90.7% 触发单步 **5.33 s `hipFree`/`hipMalloc` 同步风暴**，被集合通信屏障放大导致步时暴涨至 5165.2 ms。
   - **Megatron**：在关闭 `--overlap-*` 的纯基线下，**Overlap = 0.0%**，234 ms 的 DistOpt AllGather/ReduceScatter 全部串行暴露（后续开启 `--overlap-param-gather --overlap-grad-reduce` 收益可期）；同时所有 PASS 组 `hipFree`/`hipMalloc` 均为 **0.0 ms**，在 `B4 (3D2M-256E)` 上以 **959.8 ms（5.38× 快于 TorchTitan）** 稳健跑满 200 步。
5. **整卡空专家（`R=0`）兼容性**：
   - 两个框架在真实分组限制路由 + `EP=8` 下均观测到严重的专家不均衡（**1.84× ~ 2.99×**）与整卡 0 token 输入（Megatron `B3 (3D1M-256E)` Rank 1/3/4/7 与 `B4 (3D2M-256E)` Rank 2 的 Grouped GEMM 均为 `0.00 ms`）。**Megatron + TE `GroupedLinear` 原生安全处理 `R=0`**，无需补丁；TorchTitan 的 `torch._grouped_mm` 必须依赖进程内短路补丁保持 autograd 图连通。

---

## 7. 复现命令（容器 `megatron-v01921204-dcu` 内）

```bash
# 10 步冒烟 / 200 步正式基线 / 16 步全 8-Rank Profiler
bash /workspace/Deepseek_v3/scripts/run_dsv3_megatron.sh --mode bench --config b1
bash /workspace/Deepseek_v3/scripts/run_dsv3_megatron.sh --mode bench --config b2
bash /workspace/Deepseek_v3/scripts/run_dsv3_megatron.sh --mode bench --config b3
bash /workspace/Deepseek_v3/scripts/run_dsv3_megatron.sh --mode bench --config b4
# 采集全 8-Rank Profiler Trace（--mode profile）
bash /workspace/Deepseek_v3/scripts/run_dsv3_megatron.sh --mode profile --config b3
```
