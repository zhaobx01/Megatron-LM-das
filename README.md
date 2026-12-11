# Megatron-LM-das v0.19.2 海光 DCU 基准评测与调优复现套件

本分支仅包含外挂评测与调优脚本 `dcu_bench/`（不含 Megatron 上游源码），由 `dcu_bench/env/setup_megatron.sh` 在目标服务器节点上自动拉取 `Megatron-LM-das` 的 **`core_v0.19.2`** 分支，实现零源码侵入的 Qwen3-8B 基线复现、系统调优验收与 Profiler 算子拆解。

---

## 目录结构

```text
dcu_bench/
├── env/
│   ├── start_container.sh   # 宿主机一键启动持久化 DCU 容器（挂载仓库根到 /workspace）
│   ├── setup_megatron.sh    # 容器内自动 clone core_v0.19.2 + PyTorch/TE/DCU 环境体检
│   ├── prepare_data.sh      # 一键生成 fixed_2048.jsonl 并转出 Megatron mmap (.bin/.idx)
│   └── wait_for_dcu.sh      # 内置 8 卡 DCU 空闲等待护栏
├── train/
│   ├── launch_pretrain.py   # 零侵入 pretrain_gpt.py 启动包装器
│   ├── run_baseline.sh      # 基线对齐评测（M1a FSDP2-FP32 / M1b FSDP2-BF16 / M2 原生 TP=2）
│   └── run_tuning.sh        # 全量消融（1a–1d2）+ Stage 2 + 一键验收（--stage verify）
├── analysis/
│   ├── parse_baseline.py    # 解析基线日志并输出跨框架对比表
│   ├── parse_tuning.py      # 解析调优日志自动生成 summary.json / summary.md
│   └── analyze_profile.py   # 解析 Chrome trace 按 GEMM / 拷贝 / 通信 / 空泡拆解耗时
└── profile/
    ├── profile_baseline.sh  # 抓取 M1 基线 ProfilerStep#34
    └── profile_tuned.sh     # 抓取调优最优组 ProfilerStep 并自动调用 analyze_profile.py
```

---

## 新服务器节点 4 步快速复现

### 1. 拉取分支并启动容器（宿主机）

```bash
git clone -b feat/dcu-v0.19.2 https://github.com/zhaobx01/Megatron-LM-das.git megatron-dcu
cd megatron-dcu

# 传入当前节点可用的海光 Megatron + DTK 镜像（如有代理可先 export HTTP_PROXY/HTTPS_PROXY）
IMAGE=<your-hygon-megatron-dtk-image> bash dcu_bench/env/start_container.sh
docker exec -it megatron-v0192-dcu bash
```

### 2. 容器内拉取 `core_v0.19.2` 并做环境体检

```bash
cd /workspace
bash dcu_bench/env/setup_megatron.sh
```

> 支持通过 `MEGATRON_REPO_URL` / `MEGATRON_BRANCH` 覆盖源码源；若节点上已有本地源码，可直接 `export MEGATRON_ROOT=/path/to/Megatron-LM-das`。

### 3. 准备同口径定长数据集（`SEQ=2048`）

```bash
# 将 Qwen3-8B tokenizer 放到 ./Qwen3-8B-tokenizer 或通过 TOKENIZER_PATH 指定
TOKENIZER_PATH=/path/to/Qwen3-8B-tokenizer bash dcu_bench/env/prepare_data.sh
```

### 4. 一键复现基线与已验证调优结果

```bash
# A. 跑与 TorchTitan 对齐的纯 FSDP2 基线（M1a / M1b / M2）：
bash dcu_bench/train/run_baseline.sh

# B. 一键验收基线参考 + 三个 200 步冠军配置（M_opt_A / M_opt_B / M_opt_FP8）：
bash dcu_bench/train/run_tuning.sh --stage verify

# 如需 40 步快速摸底（适合新节点初测）：
bash dcu_bench/train/run_tuning.sh --stage verify --iters 40
```

运行完成后，自动在 `dcu_bench/results/tuning_stage_verify/summary.md` 输出各组步时、单卡吞吐（`tok/s/GPU`）、TFLOP/s、峰值显存与 Loss 收敛表。

### 5. 可选：抓取 Profiler 算子拆解

```bash
bash dcu_bench/profile/profile_baseline.sh
bash dcu_bench/profile/profile_tuned.sh M_opt_A_gbs8_bf16 2 1 8
```
