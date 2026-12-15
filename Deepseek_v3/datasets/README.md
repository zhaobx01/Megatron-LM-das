# DeepSeek-V3 减层基线数据集说明

请从 TorchTitan v0.4.0 源码根目录复制以下数据和分词器到本目录。

- **原始数据**：`tests/assets/c4_test/data.json`（4.75 MB，请复制为 `c4_test.jsonl`）
- **分词器**：`tests/assets/tokenizer/`（请复制为 `tokenizer/`）
- **Megatron mmap 预处理命令**（容器 `megatron-v01921204-dcu` 内）：
  ```bash
  python3 /workspace/Megatron-LM-das/3rdparty/Megatron-LM/tools/preprocess_data.py \
    --input /workspace/Deepseek_v3/datasets/c4_test.jsonl \
    --output-prefix /workspace/Deepseek_v3/datasets/c4_test \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model /workspace/Deepseek_v3/datasets/tokenizer \
    --workers 8 \
    --append-eod
  ```
- **生成文件**：`c4_test_text_document.bin` 与 `c4_test_text_document.idx`
- **注意**：`c4_test` 仅 ~4.6 MB，200 步训练会重复遍历多遍，Loss 下降仅反映数值健康与记忆能力，不代表真实预训练收敛。
