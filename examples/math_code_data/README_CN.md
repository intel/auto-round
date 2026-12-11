# Packed QAD 校准数据集

此示例复现 packed QAD 校准池使用的 Block-AP 采样配方。4,096 条混合数据包含
1,229 条数学、1,229 条代码、614 条科学、819 条通用对话和 205 条指令遵循数据。
配方固定了上游数据及 tokenizer 的版本，使用随机种子 42，并在导出前检查与留出评测集的重叠。

## 重新构建或导出

在独立的 Python 3.12 环境中，从仓库根目录运行。脚本会下载固定版本的上游数据并检查
与公开评测集的重叠，不需要已有的 Block-AP 归档，也不需要安装独立的 Block-AP 库。
中间文件默认用完即删；传入 `--work-dir` 可保留。

```shell
python -m pip install -r examples/math_code_data/requirements.txt
python -m examples.math_code_data.build_dataset --output calibration.jsonl
```

如果还要检查与 AIME 2024–2026 的重叠，请按来源条款获取题目，整理为包含
`id`、`year`、`problem` 和 `answer` 字段的 JSONL。这些输入不作为校准样本。
不提供时，选出的校准样本可能与开启 AIME 检查时不同。

```shell
python -m examples.math_code_data.prepare_aime90 --input aime2024.jsonl aime2025.jsonl aime2026.jsonl --output aime90
python -m examples.math_code_data.build_dataset --aime90 aime90 --work-dir math_code_build --output calibration.jsonl
```

如果已有原始 Block-AP 归档，可直接导出，无需下载或重新采样上游数据：

```shell
python -m examples.math_code_data.build_dataset --blockap math_code_build/archive/blockap --output calibration.jsonl
```

运行 AutoRound 时传入 `--dataset calibration.jsonl`。导出过程会验证记录 ID 和对话哈希，
保留归档中的窗口顺序，并写出完整对话的 `text`、`messages` 和来源信息。
2,048-token 窗口用于筛选源数据，JSONL 本身不截断对话。在指定 `--seqlen` 时，
实际可用的样本数取决于目标 tokenizer 和序列长度。

来源和授权见 [NOTICE](NOTICE)。本仓库不分发数据行。
