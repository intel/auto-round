# Math/Code 校准数据集

此示例使用随机种子 42 构建校准集。默认混合配方为 4,096 条样本；
`--nsamples` 可按原比例调整各来源的采样配额。

## 校准数据来源

| 类别 | 样本数 | 上游数据集与子集 |
|---|---:|---|
| 数学 | 1,229 | [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning)，`data/cot-*` |
| 代码 | 1,229 | [OpenCodeReasoning-2](https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2)，Python 训练样本 |
| 科学 | 614 | [OpenScienceReasoning-2](https://huggingface.co/datasets/nvidia/OpenScienceReasoning-2)，训练集 |
| 通用对话 | 819 | [Dolci-Think-SFT-7B](https://huggingface.co/datasets/allenai/Dolci-Think-SFT-7B)，WildChat 子集 |
| 指令遵循 | 205 | [Dolci-Think-SFT-7B](https://huggingface.co/datasets/allenai/Dolci-Think-SFT-7B)，`if_qwq_reasoning_verified_filtered_decontam_v2` 子集 |

代码原题来自 [TACO](https://huggingface.co/datasets/BAAI/TACO)、[APPS](https://huggingface.co/datasets/codeparrot/apps)、[Code Contests](https://huggingface.co/datasets/deepmind/code_contests) 和 [Codeforces](https://huggingface.co/datasets/open-r1/codeforces)。上游数据版本和子集筛选条件记录在 [sampling_recipe.json](sampling_recipe.json) 和 [dataset_sources.py](dataset_sources.py)。

## 去重与评测集重叠检查

构建时会剔除校准集内部完全或近似重复的提示词，并沿用原实验固定版本的公开评测集，
通过归一化后的精确匹配、包含匹配和近似匹配筛掉重叠样本。评测数据不参与校准采样。

| 类别 | 默认检查的评测数据 |
|---|---|
| 数学 | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)、[MATH 测试集](https://huggingface.co/datasets/EleutherAI/hendrycks_math)、[GSM8K 测试集](https://huggingface.co/datasets/openai/gsm8k)、[AMC 2023](https://huggingface.co/datasets/math-ai/amc23)、公开的 [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) 和 [AIME 2025](https://huggingface.co/datasets/opencompass/AIME2025) |
| 科学与知识 | [GPQA Diamond](https://github.com/idavidrein/gpqa)、[MMLU](https://huggingface.co/datasets/cais/mmlu)、[MMLU-Redux 2.0](https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0)、[ARC Easy/Challenge](https://huggingface.co/datasets/allenai/ai2_arc)、[OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) |
| 代码 | [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval)、[MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)、[LiveCodeBench v6](https://huggingface.co/datasets/livecodebench/code_generation_lite) |
| 指令遵循 | [IFEval](https://huggingface.co/datasets/google/IFEval)、[IFBench](https://huggingface.co/datasets/allenai/IFBench_test) |
| 其他 | [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag)、[PIQA](https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip)、[Social IQa](https://storage.googleapis.com/ai2-mosaic/public/socialiqa/socialiqa-train-dev.zip)、[TruthfulQA](https://huggingface.co/datasets/truthfulqa/truthful_qa)、[WinoGrande](https://huggingface.co/datasets/allenai/winogrande) |

具体版本、数据划分和字段见 [prepare_benchmark_texts.py](prepare_benchmark_texts.py)。
[IFEvalG 规则表](https://github.com/allenai/open-instruct/tree/99b1ee970490a2d0d5664663eb0b1acc410b944c/open_instruct/IFEvalG)
单独用于筛除约束互相冲突的指令。

## 重新构建或导出

在独立的 Python 3.12 环境中，从仓库根目录运行。脚本会下载固定版本的上游数据并检查
与公开评测集的重叠，不需要已有的 Block-AP 归档，也不需要安装独立的 Block-AP 库。
中间文件默认用完即删；传入 `--work-dir` 可保留。

```shell
python -m pip install -r examples/math_code_data/requirements.txt
python -m examples.math_code_data.build_dataset --nsamples 1024 --seqlen 2048 --output calibration.jsonl
```

`--seqlen` 指定对话渲染后的最少 token 数（默认 2,048）。
构建器使用配方固定的 Qwen3 tokenizer 和对话模板做长度检查，不加载模型权重。
可以用 `--tokenizer` 指定带兼容 Qwen3 对话模板的本地 tokenizer。

要复现原实验针对本地 AIME 2024–2026 评测集的额外重叠检查，请按来源条款获取题目，
整理为包含 `id`、`year`、`problem` 和 `answer` 字段的 JSONL。
不提供此输入时，公开版 AIME 2024/2025 仍会检查，但选出的样本可能与原实验不同。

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
JSONL 不截断对话。AutoRound 会重新分词，实际可用的样本数取决于量化时使用的
tokenizer、文本格式和序列长度。

来源和授权见 [NOTICE](NOTICE)。本仓库不分发数据行。
