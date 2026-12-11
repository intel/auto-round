# 量化感知蒸馏（QAD）精度

[English](./qad_acc.md)

## Qwen3-8B W2A16G64

量化感知蒸馏（QAD）可以恢复 2-bit 量化后损失的复杂推理和代码任务精度。使用相同的 Pile-10k 校准数据，在 AutoRound V2 之后加入 QAD，五项基准测试均有提升。其中，MATH-500 的平均分从 **25.00% 提升至 52.13%**；改用代码/数学校准数据集后，两次已报告评测的平均分达到 **86.10%**。不过目前我们不是特别推荐这个标定数据集，因为有潜在的过拟合问题。

| 基准测试 | V2（Pile-10k） | V2 + QAD（Pile-10k） | V2 + QAD（代码/数学数据集） |
| --- | ---: | ---: | ---: |
| GSM8K | 76.72 / 74.91 / 76.95 | 86.50 / 86.20 / 85.82 | 90.98 / 90.98 |
| MATH-500 | 25.40 / 23.80 / 25.80 | 54.00 / 48.60 / 53.80 | 85.60 / 86.60 |
| GPQA-Diamond | 12.12 / 11.11 / 12.12 | 21.21 / 21.72 / 25.25 | 28.79 / 24.75 |
| HumanEval+ | 15.85 / 18.90 | 41.46 / 48.17 / 48.78 | 77.44 / 73.17 |
| MBPP+ | 39.95 / 40.74 | 56.08 / 51.59 / 55.03 | 64.29 / 63.76 |

**使用建议：** 通用校准请使用 Pile-10k。代码/数学数据集仅作为实验对照，不推荐用于通用校准。我们的假设是：即使做了评测数据重叠筛查，这种校准数据配比仍可能对本组基准中的任务类型产生严重过拟合。现有结果既不能证明发生了过拟合，也不能证明这些提升能迁移到其他任务。

**评测设置。** 使用 [EvalScope](https://github.com/modelscope/evalscope) 评测，表中分数为百分比。开启思考模式，温度为 `0.6`，生成采样 top-k 为 `20`，最大输出长度为 `32,768` tokens。评测种子为 `42`、`43`、`44`；只列出两个分数的单元格仅有两次已报告的结果。

**量化设置。** 模型为 `Qwen/Qwen3-8B`，权重 2 bit、激活 16 bit，分组大小为 64。Pile-10k 使用 512 个校准样本，每个样本长 2,048 tokens。SignRoundV2 迭代 1,000 步，学习率为 `2e-3`。QAD 的教师分布 top-k 为 `32`，与生成时的采样 top-k 无关。

## 使用 Pile-10k 运行 AutoRound V2 + QAD

以下命令使用 Pile-10k 运行 V2 + QAD，并导出用于评测的伪量化权重。EvalScope 需按上面的生成设置单独运行。

```bash
python -m auto_round \
    --model Qwen/Qwen3-8B \
    --scheme W2A16 --group_size 64 \
    --alg_configs auto_round_v2,qad --enable_alg_ext \
    --dataset NeelNanda/pile-10k --nsamples 512 --seqlen 2048 \
    --iters 1000 --lr 2e-3 \
    --qad_iters 1000 --qad_lr 2e-3 --qad_lora_rank 64 \
    --qad_optimizer signround --qad_loss tk --topk 32 \
    --seed 42 --format fake --output_dir ./qwen3-8b-w2a16g64-v2-qad
```

## 使用代码/数学数据校准（实验性）

在独立的 Python 3.12 环境中，从仓库根目录构建本地 JSONL 文件。构建脚本会下载固定版本的源数据，并筛查与评测数据的重叠。数据来源和筛查规则见[代码/数学校准数据示例](../examples/math_code_data/README_CN.md)。

```bash
python -m pip install -r examples/math_code_data/requirements.txt
python -m examples.math_code_data.build_dataset --nsamples 1024 --seqlen 2048 --output math_code_calibration.jsonl
```

切换到 AutoRound 环境后，在同一目录运行下列命令。`--dataset` 直接读取 JSONL，无需注册数据集。构建脚本导出 1,024 条对话，量化命令请求 512 个校准样本。AutoRound 会重新分词，因此并非每条对话都一定满足量化时的序列长度要求。此处是使用示例，不保证精确复现表中的代码/数学实验。

```bash
python -m auto_round \
    --model Qwen/Qwen3-8B \
    --scheme W2A16 --group_size 64 \
    --alg_configs auto_round_v2,qad --enable_alg_ext \
    --dataset math_code_calibration.jsonl --nsamples 512 --seqlen 2048 \
    --iters 1000 --lr 2e-3 \
    --qad_iters 1000 --qad_lr 2e-3 --qad_lora_rank 64 \
    --qad_optimizer signround --qad_loss tk --topk 32 \
    --seed 42 --format fake --output_dir qwen3-8b-w2a16g64-v2-qad-math-code
```
