# 量化感知蒸馏（QAD）精度

[English](./qad_acc.md)

## Qwen3-8B W2A16G64

量化感知蒸馏（QAD）可以恢复 2-bit 量化后损失的复杂推理和代码任务精度。使用相同的 Pile-10k 校准数据，在 AutoRound V2 之后加入 QAD，五项基准测试均有提升。其中，MATH-500 的平均分从 **25.00% 提升至 52.13%**；改用代码/数学校准数据集后，两次已报告评测的平均分达到 **86.10%**。

| 基准测试 | V2（Pile-10k） | V2 + QAD（Pile-10k） | V2 + QAD（代码/数学数据集） |
| --- | ---: | ---: | ---: |
| GSM8K | 76.72 / 74.91 / 76.95 | 86.50 / 86.20 / 85.82 | 90.98 / 90.98 |
| MATH-500 | 25.40 / 23.80 / 25.80 | 54.00 / 48.60 / 53.80 | 85.60 / 86.60 |
| GPQA-Diamond | 12.12 / 11.11 / 12.12 | 21.21 / 21.72 / 25.25 | 28.79 / 24.75 |
| HumanEval+ | 15.85 / 18.90 | 41.46 / 48.17 / 48.78 | 77.44 / 73.17 |
| MBPP+ | 39.95 / 40.74 | 56.08 / 51.59 / 55.03 | 64.29 / 63.76 |

**评测设置。** 使用 [EvalScope](https://github.com/modelscope/evalscope) 评测，表中分数为百分比。开启思考模式，温度为 `0.6`，生成采样 top-k 为 `20`，最大输出长度为 `32,768` tokens。评测种子为 `42`、`43`、`44`；只列出两个分数的单元格仅有两次已报告的结果。

**量化设置。** 模型为 `Qwen/Qwen3-8B`，权重 2 bit、激活 16 bit，分组大小为 64。Pile-10k 使用 512 个校准样本，每个样本长 2,048 tokens。SignRoundV2 迭代 1,000 步，学习率为 `2e-3`。QAD 的教师分布 top-k 为 `32`，与生成时的采样 top-k 无关。

## AutoRound V2 + QAD 命令

代码/数学校准数据集的构建方法见[示例](../examples/math_code_data/README_CN.md)。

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
