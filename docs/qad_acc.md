# Quantization-Aware Distillation (QAD) Accuracy

[简体中文](./qad_acc_CN.md)

## Qwen3-8B on W2A16G64

Quantization-aware distillation (QAD) recovers accuracy on complex reasoning and coding tasks after 2-bit quantization. With the same Pile-10k calibration data, adding QAD after AutoRound V2 improves all five benchmarks. On MATH-500, the mean score rises from **25.00% to 52.13%**. With the code/math calibration dataset, it reaches **86.10%** across the two reported runs.

| Benchmark | V2 (Pile-10k) | V2 + QAD (Pile-10k) | V2 + QAD (Code/Math Dataset) |
| --- | ---: | ---: | ---: |
| GSM8K | 76.72 / 74.91 / 76.95 | 86.50 / 86.20 / 85.82 | 90.98 / 90.98 |
| MATH-500 | 25.40 / 23.80 / 25.80 | 54.00 / 48.60 / 53.80 | 85.60 / 86.60 |
| GPQA-Diamond | 12.12 / 11.11 / 12.12 | 21.21 / 21.72 / 25.25 | 28.79 / 24.75 |
| HumanEval+ | 15.85 / 18.90 | 41.46 / 48.17 / 48.78 | 77.44 / 73.17 |
| MBPP+ | 39.95 / 40.74 | 56.08 / 51.59 / 55.03 | 64.29 / 63.76 |

**Evaluation.** Scores are percentages from [EvalScope](https://github.com/modelscope/evalscope), with thinking enabled, temperature `0.6`, sampling top-k `20`, and a maximum output length of `32,768` tokens. Evaluation seeds were `42`, `43`, and `44`; cells with two values show only the two reported runs.

**Quantization.** The model is `Qwen/Qwen3-8B` with 2-bit weights, 16-bit activations, and group size 64. The Pile-10k setup uses 512 calibration samples at 2,048 tokens each. SignRoundV2 uses 1,000 iterations and a learning rate of `2e-3`. QAD's teacher top-k is `32`, separate from the generation sampling top-k.

## AutoRound V2 + QAD command

To build the code/math calibration dataset, see the [Math/Code Data example](../examples/math_code_data/README.md).

The following command configures the V2 + QAD pipeline with Pile-10k and exports fake-quantized weights for evaluation. EvalScope runs separately with the generation settings above.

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
