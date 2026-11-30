# W4A4/W8A8 Quantization Scheme Evaluation Report

**Models:** Llama-3.1-8B-Instruct, Phi-4, Qwen2.5-7B-Instruct, Qwen3-32B  
**Evaluation status:** The original 12 schemes are complete (48/48); all seven additional schemes are complete across four models and two task stages (56/56).

## Executive Summary

Across all 19 quantized schemes, the best accuracy–storage choices lie on a small frontier: `EXP-FP4-UE5M3-G32` (4.25 BPW, 77.74%), `EXP-UINT4-ZP-UE5M3-G32` (4.375 BPW, 78.15%), `EXP-FP4-E4M3-GS` (4.5 BPW, 78.57%), `EXP-UINT4-ZP-UE5M3` (4.75 BPW, 79.23%), `EXP-UINT4-ZP-BF16` (5.25 BPW, 79.72%), and `EXP-FP8-UE5M3-G32` (8.25 BPW, 80.47%). Thus the highest score is not automatically the best deployment choice: the 4.75-BPW scheme gives up 1.24 points versus FP8 while using 3.5 fewer theoretical bits per weight.

For a compact W4 deployment, `EXP-UINT4-ZP-UE5M3` is the strongest balance: 79.23% mean, 1.21 points below BF16, at 4.75 BPW (about 70% fewer theoretical weight bits than BF16). Moving to `EXP-UINT4-ZP-BF16` gains 0.49 points for another 0.5 BPW. If the accuracy-loss budget is very tight, `EXP-FP8-UE5M3-G32` reaches 80.47%, effectively level with the 80.44% BF16 point estimate, but costs 8.25 BPW. These are storage/accuracy comparisons, not measured speed results.

The four-metric mean is a screening summary, not a substitute for task-specific or model-specific selection. All scores are single-run point estimates; small differences, especially the 0.03-point FP8-over-BF16 gap, are not evidence of a statistically reliable gain.

## Experimental Method

- **Models:** Llama-3.1-8B-Instruct, Phi-4, Qwen2.5-7B-Instruct, Qwen3-32B.
- **Quantization:** W4A4 (group size 16 or 32) and W8A8 (group size 32), with activations in the same format as the weights, round-to-nearest (RTN), fake-quantization evaluation. See Scheme Definitions for each scheme's group size.
- **Calibration:** The RTN path does not consume calibration data.
- **Random seed:** 42.
- **Likelihood tasks:** MMLU accuracy, HellaSwag accuracy and normalized accuracy, PIQA accuracy and normalized accuracy; evaluation dtype BF16. Batch size varied across models and runs.
- **Generation task:** GSM8K, 5-shot greedy decoding, BF16 evaluation dtype, batch size 8, maximum generation length 1024 tokens.
- **New-scheme runs:** One GPU per task; likelihood tasks use batch size 64 and GSM8K uses 16 by default. These are halved to 32 and 8 for Qwen3-32B. On OOM, batch size is halved and the job is retried at the front of the queue. All 56 task-stage results are complete.
- **Reporting:** All values below are percentages. The four-metric mean is the arithmetic mean of GSM8K strict-match, MMLU accuracy, HellaSwag normalized accuracy, and PIQA normalized accuracy. The four-model mean weights each model equally. BF16 is the unquantized baseline.

## Scheme Definitions

The original 12 schemes use 4-bit weights and activations with group size 16. New entries include group-size-32 W4A4 and W8A8 schemes, plus standard group-size-16 NVFP4; activations use the same format as weights.

| Scheme | Weight/activation code representation | Per-group scale and offset | Weight BPW |
| --- | --- | --- | ---: |
| `EXP-FP4-UE5M3` | Signed E2M1 FP4; representable magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 | Nonnegative UE5M3 scale; no zero-point | 4.5 |
| `EXP-FP4-BF16` | Signed E2M1 FP4 | Nonnegative BF16 scale; no zero-point | 5.0 |
| `EXP-FP4-FP16` | Signed E2M1 FP4 | Nonnegative FP16 scale; no zero-point | 5.0 |
| `EXP-INT4-E4M3` | Signed integer codes `[-8, 7]` | Signed E4M3 scale; scale sign selects which side uses the larger magnitude endpoint | 4.5 |
| `EXP-INT4-BF16` | Signed integer codes `[-8, 7]` | Signed BF16 scale; scale sign selects which side uses the larger magnitude endpoint | 5.0 |
| `EXP-INT4-FP16` | Signed integer codes `[-8, 7]` | Signed FP16 scale; scale sign selects which side uses the larger magnitude endpoint | 5.0 |
| `EXP-INT4-UE5M3` | Symmetric signed integer codes `[-7, 7]` | Nonnegative UE5M3 scale | 4.5 |
| `EXP-INT4-UBF16` | Symmetric signed integer codes `[-7, 7]` | Nonnegative BF16 scale | 5.0 |
| `EXP-INT4-UFP16` | Symmetric signed integer codes `[-7, 7]` | Nonnegative FP16 scale | 5.0 |
| `EXP-UINT4-ZP-UE5M3` | Unsigned integer codes `[0, 15]` | Nonnegative UE5M3 scale and per-group zero-point | 4.75* |
| `EXP-UINT4-ZP-BF16` | Unsigned integer codes `[0, 15]` | Nonnegative BF16 scale and per-group zero-point | 5.25* |
| `EXP-UINT4-ZP-FP16` | Unsigned integer codes `[0, 15]` | Nonnegative FP16 scale and per-group zero-point | 5.25* |
| `EXP-FP4-UE5M3-G32` | Signed E2M1 FP4 | Group size 32; nonnegative UE5M3 scale | 4.25 |
| `EXP-INT4-E4M3-G32` | Signed integer codes `[-8, 7]` | Group size 32; signed E4M3 scale | 4.25 |
| `EXP-UINT4-ZP-UE5M3-G32` | Unsigned integer codes `[0, 15]` | Group size 32; nonnegative UE5M3 scale and per-group zero-point | 4.375* |
| `EXP-FP4-E4M3-GS` | Signed E2M1 FP4 | Group size 16; E4M3 scale and global scale | 4.5** |
| `EXP-INT8-E4M3-G32` | Signed integer codes `[-128, 127]` | Group size 32; signed E4M3 scale | 8.25 |
| `EXP-UINT8-ZP-UE5M3-G32` | Unsigned integer codes `[0, 255]` | Group size 32; nonnegative UE5M3 scale and per-group zero-point | 8.5*** |
| `EXP-FP8-UE5M3-G32` | E4M3FN FP8 | Group size 32; nonnegative UE5M3 scale | 8.25 |

For zero-point schemes, unsigned storage codes represent values around a per-group zero-point; the reconstructed values may be negative. `U` in `UE5M3`, `UBF16`, and `UFP16` identifies a nonnegative scale, not an unsigned floating-point encoding.

Weight BPW (bits per weight) is the theoretical storage cost: `BPW = weight_bits + scale_bits / group_size + zero_point_bits / group_size`, with 8-bit E4M3/UE5M3 scales and 16-bit BF16/FP16 scales. `*` assumes 4-bit packed zero-points; `***` assumes 8-bit zero-points; `**` excludes the model-shared global scale in standard NVFP4. Container alignment and padding are excluded.

## Accuracy Results

### Four-Metric Mean by Scheme

Each model column is the four-metric mean for that model. Rows are sorted by the four-model mean; bold marks the best quantized scheme in each score column. Among W4A4 schemes, `EXP-UINT4-ZP-BF16` is best in every column.

| Scheme | BPW | Llama-3.1-8B-Instruct | Phi-4 | Qwen2.5-7B-Instruct | Qwen3-32B | Four-model mean | Δ vs BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 16 | 76.24 | 82.67 | 78.53 | 84.32 | 80.44 | — |
| `EXP-FP8-UE5M3-G32` | 8.25 | **75.95** | **82.85** | **78.53** | **84.54** | **80.47** | +0.03 |
| `EXP-UINT8-ZP-UE5M3-G32` | 8.5*** | 75.28 | 82.47 | 77.34 | 84.28 | 79.84 | -0.60 |
| `EXP-INT8-E4M3-G32` | 8.25 | 74.42 | 82.61 | 77.73 | 84.23 | 79.75 | -0.69 |
| `EXP-UINT4-ZP-BF16` | 5.25* | 75.14 | 82.17 | 77.94 | 83.65 | 79.72 | -0.72 |
| `EXP-UINT4-ZP-FP16` | 5.25* | 74.49 | 81.98 | 77.35 | 83.28 | 79.27 | -1.17 |
| `EXP-UINT4-ZP-UE5M3` | 4.75* | 73.99 | 81.94 | 77.54 | 83.43 | 79.23 | -1.21 |
| `EXP-INT4-BF16` | 5.0 | 73.25 | 81.81 | 77.86 | 82.66 | 78.89 | -1.55 |
| `EXP-INT4-FP16` | 5.0 | 72.91 | 81.81 | 77.86 | 82.66 | 78.81 | -1.63 |
| `EXP-FP4-E4M3-GS` | 4.5** | 72.27 | 81.69 | 76.83 | 83.48 | 78.57 | -1.87 |
| `EXP-FP4-UE5M3` | 4.5 | 71.00 | 81.51 | 77.73 | 83.51 | 78.44 | -2.00 |
| `EXP-FP4-BF16` | 5.0 | 71.14 | 81.61 | 77.75 | 83.17 | 78.42 | -2.02 |
| `EXP-FP4-FP16` | 5.0 | 70.98 | 81.50 | 77.53 | 83.56 | 78.39 | -2.05 |
| `EXP-UINT4-ZP-UE5M3-G32` | 4.375* | 72.11 | 81.51 | 76.41 | 82.58 | 78.15 | -2.29 |
| `EXP-INT4-UFP16` | 5.0 | 72.62 | 81.70 | 76.05 | 81.93 | 78.07 | -2.37 |
| `EXP-INT4-E4M3` | 4.5 | 70.61 | 81.48 | 76.93 | 83.01 | 78.01 | -2.43 |
| `EXP-INT4-UBF16` | 5.0 | 72.40 | 81.38 | 75.86 | 81.65 | 77.82 | -2.62 |
| `EXP-FP4-UE5M3-G32` | 4.25 | 70.53 | 81.22 | 76.05 | 83.17 | 77.74 | -2.70 |
| `EXP-INT4-UE5M3` | 4.5 | 71.74 | 81.03 | 75.77 | 81.78 | 77.58 | -2.86 |
| `EXP-INT4-E4M3-G32` | 4.25 | 69.33 | 81.39 | 75.94 | 81.12 | 76.95 | -3.49 |

### Per-Task Four-Model Mean

Bold marks the best quantized scheme in each column.

| Scheme | GSM8K strict-match | MMLU acc | HellaSwag acc_norm | PIQA acc_norm |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 85.22 | 74.34 | 81.07 | 81.14 |
| `EXP-FP8-UE5M3-G32` | **85.67** | **74.12** | **80.86** | **81.22** |
| `EXP-UINT8-ZP-UE5M3-G32` | 83.81 | 74.07 | 80.54 | 80.94 |
| `EXP-INT8-E4M3-G32` | 83.62 | 73.78 | 80.85 | 80.74 |
| `EXP-UINT4-ZP-BF16` | 84.72 | 73.30 | 80.32 | 80.55 |
| `EXP-UINT4-ZP-FP16` | 83.53 | 73.16 | 80.40 | 80.01 |
| `EXP-UINT4-ZP-UE5M3` | 83.26 | 72.94 | 80.32 | 80.39 |
| `EXP-INT4-BF16` | 82.90 | 72.89 | 80.11 | 79.67 |
| `EXP-INT4-FP16` | 82.41 | 72.98 | 80.12 | 79.73 |
| `EXP-FP4-E4M3-GS` | 82.47 | 72.39 | 79.67 | 79.75 |
| `EXP-FP4-UE5M3` | 81.98 | 72.37 | 79.72 | 79.69 |
| `EXP-FP4-BF16` | 81.50 | 72.46 | 80.01 | 79.69 |
| `EXP-FP4-FP16` | 81.39 | 72.40 | 79.96 | 79.82 |
| `EXP-UINT4-ZP-UE5M3-G32` | 81.31 | 72.26 | 79.19 | 79.86 |
| `EXP-INT4-UFP16` | 80.54 | 72.38 | 79.73 | 79.65 |
| `EXP-INT4-E4M3` | 81.58 | 71.66 | 79.51 | 79.28 |
| `EXP-INT4-UBF16` | 79.72 | 72.57 | 79.63 | 79.37 |
| `EXP-FP4-UE5M3-G32` | 80.21 | 71.51 | 79.60 | 79.64 |
| `EXP-INT4-UE5M3` | 78.39 | 72.47 | 79.59 | 79.86 |
| `EXP-INT4-E4M3-G32` | 78.81 | 70.98 | 78.85 | 79.15 |

## Findings and Conclusion

1. **Overall, balance accuracy against average bits per weight (BPW).** The measured accuracy–BPW frontier across the 19 quantized schemes is `EXP-FP4-UE5M3-G32` (4.25 BPW, 77.74%), `EXP-UINT4-ZP-UE5M3-G32` (4.375, 78.15%), `EXP-FP4-E4M3-GS` (4.5, 78.57%), `EXP-UINT4-ZP-UE5M3` (4.75, 79.23%), `EXP-UINT4-ZP-BF16` (5.25, 79.72%), and `EXP-FP8-UE5M3-G32` (8.25, 80.47%). Choose a point according to the acceptable accuracy loss and storage budget, rather than selecting by score alone.
2. **Batch 1: the original 12 group-size-16 W4A4 schemes.** Their four-model means span 77.58%–79.72% at 4.5–5.25 BPW, a 0.72–2.86 point loss from BF16. `EXP-UINT4-ZP-UE5M3` is the balanced option at 4.75 BPW/79.23%; the 5.25-BPW BF16-scale variant gains 0.49 points, while the 4.5-BPW `EXP-FP4-UE5M3` is the lower-storage choice at 78.44%. Within matched INT4 formats, `[-8, 7]` codes outperform symmetric `[-7, 7]` codes in these runs, with no additional theoretical BPW at a matched scale format.
3. **Batch 2a: the three new W4 schemes.** The group-size-32 schemes use 4.25–4.375 BPW and score 76.95%–78.15%; the zero-point variant is the strongest of these at 78.15%. Standard NVFP4 (`EXP-FP4-E4M3-GS`) reaches 78.57% at 4.5 BPW, improving on the 4.5-BPW `EXP-FP4-UE5M3` baseline by 0.13 points. These are useful where low weight storage is the main constraint, but their 1.87–3.49 point mean loss versus BF16 may be unacceptable for accuracy-sensitive workloads.
4. **Batch 2b: the three new W8 schemes.** At 8.25–8.5 BPW, means are 79.75%–80.47%, ranging from 0.69 points below to 0.03 points above the BF16 point estimate. FP8 is the strongest accuracy result, but relative to the 4.75-BPW UINT4 zero-point scheme it gains 1.24 points for 3.5 additional BPW. The extra bits may increase weight storage and memory traffic; whether they improve or reduce end-to-end compute cost depends on supported low-bit kernels and hardware, neither of which was benchmarked here.
5. **Compute-cost and acceptance limits.** This study reports fake-quantized accuracy and theoretical weight BPW, not latency, throughput, energy, or peak deployment memory. It therefore cannot establish a speedup or a full system-cost ranking. Before deployment, measure the target kernels and hardware, and apply per-model/per-task acceptance thresholds; the reported four-metric averages can hide larger losses on an individual task. Differences from a single run, including FP8's +0.03-point mean over BF16, should be treated as ties until repeated evaluation establishes otherwise.

These findings apply to these four models, this configuration, and a single evaluation run. They do not establish statistical significance or guarantee the same ranking on other models or inference backends.

## Details

### Full Results

Scores are percentages.

| Model | Scheme | GSM8K strict-match | MMLU acc | HellaSwag acc_norm | PIQA acc_norm |
| --- | --- | ---: | ---: | ---: | ---: |
| Llama-3.1-8B-Instruct | BF16 | 76.72 | 68.07 | 79.17 | 81.01 |
| Llama-3.1-8B-Instruct | `EXP-FP4-UE5M3` | 63.84 | 63.67 | 77.49 | 79.00 |
| Llama-3.1-8B-Instruct | `EXP-INT4-E4M3` | 65.13 | 62.04 | 76.71 | 78.56 |
| Llama-3.1-8B-Instruct | `EXP-INT4-UE5M3` | 64.97 | 64.39 | 78.32 | 79.27 |
| Llama-3.1-8B-Instruct | `EXP-UINT4-ZP-UE5M3` | 71.57 | 65.48 | 78.72 | 80.20 |
| Llama-3.1-8B-Instruct | `EXP-FP4-BF16` | 63.46 | 64.00 | 78.22 | 78.89 |
| Llama-3.1-8B-Instruct | `EXP-FP4-FP16` | 62.32 | 63.78 | 78.05 | 79.76 |
| Llama-3.1-8B-Instruct | `EXP-INT4-UBF16` | 67.10 | 64.76 | 78.34 | 79.38 |
| Llama-3.1-8B-Instruct | `EXP-INT4-UFP16` | 68.16 | 64.29 | 78.47 | 79.54 |
| Llama-3.1-8B-Instruct | `EXP-UINT4-ZP-BF16` | 75.44 | 66.00 | 78.52 | 80.58 |
| Llama-3.1-8B-Instruct | `EXP-UINT4-ZP-FP16` | 73.54 | 65.95 | 78.54 | 79.92 |
| Llama-3.1-8B-Instruct | `EXP-INT4-BF16` | 70.05 | 65.04 | 78.52 | 79.38 |
| Llama-3.1-8B-Instruct | `EXP-INT4-FP16` | 68.08 | 65.38 | 78.54 | 79.65 |
| Phi-4 | BF16 | 90.67 | 76.86 | 81.98 | 81.18 |
| Phi-4 | `EXP-FP4-UE5M3` | 88.86 | 75.67 | 81.00 | 80.52 |
| Phi-4 | `EXP-INT4-E4M3` | 88.55 | 75.42 | 81.14 | 80.79 |
| Phi-4 | `EXP-INT4-UE5M3` | 85.82 | 76.11 | 81.00 | 81.18 |
| Phi-4 | `EXP-UINT4-ZP-UE5M3` | 89.23 | 75.99 | 81.26 | 81.28 |
| Phi-4 | `EXP-FP4-BF16` | 88.48 | 75.92 | 81.02 | 81.01 |
| Phi-4 | `EXP-FP4-FP16` | 88.63 | 76.06 | 80.96 | 80.36 |
| Phi-4 | `EXP-INT4-UBF16` | 88.02 | 75.77 | 81.03 | 80.69 |
| Phi-4 | `EXP-INT4-UFP16` | 89.08 | 76.09 | 81.06 | 80.58 |
| Phi-4 | `EXP-UINT4-ZP-BF16` | 90.22 | 75.92 | 81.36 | 81.18 |
| Phi-4 | `EXP-UINT4-ZP-FP16` | 89.76 | 75.78 | 81.30 | 81.07 |
| Phi-4 | `EXP-INT4-BF16` | 88.78 | 76.47 | 81.20 | 80.79 |
| Phi-4 | `EXP-INT4-FP16` | 88.78 | 76.47 | 81.20 | 80.79 |
| Qwen2.5-7B-Instruct | BF16 | 81.58 | 71.64 | 80.52 | 80.36 |
| Qwen2.5-7B-Instruct | `EXP-FP4-UE5M3` | 83.24 | 70.57 | 79.04 | 78.07 |
| Qwen2.5-7B-Instruct | `EXP-INT4-E4M3` | 81.96 | 69.69 | 78.44 | 77.64 |
| Qwen2.5-7B-Instruct | `EXP-INT4-UE5M3` | 75.59 | 70.11 | 78.55 | 78.84 |
| Qwen2.5-7B-Instruct | `EXP-UINT4-ZP-UE5M3` | 81.20 | 70.67 | 79.24 | 79.05 |
| Qwen2.5-7B-Instruct | `EXP-FP4-BF16` | 83.17 | 70.25 | 79.07 | 78.51 |
| Qwen2.5-7B-Instruct | `EXP-FP4-FP16` | 82.64 | 70.35 | 79.20 | 77.91 |
| Qwen2.5-7B-Instruct | `EXP-INT4-UBF16` | 76.88 | 70.05 | 78.86 | 77.64 |
| Qwen2.5-7B-Instruct | `EXP-INT4-UFP16` | 77.03 | 70.11 | 78.76 | 78.29 |
| Qwen2.5-7B-Instruct | `EXP-UINT4-ZP-BF16` | 81.27 | 71.41 | 79.57 | 79.49 |
| Qwen2.5-7B-Instruct | `EXP-UINT4-ZP-FP16` | 80.44 | 71.14 | 79.70 | 78.13 |
| Qwen2.5-7B-Instruct | `EXP-INT4-BF16` | 83.55 | 70.36 | 79.11 | 78.40 |
| Qwen2.5-7B-Instruct | `EXP-INT4-FP16` | 83.55 | 70.36 | 79.11 | 78.40 |
| Qwen3-32B | BF16 | 91.89 | 80.79 | 82.60 | 82.00 |
| Qwen3-32B | `EXP-FP4-UE5M3` | 91.96 | 79.57 | 81.34 | 81.18 |
| Qwen3-32B | `EXP-INT4-E4M3` | 90.67 | 79.48 | 81.76 | 80.14 |
| Qwen3-32B | `EXP-INT4-UE5M3` | 87.19 | 79.28 | 80.50 | 80.14 |
| Qwen3-32B | `EXP-UINT4-ZP-UE5M3` | 91.05 | 79.60 | 82.05 | 81.01 |
| Qwen3-32B | `EXP-FP4-BF16` | 90.90 | 79.66 | 81.74 | 80.36 |
| Qwen3-32B | `EXP-FP4-FP16` | 91.96 | 79.42 | 81.63 | 81.23 |
| Qwen3-32B | `EXP-INT4-UBF16` | 86.88 | 79.69 | 80.27 | 79.76 |
| Qwen3-32B | `EXP-INT4-UFP16` | 87.87 | 79.01 | 80.64 | 80.20 |
| Qwen3-32B | `EXP-UINT4-ZP-BF16` | 91.96 | 79.86 | 81.83 | 80.96 |
| Qwen3-32B | `EXP-UINT4-ZP-FP16` | 90.37 | 79.78 | 82.06 | 80.90 |
| Qwen3-32B | `EXP-INT4-BF16` | 89.23 | 79.70 | 81.60 | 80.09 |
| Qwen3-32B | `EXP-INT4-FP16` | 89.23 | 79.69 | 81.62 | 80.09 |

### New-Scheme Results

Values are populated from the completed JSON results for GSM8K strict-match, MMLU acc, HellaSwag acc_norm, and PIQA acc_norm.

| Model | Scheme | GSM8K strict-match | MMLU acc | HellaSwag acc_norm | PIQA acc_norm |
| --- | --- | ---: | ---: | ---: | ---: |
| Llama-3.1-8B-Instruct | `EXP-FP8-UE5M3-G32` | 76.50 | 67.36 | 78.93 | 81.01 |
| Llama-3.1-8B-Instruct | `EXP-UINT8-ZP-UE5M3-G32` | 74.75 | 67.76 | 77.65 | 80.96 |
| Llama-3.1-8B-Instruct | `EXP-INT8-E4M3-G32` | 72.48 | 66.17 | 78.68 | 80.36 |
| Llama-3.1-8B-Instruct | `EXP-FP4-E4M3-GS` | 68.01 | 63.89 | 77.33 | 79.87 |
| Llama-3.1-8B-Instruct | `EXP-UINT4-ZP-UE5M3-G32` | 68.01 | 64.10 | 75.74 | 80.58 |
| Llama-3.1-8B-Instruct | `EXP-FP4-UE5M3-G32` | 63.08 | 62.60 | 77.08 | 79.38 |
| Llama-3.1-8B-Instruct | `EXP-INT4-E4M3-G32` | 62.17 | 60.59 | 76.37 | 78.18 |
| Phi-4 | `EXP-FP8-UE5M3-G32` | 90.83 | 77.05 | 81.96 | 81.56 |
| Phi-4 | `EXP-INT8-E4M3-G32` | 90.75 | 76.77 | 81.85 | 81.07 |
| Phi-4 | `EXP-UINT8-ZP-UE5M3-G32` | 90.07 | 76.77 | 81.97 | 81.07 |
| Phi-4 | `EXP-FP4-E4M3-GS` | 89.31 | 75.96 | 80.97 | 80.52 |
| Phi-4 | `EXP-UINT4-ZP-UE5M3-G32` | 89.01 | 75.59 | 80.94 | 80.52 |
| Phi-4 | `EXP-INT4-E4M3-G32` | 88.48 | 75.05 | 80.80 | 81.23 |
| Phi-4 | `EXP-FP4-UE5M3-G32` | 87.57 | 75.25 | 80.83 | 81.23 |
| Qwen2.5-7B-Instruct | `EXP-FP8-UE5M3-G32` | 82.26 | 71.32 | 80.17 | 80.36 |
| Qwen2.5-7B-Instruct | `EXP-INT8-E4M3-G32` | 79.68 | 71.59 | 80.18 | 79.49 |
| Qwen2.5-7B-Instruct | `EXP-UINT8-ZP-UE5M3-G32` | 77.26 | 71.39 | 80.18 | 80.52 |
| Qwen2.5-7B-Instruct | `EXP-FP4-E4M3-GS` | 80.29 | 70.13 | 78.81 | 78.07 |
| Qwen2.5-7B-Instruct | `EXP-UINT4-ZP-UE5M3-G32` | 78.39 | 70.25 | 79.21 | 77.80 |
| Qwen2.5-7B-Instruct | `EXP-FP4-UE5M3-G32` | 79.00 | 69.21 | 78.89 | 77.09 |
| Qwen2.5-7B-Instruct | `EXP-INT4-E4M3-G32` | 79.76 | 69.33 | 77.54 | 77.15 |
| Qwen3-32B | `EXP-FP8-UE5M3-G32` | 93.10 | 80.76 | 82.36 | 81.94 |
| Qwen3-32B | `EXP-UINT8-ZP-UE5M3-G32` | 93.18 | 80.34 | 82.37 | 81.23 |
| Qwen3-32B | `EXP-INT8-E4M3-G32` | 91.58 | 80.59 | 82.69 | 82.05 |
| Qwen3-32B | `EXP-FP4-E4M3-GS` | 92.27 | 79.55 | 81.59 | 80.52 |
| Qwen3-32B | `EXP-FP4-UE5M3-G32` | 91.21 | 79.01 | 81.62 | 80.85 |
| Qwen3-32B | `EXP-UINT4-ZP-UE5M3-G32` | 89.84 | 79.11 | 80.87 | 80.52 |
| Qwen3-32B | `EXP-INT4-E4M3-G32` | 84.84 | 78.94 | 80.67 | 80.03 |

### Llama-3.1-8B-Instruct Extended Metrics

GSM8K flexible-extract and HellaSwag/PIQA unnormalized accuracy are additionally reported for Llama-3.1-8B-Instruct, covering the original 12 group-size-16 W4A4 schemes. Bold marks the best of these schemes for each metric.

| Scheme | GSM8K flexible / strict | MMLU acc | HellaSwag acc / acc_norm | PIQA acc / acc_norm | Four-metric mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| `EXP-FP4-UE5M3` | 70.36 / 63.84 | 63.67 | 58.43 / 77.49 | 77.86 / 79.00 | 71.00 |
| `EXP-INT4-E4M3` | 65.20 / 65.13 | 62.04 | 57.66 / 76.71 | 77.75 / 78.56 | 70.61 |
| `EXP-INT4-UE5M3` | 67.40 / 64.97 | 64.39 | 58.56 / 78.32 | 78.45 / 79.27 | 71.74 |
| `EXP-UINT4-ZP-UE5M3` | 73.31 / 71.57 | 65.48 | 58.80 / **78.72** | 79.22 / 80.20 | 73.99 |
| `EXP-FP4-BF16` | 69.37 / 63.46 | 64.00 | 58.50 / 78.22 | 78.29 / 78.89 | 71.14 |
| `EXP-FP4-FP16` | 69.67 / 62.32 | 63.78 | 58.46 / 78.05 | 78.35 / 79.76 | 70.98 |
| `EXP-INT4-UBF16` | 68.99 / 67.10 | 64.76 | 58.54 / 78.34 | 78.62 / 79.38 | 72.40 |
| `EXP-INT4-UFP16` | 70.28 / 68.16 | 64.29 | 58.49 / 78.47 | 78.56 / 79.54 | 72.62 |
| `EXP-UINT4-ZP-BF16` | **75.97** / **75.44** | **66.00** | 58.82 / 78.52 | **79.60** / **80.58** | **75.14** |
| `EXP-UINT4-ZP-FP16` | 74.75 / 73.54 | 65.95 | **59.16** / 78.54 | 78.89 / 79.92 | 74.49 |
| `EXP-INT4-BF16` | 72.25 / 70.05 | 65.04 | 58.78 / 78.52 | 78.78 / 79.38 | 73.25 |
| `EXP-INT4-FP16` | 70.96 / 68.08 | 65.38 | 58.74 / 78.54 | 78.73 / 79.65 | 72.91 |

## Historical WOQ vs W4A4

An earlier experiment accidentally evaluated the INT4 schemes as weight-only quantization (WOQ, W4A16). To estimate the effect associated with enabling 4-bit activation quantization, we pair those archived results with the current W4A4 results for the same model and scheme. The table reports the equal-weight mean of GSM8K strict-match, MMLU accuracy, HellaSwag normalized accuracy, and PIQA normalized accuracy. Positive `WOQ − W4A4` means the W4A4 score is lower.

| Scheme | Historical WOQ mean | Current W4A4 mean | WOQ − W4A4 |
| --- | ---: | ---: | ---: |
| `EXP-UINT4-ZP-BF16` | 79.92 | 79.72 | 0.19 |
| `EXP-UINT4-ZP-FP16` | 79.75 | 79.27 | 0.48 |
| `EXP-UINT4-ZP-UE5M3` | 80.09 | 79.23 | 0.87 |
| `EXP-INT4-BF16` | 79.80 | 78.89 | 0.90 |
| `EXP-INT4-FP16` | 79.72 | 78.81 | 0.91 |
| `EXP-INT4-E4M3` | 79.13 | 78.01 | 1.13 |
| `EXP-INT4-UFP16` | 79.25 | 78.07 | 1.18 |
| `EXP-INT4-UBF16` | 79.33 | 77.82 | 1.51 |

Across these eight comparable schemes, the mean paired difference is **0.90 points** (median 0.91; range 0.19–1.51). `EXP-UINT4-ZP-BF16` retains accuracy best: its four-model mean changes by only 0.19 points, with per-model differences of 0.30 (Llama-3.1-8B-Instruct), 0.08 (Phi-4), 0.37 (Qwen2.5-7B-Instruct), and 0.04 (Qwen3-32B). Its task-level `WOQ − W4A4` differences are -0.53 GSM8K, +0.61 MMLU, +0.44 HellaSwag, and +0.26 PIQA points; W4A4 is slightly higher on GSM8K in this single run.

This is an observed paired comparison, not a fully isolated causal measurement: the historical WOQ and current W4A4 runs were performed at different times. `EXP-INT4-UE5M3` is excluded because its historical run used `[-8, 7]` with positive-side clipping, while the current scheme uses symmetric `[-7, 7]`; that score difference also includes a weight-quantization change. The historical FP4 BF16/FP16 runs are also excluded because their activations used a different format, and they were not WOQ. All values are single-run point estimates.
