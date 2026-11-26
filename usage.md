# Experimental FP4/INT4 BKM

This note records group-size-16 experiment results, plus group-size-32 variants and the standard NVFP4 scheme for fake-format experiments.

## Schemes

| CLI scheme | Format | Description |
| --- | --- | --- |
| `EXP-FP4-UE5M3` | FP4 | `NVFP4_E5M3` preset: E2M1 with UE5M3 scale, no global scale |
| `EXP-INT4-E4M3` | INT4 | Codes `[-8, 7]`, signed E4M3 scale; the larger-magnitude side maps to -8 |
| `EXP-INT4-UE5M3` | INT4 | Codes `[-7, 7]`, nonnegative UE5M3 scale |
| `EXP-UINT4-ZP-UE5M3` | UINT4-ZP | Unsigned codes `[0, 15]` with per-group zero-points and UE5M3 scale; dequantized weights may be negative |
| `EXP-FP4-UE5M3-G32` | FP4 | Same as `EXP-FP4-UE5M3`, with weight/activation group size 32 |
| `EXP-INT4-E4M3-G32` | INT4 | Same as `EXP-INT4-E4M3`, with weight/activation group size 32 |
| `EXP-UINT4-ZP-UE5M3-G32` | UINT4-ZP | Same as `EXP-UINT4-ZP-UE5M3`, with weight/activation group size 32 |
| `EXP-INT8-E4M3-G32` | INT8 | Codes `[-128, 127]` with signed E4M3 scales, weight/activation group size 32 |
| `EXP-UINT8-ZP-UE5M3-G32` | UINT8-ZP | Unsigned codes `[0, 255]` with per-group zero-points and UE5M3 scales, group size 32 |
| `EXP-FP8-UE5M3-G32` | FP8 | E4M3FN values with UE5M3 per-group scales, weight/activation group size 32 |
| `EXP-FP4-E4M3-GS` | FP4 | Standard `NVFP4` preset: E2M1 with E4M3 scale and global scale |
| `EXP-FP4-BF16` / `EXP-FP4-FP16` | FP4 | FP4 with BF16 / FP16 scales |
| `EXP-INT4-UBF16` / `EXP-INT4-UFP16` | INT4 | Codes `[-7, 7]` with nonnegative BF16 / FP16 scales |
| `EXP-UINT4-ZP-BF16` / `EXP-UINT4-ZP-FP16` | UINT4-ZP | Unsigned codes `[0, 15]` with zero-point and BF16 / FP16 scales |
| `EXP-INT4-BF16` / `EXP-INT4-FP16` | INT4 | Codes `[-8, 7]` with signed BF16 / FP16 scales; the larger-magnitude side maps to -8 |

All EXP schemes quantize activations with the same format as the weights: INT4/FP4 schemes use W4A4, and the new INT8/FP8 schemes use W8A8. `G32` schemes use group size 32; the other EXP schemes use group size 16. The BF16/FP16 scale variants use independent quantizers and are intended for fake-format experiments and model accuracy comparisons. `UBF16` / `UFP16` marks the symmetric INT4 variant's nonnegative scales; BF16 and FP16 remain floating-point dtypes.
Legacy CLI names remain accepted: `EXP-FP4` maps to `EXP-FP4-UE5M3`, `EXP-NVSINT4` to `EXP-INT4-E4M3`, `EXP-NVINT4` to `EXP-INT4-UE5M3`, and `EXP-NVINT4-ZP` to `EXP-UINT4-ZP-UE5M3`. Scale variants ending in `S` are aliases for the corresponding names above. Existing logs and output folders keep their historical names; use this mapping when interpreting them.

The experiment scripts write `canonical_scheme`, `cli_scheme`, the legacy-name mapping, run stage, and model metadata at the start of each new log. Successful completion markers record the canonical scheme and corresponding log path. Existing logs and result directories are not rewritten or moved.

## Run

Set `SCHEME` to one of the schemes above and `MODE` to `rtn`, `opt-rtn`, or `tuned`. Select an idle GPU from 0-6; GPU 7 is reserved. With `CUDA_VISIBLE_DEVICES` set, `--device_map 0` refers to the selected visible GPU.

```bash
MODEL_PATH=/models/Llama-3.1-8B-Instruct
GPU_ID=0
SCHEME=EXP-INT4-UE5M3
MODE=tuned
RUN_ID="$(date +%Y%m%d-%H%M%S)"
OUTPUT_ROOT="/data0/xinhe/autoround-exp-hellaswag/runs/${RUN_ID}"

case "${MODE}" in
  rtn)
    MODE_ARGS=(--iters 0 --disable_opt_rtn)
    ;;
  opt-rtn)
    MODE_ARGS=(--iters 0)
    ;;
  tuned)
    MODE_ARGS=(--iters 200 --enable_minmax_tuning)
    ;;
  *)
    printf 'Unknown MODE: %s\n' "${MODE}" >&2
    exit 2
    ;;
esac

CUDA_VISIBLE_DEVICES="${GPU_ID}" python -m auto_round "${MODEL_PATH}" \
  --scheme "${SCHEME}" \
  --format fake \
  --tasks hellaswag \
  --eval_bs 32 \
  --nsamples 128 \
  --seqlen 2048 \
  --dataset NeelNanda/pile-10k \
  --seed 42 \
  --device_map 0 \
  --enable_deterministic_algorithms \
  --output_dir "${OUTPUT_ROOT}/${SCHEME}-${MODE}/model" \
  "${MODE_ARGS[@]}"
```

The modes differ as follows:

| Mode | Arguments | Behavior |
| --- | --- | --- |
| RTN | `--iters 0 --disable_opt_rtn` | Round-to-nearest baseline; disables the optimized RTN pass |
| opt-RTN | `--iters 0` | Uses the optimized RTN pass without iterative tuning |
| tuned | `--iters 200 --enable_minmax_tuning` | Runs 200 tuning iterations with min/max tuning enabled |

The recorded run used calibration data `NeelNanda/pile-10k` (128 samples, sequence length 2048), HellaSwag evaluation batch size 32, and seed 42. Each row below reports `acc` and `acc_norm`; the approximate 95% confidence intervals from the evaluation logs are ±0.49 and ±0.41 percentage points, respectively.

## Results

Llama-3.1-8B-Instruct, HellaSwag:

| Scheme | RTN acc / acc_norm | opt-RTN acc / acc_norm | tuned acc / acc_norm |
| --- | ---: | ---: | ---: |
| `EXP-FP4-UE5M3` | 58.48% / 77.67% | 58.70% / 78.13% | 58.11% / 77.33% |
| `EXP-INT4-E4M3`† | 58.40% / 77.79% | 58.44% / 77.56% | 58.33% / 77.81% |
| `EXP-UINT4-ZP-UE5M3`† | 59.34% / 78.99% | 59.31% / 78.90% | 59.23% / 78.92% |

In this run, tuned did not consistently outperform RTN or opt-RTN. The small differences should be interpreted in light of the evaluation uncertainty; this single run is not sufficient to establish a reliable ranking.

`†` These historical rows were measured with weight-only quantization (W4A16), before activations were quantized with the weight format; they do not represent the current W4A4 presets. See `exp.md` for details and the W4A4 re-test.

## Recommended Validation Matrix

The following models and tasks are recommended for broader validation. The Llama-3.1-8B-Instruct/HellaSwag cell is covered by the results above; the other cells are proposed follow-up runs, not completed measurements.

| Model | GSM8K | MMLU | HellaSwag | PIQA |
| --- | --- | --- | --- | --- |
| Phi-4 | Recommended | Recommended | Recommended | Recommended |
| Llama-3.1-8B-Instruct | Recommended | Recommended | Completed above | Recommended |
| Qwen2.5-7B-Instruct | Recommended | Recommended | Recommended | Recommended |
| Qwen3-32B | Recommended | Recommended | Recommended | Recommended |

For `--tasks`, use the corresponding lm-eval task names (`gsm8k`, `mmlu`, `hellaswag`, and `piqa`) supported by the installed lm-eval version. Before launching a full matrix, verify task availability with that version and choose an evaluation batch size that fits the selected GPU. Keep model revision, task configuration, quantization mode, calibration data, and seed fixed when comparing schemes.

## Reference

BKM code: [intel/auto-round, exp-int4 branch](https://github.com/intel/auto-round/tree/exp-int4)