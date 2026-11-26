# 实验性 FP4/INT4 BKM

本文记录 group size 为 16 的实验结果，以及可用于 fake 格式实验的 group size 32 变体和标准 NVFP4 scheme。

## Scheme

| CLI scheme | 格式 | 说明 |
| --- | --- | --- |
| `EXP-FP4-UE5M3` | FP4 | `NVFP4_E5M3` preset：E2M1、UE5M3 scale、无 global scale |
| `EXP-INT4-E4M3` | INT4 | 码值 `[-8, 7]`，signed E4M3 scale；绝对值较大的一侧映射到 -8 |
| `EXP-INT4-UE5M3` | INT4 | 码值 `[-7, 7]`，非负 UE5M3 scale |
| `EXP-UINT4-ZP-UE5M3` | UINT4-ZP | 无符号码 `[0, 15]`，使用逐组 zero-point 和 UE5M3 scale；反量化权重仍可为负 |
| `EXP-FP4-UE5M3-G32` | FP4 | 与 `EXP-FP4-UE5M3` 相同，weight/activation group size 为 32 |
| `EXP-INT4-E4M3-G32` | INT4 | 与 `EXP-INT4-E4M3` 相同，weight/activation group size 为 32 |
| `EXP-UINT4-ZP-UE5M3-G32` | UINT4-ZP | 与 `EXP-UINT4-ZP-UE5M3` 相同，weight/activation group size 为 32 |
| `EXP-INT8-E4M3-G32` | INT8 | 码值 `[-128, 127]`，signed E4M3 scale，weight/activation group size 为 32 |
| `EXP-UINT8-ZP-UE5M3-G32` | UINT8-ZP | 无符号码 `[0, 255]`，逐组 zero-point 和 UE5M3 scale，group size 为 32 |
| `EXP-FP8-UE5M3-G32` | FP8 | E4M3FN 值格式、UE5M3 per-group scale，weight/activation group size 为 32 |
| `EXP-FP4-E4M3-GS` | FP4 | 标准 `NVFP4` preset：E2M1、E4M3 scale 和 global scale |
| `EXP-FP4-BF16` / `EXP-FP4-FP16` | FP4 | FP4，scale 使用 BF16 / FP16 |
| `EXP-INT4-UBF16` / `EXP-INT4-UFP16` | INT4 | 码值 `[-7, 7]`，非负 BF16 / FP16 scale |
| `EXP-UINT4-ZP-BF16` / `EXP-UINT4-ZP-FP16` | UINT4-ZP | 无符号码 `[0, 15]`，带 zero-point，scale 使用 BF16 / FP16 |
| `EXP-INT4-BF16` / `EXP-INT4-FP16` | INT4 | 码值 `[-8, 7]`，带符号 BF16 / FP16 scale；绝对值较大的一侧映射到 -8 |

所有 EXP 方案的激活都用与权重相同的格式量化；INT4/FP4 为 W4A4，新增的 INT8/FP8 方案为 W8A8。带 `G32` 的方案使用 group size 32，其余 EXP 方案使用 group size 16。BF16/FP16 scale 变体使用独立量化器，供 fake 格式实验和模型精度对比使用。`UBF16` / `UFP16` 表示对称 INT4 方案的 scale 为非负值；BF16 和 FP16 仍是浮点 dtype。
旧 CLI 名称仍可使用：`EXP-FP4` 映射到 `EXP-FP4-UE5M3`，`EXP-NVSINT4` 映射到 `EXP-INT4-E4M3`，`EXP-NVINT4` 映射到 `EXP-INT4-UE5M3`，`EXP-NVINT4-ZP` 映射到 `EXP-UINT4-ZP-UE5M3`。末尾带 `S` 的 scale 方案名也仍作为对应新名称的别名。已有日志和输出目录保留原名，查看时按此映射理解。

实验脚本会在新日志开头记录 `canonical_scheme`、`cli_scheme`、旧名映射、运行阶段和模型信息；成功完成标记中记录 canonical scheme 和对应日志路径。已有日志及结果目录不会重写或移动。

## 运行

将 `SCHEME` 设为上表中的一个 scheme，将 `MODE` 设为 `rtn`、`opt-rtn` 或 `tuned`。选择 0-6 中一张空闲 GPU；GPU 7 保留禁用。设置 `CUDA_VISIBLE_DEVICES` 后，`--device_map 0` 表示所选的可见 GPU。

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

三种模式的区别：

| 模式 | 参数 | 行为 |
| --- | --- | --- |
| RTN | `--iters 0 --disable_opt_rtn` | Round-to-nearest 基线，并禁用优化 RTN pass |
| opt-RTN | `--iters 0` | 使用优化 RTN pass，不进行迭代调优 |
| tuned | `--iters 200 --enable_minmax_tuning` | 运行 200 次调优迭代，并启用 min/max tuning |

记录的实验使用 `NeelNanda/pile-10k` 作为校准数据（128 个样本，序列长度 2048），HellaSwag 评测 batch size 为 32，随机种子为 42。下表每项依次为 `acc` 和 `acc_norm`；评测日志中对应的近似 95% 置信区间分别为 ±0.49 和 ±0.41 个百分点。

## 结果

模型：Llama-3.1-8B-Instruct；评测集：HellaSwag。

| Scheme | RTN acc / acc_norm | opt-RTN acc / acc_norm | tuned acc / acc_norm |
| --- | ---: | ---: | ---: |
| `EXP-FP4-UE5M3` | 58.48% / 77.67% | 58.70% / 78.13% | 58.11% / 77.33% |
| `EXP-INT4-E4M3`† | 58.40% / 77.79% | 58.44% / 77.56% | 58.33% / 77.81% |
| `EXP-UINT4-ZP-UE5M3`† | 59.34% / 78.99% | 59.31% / 78.90% | 59.23% / 78.92% |

在这次实验中，tuned 没有稳定优于 RTN 或 opt-RTN。考虑到评测误差，这些小幅差异不应过度解读；仅凭单次实验不足以确定可靠的排序。

`†` 这些历史结果是在激活按权重格式量化之前测得的只量化权重结果（W4A16），不代表当前 W4A4 preset。详见 `exp.md` 及其 W4A4 复测。

## 建议验证矩阵

建议用以下模型和数据集扩大验证范围。Llama-3.1-8B-Instruct/HellaSwag 已由上方结果覆盖；其余组合是后续测试建议，不代表已有实测结果。

| 模型 | GSM8K | MMLU | HellaSwag | PIQA |
| --- | --- | --- | --- | --- |
| Phi-4 | 建议测试 | 建议测试 | 建议测试 | 建议测试 |
| Llama-3.1-8B-Instruct | 建议测试 | 建议测试 | 已完成，见上表 | 建议测试 |
| Qwen2.5-7B-Instruct | 建议测试 | 建议测试 | 建议测试 | 建议测试 |
| Qwen3-32B | 建议测试 | 建议测试 | 建议测试 | 建议测试 |

`--tasks` 使用对应 lm-eval task 名称（`gsm8k`、`mmlu`、`hellaswag`、`piqa`）；具体任务名应以当前安装的 lm-eval 版本支持情况为准。运行完整矩阵前，先确认任务可用，并根据所选 GPU 调整评测 batch size。比较不同 scheme 时，应固定模型 revision、任务配置、量化模式、校准数据和随机种子。

## 参考

BKM 代码：[intel/auto-round 的 exp-int4 分支](https://github.com/intel/auto-round/tree/exp-int4)