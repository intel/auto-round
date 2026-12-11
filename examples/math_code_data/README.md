# Math and code calibration dataset

This example builds a calibration dataset using seed 42. The default mix
contains 4,096 records; `--nsamples` rescales the source quotas proportionally.

## Calibration sources

| Domain | Records | Upstream dataset and subset |
|---|---:|---|
| Math | 1,229 | [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning), `data/cot-*` |
| Code | 1,229 | [OpenCodeReasoning-2](https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2), Python training rows |
| Science | 614 | [OpenScienceReasoning-2](https://huggingface.co/datasets/nvidia/OpenScienceReasoning-2), train |
| General chat | 819 | [Dolci-Think-SFT-7B](https://huggingface.co/datasets/allenai/Dolci-Think-SFT-7B), WildChat cohorts |
| Instruction following | 205 | [Dolci-Think-SFT-7B](https://huggingface.co/datasets/allenai/Dolci-Think-SFT-7B), `if_qwq_reasoning_verified_filtered_decontam_v2` cohort |

Original code statements are resolved from [TACO](https://huggingface.co/datasets/BAAI/TACO), [APPS](https://huggingface.co/datasets/codeparrot/apps), [Code Contests](https://huggingface.co/datasets/deepmind/code_contests), and [Codeforces](https://huggingface.co/datasets/open-r1/codeforces). Source revisions and cohort selectors are pinned in [sampling_recipe.json](sampling_recipe.json) and [dataset_sources.py](dataset_sources.py).

## Deduplication and evaluation overlap

The builder rejects exact and near-duplicate prompts within the calibration
pool. It separately screens candidates against the same pinned public
evaluation sources used in the original build, using normalized exact,
containment, and near-match checks. Evaluation rows are not sampled into
the calibration dataset.

| Domain | Evaluation sources checked by default |
|---|---|
| Math | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [MATH test](https://huggingface.co/datasets/EleutherAI/hendrycks_math), [GSM8K test](https://huggingface.co/datasets/openai/gsm8k), [AMC 2023](https://huggingface.co/datasets/math-ai/amc23), public [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) and [AIME 2025](https://huggingface.co/datasets/opencompass/AIME2025) |
| Science and knowledge | [GPQA Diamond](https://github.com/idavidrein/gpqa), [MMLU](https://huggingface.co/datasets/cais/mmlu), [MMLU-Redux 2.0](https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0), [ARC Easy/Challenge](https://huggingface.co/datasets/allenai/ai2_arc), [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) |
| Code | [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval), [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp), [LiveCodeBench v6](https://huggingface.co/datasets/livecodebench/code_generation_lite) |
| Instruction following | [IFEval](https://huggingface.co/datasets/google/IFEval), [IFBench](https://huggingface.co/datasets/allenai/IFBench_test) |
| Other | [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag), [PIQA](https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip), [Social IQa](https://storage.googleapis.com/ai2-mosaic/public/socialiqa/socialiqa-train-dev.zip), [TruthfulQA](https://huggingface.co/datasets/truthfulqa/truthful_qa), [WinoGrande](https://huggingface.co/datasets/allenai/winogrande) |

See [prepare_benchmark_texts.py](prepare_benchmark_texts.py) for exact revisions,
splits, and fields. The [IFEvalG registry](https://github.com/allenai/open-instruct/tree/99b1ee970490a2d0d5664663eb0b1acc410b944c/open_instruct/IFEvalG)
is used separately to filter conflicting instruction constraints.

## Rebuild or export

Run from the repository root in a separate Python 3.12 environment. The
builder downloads the pinned upstream sources and runs the public benchmark
overlap checks. It does not need a prebuilt Block-AP archive or a separate
Block-AP package. Intermediate files are temporary unless you pass `--work-dir`.

```shell
python -m pip install -r examples/math_code_data/requirements.txt
python -m examples.math_code_data.build_dataset --nsamples 1024 --seqlen 2048 --output calibration.jsonl
```

`--seqlen` sets the minimum rendered dialogue length in tokens (default:
2,048). The builder uses the Qwen3 tokenizer and chat template pinned in
the recipe for this check; it does not load model weights. Use
`--tokenizer` to supply a local tokenizer with a compatible Qwen3 chat template.

To reproduce the original build's additional overlap check against its local
AIME 2024–2026 evaluation set, obtain those questions under their source terms
as JSONL with `id`, `year`, `problem`, and `answer` fields. Omitting this input
does not disable the public AIME 2024/2025 checks, but the selected calibration
records may differ from the original build.

```shell
python -m examples.math_code_data.prepare_aime90 --input aime2024.jsonl aime2025.jsonl aime2026.jsonl --output aime90
python -m examples.math_code_data.build_dataset --aime90 aime90 --work-dir math_code_build --output calibration.jsonl
```

If you already have the original Block-AP archive, export it without
downloading or resampling the upstream data:

```shell
python -m examples.math_code_data.build_dataset --blockap math_code_build/archive/blockap --output calibration.jsonl
```

Pass `--dataset calibration.jsonl` to AutoRound. The export validates record
IDs and dialogue hashes, preserves the archive's window order, and writes
complete dialogues as `text` and `messages`, along with provenance. The
The JSONL does not truncate dialogues. AutoRound tokenizes the exported
text again, so the number of usable records depends on its tokenizer,
formatting, and sequence length.

See [NOTICE](NOTICE) for attribution. No dataset rows are redistributed.
