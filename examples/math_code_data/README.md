# Math and code calibration dataset

This example reproduces the Block-AP sampling recipe used for the packed QAD
calibration pool. The 4,096-record mix contains 1,229 math, 1,229 code,
614 science, 819 general chat, and 205 instruction-following records. The
recipe pins the upstream revisions and tokenizer, uses seed 42, and checks
for overlap with held-out benchmarks before exporting.

## Rebuild or export

Run from the repository root in a separate Python 3.12 environment. The
builder downloads the pinned upstream sources and runs the public benchmark
overlap checks. It does not need a prebuilt Block-AP archive or a separate
Block-AP package. Intermediate files are temporary unless you pass `--work-dir`.

```shell
python -m pip install -r examples/math_code_data/requirements.txt
python -m examples.math_code_data.build_dataset --output calibration.jsonl
```

For AIME 2024–2026 overlap checks as well, obtain the questions under their
source terms as JSONL with `id`, `year`, `problem`, and `answer` fields. These
inputs are not calibration examples. Omitting them means the resulting
selection may differ from a build that checks AIME.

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
2,048-token windows are used for source selection; the JSONL does not
truncate dialogues. The number of usable records at a given `--seqlen`
depends on the target tokenizer and sequence length.

See [NOTICE](NOTICE) for attribution. No dataset rows are redistributed.
