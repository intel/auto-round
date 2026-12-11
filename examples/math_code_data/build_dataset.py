# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Rebuild and export the math and code calibration dataset."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from .export_calibration_text import export_calibration_text

RECIPE = Path(__file__).with_name("sampling_recipe.json")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def configure_recipe(recipe, nsamples, seqlen):
    """Apply build overrides while keeping the original source proportions."""
    config = recipe["blockap"]
    sources = config["sources"]
    default_count = sum(source["windows"] for source in sources)
    count = default_count if nsamples is None else nsamples
    if count != default_count:
        quotas, remainders = zip(*(divmod(source["windows"] * count, default_count) for source in sources))
        order = sorted(range(len(sources)), key=remainders.__getitem__, reverse=True)
        extras = set(order[: count - sum(quotas)])
        for i, source in enumerate(sources):
            source["windows"] = quotas[i] + (i in extras)
        config["sources"] = [source for source in sources if source["windows"]]
    if seqlen is not None:
        config["window_length"] = seqlen
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--aime90", type=Path, help="Optional AIME overlap-check input from prepare_aime90")
    source.add_argument("--blockap", type=Path, help="Existing Block-AP archive; skip dataset construction")
    parser.add_argument("--output", required=True, type=Path, help="New UTF-8 JSONL file")
    parser.add_argument("--work-dir", type=Path, help="Keep intermediate files in this new directory")
    parser.add_argument("--cache", type=Path, help="Dataset download cache")
    parser.add_argument("--nsamples", type=positive_int, help="Number of dialogues to select (default: 4096)")
    parser.add_argument(
        "--seqlen", type=positive_int, help="Minimum rendered dialogue length in tokens (default: 2048)"
    )
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer compatible with the Qwen3 chat template")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} already exists")

    if args.blockap is not None:
        if any(value is not None for value in (args.work_dir, args.cache, args.seqlen, args.tokenizer)):
            parser.error("--work-dir, --cache, --seqlen and --tokenizer require building from upstream sources")
    if args.tokenizer is not None and not args.tokenizer.is_dir():
        parser.error("--tokenizer must point to a local tokenizer directory")

    if args.blockap is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        count = export_calibration_text(args.blockap, args.output, expected_count=args.nsamples or 4096)
    else:
        from . import prepare_benchmark_texts, prepare_training_data

        if args.work_dir is not None:
            args.work_dir.mkdir(parents=True, exist_ok=False)
        workspace = nullcontext(args.work_dir) if args.work_dir is not None else TemporaryDirectory()
        with workspace as path:
            benchmarks = Path(path) / "benchmarks.jsonl"
            archive = Path(path) / "archive"
            benchmark_options = ["--out", str(benchmarks)]
            options = ["--stage", "blockap", "--seed", "42", "--benchmarks", str(benchmarks), "--out", str(archive)]
            recipe = json.loads(RECIPE.read_text(encoding="utf-8"))
            expected_count = configure_recipe(recipe, args.nsamples, args.seqlen)
            if args.nsamples is not None or args.seqlen is not None:
                recipe_path = Path(path) / "sampling_recipe.json"
                recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
                options.extend(["--recipe", str(recipe_path)])
            if args.tokenizer is not None:
                options.extend(["--tokenizer", str(args.tokenizer)])
            if args.aime90 is not None:
                benchmark_options.extend(["--aime90", str(args.aime90)])
            if args.cache is not None:
                benchmark_options.extend(["--cache", str(args.cache)])
                options.extend(["--cache", str(args.cache)])
            prepare_benchmark_texts.main(benchmark_options)
            if prepare_training_data.main(options) != 0:
                detail = (
                    f"see {archive / 'GATES.json'}" if args.work_dir else "use --work-dir to retain the gate report"
                )
                parser.exit(1, f"Dataset checks failed; {detail}.\n")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            count = export_calibration_text(archive / "blockap", args.output, expected_count=expected_count)
    print(f"Exported {count} complete dialogues to {args.output}")


if __name__ == "__main__":
    main()
