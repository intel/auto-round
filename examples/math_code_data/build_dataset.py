# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Rebuild and export the math and code calibration dataset."""

import argparse
from pathlib import Path

from .export_calibration_text import export_calibration_text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--aime90", type=Path, help="Local output directory from prepare_aime90")
    source.add_argument("--blockap", type=Path, help="Existing Block-AP archive; skip dataset construction")
    parser.add_argument("--output", required=True, type=Path, help="New UTF-8 JSONL file")
    parser.add_argument("--work-dir", type=Path, help="New directory for intermediate files when rebuilding")
    parser.add_argument("--cache", type=Path, help="Dataset download cache")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} already exists")

    blockap = args.blockap
    if args.aime90 is not None:
        if args.work_dir is None:
            parser.error("--work-dir is required with --aime90")
        from . import prepare_benchmark_texts, prepare_training_data

        args.work_dir.mkdir(parents=True, exist_ok=False)
        benchmarks = args.work_dir / "benchmarks.jsonl"
        benchmark_options = ["--aime90", str(args.aime90), "--out", str(benchmarks)]
        archive = args.work_dir / "archive"
        options = ["--stage", "blockap", "--seed", "42", "--benchmarks", str(benchmarks), "--out", str(archive)]
        if args.cache is not None:
            benchmark_options.extend(["--cache", str(args.cache)])
            options.extend(["--cache", str(args.cache)])
        prepare_benchmark_texts.main(benchmark_options)
        if prepare_training_data.main(options) != 0:
            parser.exit(1, f"Dataset checks failed; see {archive / 'GATES.json'}.\n")
        blockap = archive / "blockap"
    elif args.work_dir is not None or args.cache is not None:
        parser.error("--work-dir and --cache apply only to --aime90")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = export_calibration_text(blockap, args.output)
    print(f"Exported {count} complete dialogues to {args.output}")


if __name__ == "__main__":
    main()
