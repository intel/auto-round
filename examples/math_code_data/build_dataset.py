# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Rebuild and export the math and code calibration dataset."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from .export_calibration_text import export_calibration_text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--aime90", type=Path, help="Optional AIME overlap-check input from prepare_aime90")
    source.add_argument("--blockap", type=Path, help="Existing Block-AP archive; skip dataset construction")
    parser.add_argument("--output", required=True, type=Path, help="New UTF-8 JSONL file")
    parser.add_argument("--work-dir", type=Path, help="Keep intermediate files in this new directory")
    parser.add_argument("--cache", type=Path, help="Dataset download cache")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} already exists")

    if args.blockap is not None and (args.work_dir is not None or args.cache is not None):
        parser.error("--work-dir and --cache apply only when building from upstream sources")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.blockap is not None:
        count = export_calibration_text(args.blockap, args.output)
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
            count = export_calibration_text(archive / "blockap", args.output)
    print(f"Exported {count} complete dialogues to {args.output}")


if __name__ == "__main__":
    main()
