# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Verify and time the ARK M=1 GEMV paths for intel/auto-round#2672."""

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import torch

GROUP = 128
DEVICE = "xpu:0"
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def make_weight(ark, bits, shape, seed, scale_factor=1.0):
    width, columns = shape
    generator = torch.Generator().manual_seed(seed)
    limit = 1 << (bits - 1)
    codes = torch.randint(-limit, limit, shape, generator=generator, dtype=torch.int8)
    scales = (torch.rand(width // GROUP, columns, generator=generator) * 0.015 + 0.005).mul(scale_factor)
    scales = scales.to(torch.float16)
    packed = ark.repack_quantized_weight(
        codes.to(DEVICE),
        scales.to(DEVICE),
        torch.empty(0, dtype=torch.int8, device=DEVICE),
        GROUP,
        "int8",
        f"int{bits}",
        "fp16",
        False,
    )
    return codes, scales, packed


def linear(ark, activation, packed, bias, bits, shape):
    width, columns = shape
    return ark.woqgemm_linear(activation, packed, bias, columns, width, GROUP, "int8", f"int{bits}", "fp16", False)


def check(ark, args, bits, shape):
    width, columns = shape
    generator = torch.Generator().manual_seed(1)
    base = torch.randn(1, width, generator=generator)
    bias = torch.randn(columns, generator=generator).to(torch.float16)
    bias_xpu = bias.to(DEVICE)
    limit = 1 << (bits - 1)
    onset = 65504 / limit
    observed = 0
    for scale_factor in (1.0, 0.1):
        codes, scales, packed = make_weight(ark, bits, shape, 7, scale_factor)
        weights = codes.float() * scales.float().repeat_interleave(GROUP, dim=0)
        rows = [("normal", 1, base), ("uniform", 1000, base * 1000), ("uniform", 2000, base * 2000)]
        for position in (0, width - 1):
            for value in (0.97 * onset, 1.05 * onset, min(3 * onset, 60000)):
                row = base.clone()
                row[0, position] = value
                rows.append((f"outlier@{position}", value, row))
        if scale_factor == 1:
            row = torch.full_like(base, 60000)
            rows.append(("output-range", 60000, row))
        for dtype_name in args.dtypes:
            dtype = DTYPES[dtype_name]
            for case, value, row in rows:
                activation = row.to(dtype)
                ref = activation.half().float() @ weights + bias.float()
                expected = ref.to(torch.float16).to(dtype).float()
                actual = linear(ark, activation.to(DEVICE), packed, bias_xpu, bits, shape).cpu().float()
                finite = torch.isfinite(expected)
                actual_finite = torch.isfinite(actual)
                unexpected = int((finite & ~actual_finite).sum())
                range_mismatches = int((~finite & (actual != expected)).sum())
                common = finite & actual_finite
                error = torch.linalg.vector_norm(actual[common] - ref[common])
                denominator = torch.linalg.vector_norm(ref[common]).clamp_min(1e-12)
                rel_l2 = float(error / denominator)
                observed += unexpected
                emit(
                    kind="accuracy",
                    bits=bits,
                    shape=shape,
                    dtype=dtype_name,
                    case=case,
                    value=value,
                    scale_factor=scale_factor,
                    unexpected_nonfinite=unexpected,
                    expected_nonfinite=int((~finite).sum()),
                    range_mismatches=range_mismatches,
                    max_abs_reference=float(ref.abs().max()),
                    rel_l2=rel_l2,
                )
                if args.expect == "fixed" and (unexpected or range_mismatches or rel_l2 > 0.004):
                    raise SystemExit("Patched output failed the FP32 reference check")
    if args.expect == "overflow" and observed == 0:
        raise SystemExit(f"Baseline did not reproduce intermediate overflow for int{bits}, {shape}")


def measure(ark, args, bits, shape):
    width, _ = shape
    packed = [make_weight(ark, bits, shape, 100 + index)[2] for index in range(8)]
    generator = torch.Generator().manual_seed(2)
    row = torch.randn(1, width, generator=generator)
    for dtype_name in args.dtypes:
        activation = row.to(DEVICE, dtype=DTYPES[dtype_name])
        for _ in range(3):
            for weight in packed:
                linear(ark, activation, weight, None, bits, shape)
        torch.xpu.synchronize()
        samples = []
        for _ in range(args.reps):
            start = time.perf_counter()
            for _ in range(args.passes):
                for weight in packed:
                    linear(ark, activation, weight, None, bits, shape)
            torch.xpu.synchronize()
            samples.append((time.perf_counter() - start) * 1e6 / (args.passes * len(packed)))
        emit(kind="timing", bits=bits, shape=shape, dtype=dtype_name, us=statistics.median(samples), samples_us=samples)


def parse_shape(value):
    try:
        width, columns = map(int, value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use KxN, for example 4096x4096") from error
    if width <= 0 or width % GROUP or columns <= 0 or columns % 16:
        raise argparse.ArgumentTypeError("K must be a positive multiple of 128 and N of 16")
    return width, columns


def compare(results, max_drift):
    runs = {}
    for label in ("A1", "B1", "B2", "A2"):
        rows = [
            json.loads(line) for line in (results / f"{label}.jsonl").read_text().splitlines() if line.startswith("{")
        ]
        runs[label] = {
            (row["bits"], tuple(row["shape"]), row["dtype"]): row["us"] for row in rows if row["kind"] == "timing"
        }
    cases = runs["A1"].keys()
    if not cases or any(run.keys() != cases for run in runs.values()):
        raise SystemExit("Missing or mismatched timing cases")
    comparisons = []
    for case in cases:
        baseline = [runs[label][case] for label in ("A1", "A2")]
        patched = [runs[label][case] for label in ("B1", "B2")]
        baseline_drift = (max(baseline) - min(baseline)) / statistics.mean(baseline)
        if baseline_drift > max_drift:
            raise SystemExit(f"Rejecting run: baseline drift for {case} was {baseline_drift:.2%}")
        comparisons.append(
            dict(
                kind="comparison",
                bits=case[0],
                shape=case[1],
                dtype=case[2],
                baseline_us=baseline,
                patched_us=patched,
                baseline_drift=baseline_drift,
                patched_over_baseline=statistics.mean(patched) / statistics.mean(baseline),
            )
        )
    for comparison in comparisons:
        emit(**comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "perf", "compare"))
    parser.add_argument("--expect", choices=("overflow", "fixed"), default="fixed")
    parser.add_argument("--shape", type=parse_shape, action="append")
    parser.add_argument("--bits", nargs="+", type=int, choices=(2, 4, 8), default=(2, 4, 8))
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=tuple(DTYPES))
    parser.add_argument("--passes", type=int, default=50)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--uuid", help="Expected torch XPU UUID, not the xpu-smi SOC UUID")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--max-baseline-drift", type=float, default=0.02)
    args = parser.parse_args()
    if args.mode == "compare":
        if args.results is None or not 0 <= args.max_baseline_drift < 1:
            parser.error("compare requires --results and a drift limit in [0, 1)")
        compare(args.results, args.max_baseline_drift)
        return
    if args.uuid is None or args.library is None:
        parser.error("check and perf require --uuid and --library")
    if args.passes < 1 or args.reps < 1:
        parser.error("--passes and --reps must be positive")
    if os.environ.get("ARK_WOQ_S4_DPAS_SPLIT_K4_M1") != "0":
        parser.error("set ARK_WOQ_S4_DPAS_SPLIT_K4_M1=0 to force the S4 GEMV")
    if torch.xpu.device_count() != 1:
        parser.error("mask the runtime to exactly one XPU")
    props = torch.xpu.get_device_properties(0)
    if str(props.uuid).lower() != args.uuid.lower():
        parser.error(f"wrong XPU: expected {args.uuid}, got {props.uuid}")

    import auto_round_kernel as ark

    library = args.library.resolve(strict=True)
    ark.get_lib(torch.empty(1, device=DEVICE))
    mapped = {line.split(maxsplit=5)[-1] for line in Path("/proc/self/maps").read_text().splitlines()}
    if str(library) not in mapped:
        parser.error(f"the requested ARK library was not loaded: {library}")
    with library.open("rb") as handle:
        sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    emit(
        kind="environment",
        library=str(library),
        sha256=sha256,
        torch_version=torch.__version__,
        uuid=str(props.uuid),
        name=props.name,
        device_id=hex(props.device_id),
        driver=props.driver_version,
    )
    torch.set_num_threads(1)
    default_shapes = [(4096, 4096), (4352, 4096)] if args.mode == "check" else [(4096, 4096)]
    with torch.inference_mode():
        for shape in args.shape or default_shapes:
            for bits in args.bits:
                (check if args.mode == "check" else measure)(ark, args, bits, shape)


if __name__ == "__main__":
    main()
