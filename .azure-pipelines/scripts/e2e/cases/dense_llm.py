# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Dense LLM cases: smoke matrix over algorithms/schemes, BF16-relative accuracy, rotation coverage, QAD/QAT."""

from ..framework.cases import Case, OrderCheck

CPU, XPU, BOTH = ("cpu",), ("xpu",), ("cpu", "xpu")


def _smoke(m: str, devices: tuple[str, ...], iters: int) -> list[Case]:
    """Device paths of every algorithm/scheme; compile expectations follow MIN_ITERS_FOR_TORCH_COMPILE=10."""
    it = ("--iters", str(iters))

    def c(cid, compile_, *args, check="load", ppl=None):
        return Case(
            f"{m}-{cid}", "smoke_dense", m, args, devices=devices, compile=compile_, check=check, max_ppl_ratio=ppl
        )

    cases = [
        c("rtn", "off", "--iters", "0", "--disable_opt_rtn"),
        c("optrtn", "off", "--iters", "0"),
        c("ar-i1", "off", "--iters", "1"),
        c("ar-i10", "on", "--iters", "10"),
        c("ar", "on", *it),
        c("ar-nocompile", "off", *it, "--disable_torch_compile"),
        c("ar-lowmem", "on", *it, "--low_gpu_mem_usage"),
        c("arv2", "on", "--alg", "auto_round_v2", *it),
        c("asym", "on", *it, "--asym"),
        c("w2a16", "on", "--scheme", "W2A16", *it, ppl=20.0),
        c("w8a16-rtn", "off", "--scheme", "W8A16", "--iters", "0"),
        c("mxfp4", "on", "--scheme", "MXFP4", *it),
        c("nvfp4", "on", "--scheme", "NVFP4", *it),
        c("fp8static", "off", "--scheme", "FP8_STATIC", *it),
        # FP8_BLOCK cannot be exported in auto_round format (#2795); cover both supported formats.
        c("fp8block-fp8-rtn", "off", "--scheme", "FP8_BLOCK", "--iters", "0", "--format", "fp8"),
        c("fp8block-llmc-rtn", "off", "--scheme", "FP8_BLOCK", "--iters", "0", "--format", "llm_compressor"),
        c("kvfp8", "on", *it, "--static_kv_dtype", "fp8"),
        c("awq-ar", "on", "--alg", "awq,auto_round", *it),
        c("teq-ar", "on", "--alg", "teq,auto_round", *it),
        c("hadamard-ar", "on", "--alg", "hadamard,auto_round", *it),
        c("autoscheme", None, "--scheme", "W2A16,W4A16", "--bits", "3", *it, ppl=6.0),
    ]
    if m != "opt":  # The bundled llama.cpp converter has no OPT support; QuaRot fuses RMSNorm, OPT uses LayerNorm.
        cases.append(
            c("gguf-q4km", "off", "--scheme", "gguf:q4_k_m", "--iters", "0", "--format", "gguf:q4_k_m", check="none")
        )
        cases.append(c("quarot-ar", "on", "--alg", "quarot,auto_round", *it))
    return cases


SMOKE = [
    *_smoke("opt", XPU, 200),
    *_smoke("qwen2l", XPU, 200),
    # CPU keeps the same coverage with a shorter tuning budget (still >= 10 iters, so compile stays on).
    *_smoke("opt", CPU, 50),
    *_smoke("qwen2l", CPU, 50),
    # ``--num_hidden_layers`` debug truncation of a real checkpoint (qwen2l itself is a pre-built 2-layer copy).
    Case("qwen-numlayers", "smoke_dense", "qwen", ("--num_hidden_layers", "2", "--iters", "0"), check="none"),
]


def _acc(cid, ratio, *args, devices=BOTH, compile_=None, calib=False):
    return Case(
        cid,
        "acc_dense",
        "qwen",
        args,
        devices=devices,
        tier="accuracy",
        check="acc",
        min_ratio=ratio,
        compile=compile_,
        calib=calib,
    )


# min_ratio = quantized acc / BF16 acc on the same device. Calibrated from build 20261216.1 (Qwen3-0.6B, lambada,
# limit 1000): each floor sits ~0.05 below the measured ratio; rtn 0.61, optrtn 0.93, ar 0.90-0.95, arv2 0.91,
# awq-ar 0.91, kvfp8 0.89, mxfp4 0.69, nvfp4 0.78.
ACCURACY = [
    _acc("q-rtn", 0.55, "--iters", "0", "--disable_opt_rtn", compile_="off"),
    _acc("q-optrtn", 0.85, "--iters", "0", compile_="off"),
    _acc("q-ar", 0.85, "--iters", "200", compile_="on"),
    _acc("q-ar-ns512", 0.90, "--iters", "200", "--nsamples", "512", "--seqlen", "2048", devices=XPU, compile_="on"),
    _acc("q-arv2", 0.85, "--alg", "auto_round_v2", "--iters", "200", devices=XPU, compile_="on"),
    _acc("q-awq-ar", 0.85, "--alg", "awq,auto_round", "--iters", "200", devices=XPU, compile_="on"),
    _acc("q-mxfp4", 0.62, "--scheme", "MXFP4", "--iters", "200", devices=XPU, compile_="on"),
    _acc("q-nvfp4", 0.72, "--scheme", "NVFP4", "--iters", "200", devices=XPU, compile_="on"),
    _acc("q-kvfp8", 0.84, "--iters", "200", "--static_kv_dtype", "fp8", devices=XPU, compile_="on"),
]


def _cov(cid, ratio, *args, compile_="on"):
    return Case(
        cid,
        "cov_llama",
        "llama",
        args,
        devices=XPU,
        tier="coverage",
        check="acc",
        min_ratio=ratio,
        compile=compile_,
        calib=False,
    )


# Llama-3.2-1B exercises the rotation/AWQ paths on RMSNorm + RoPE + GQA.
COVERAGE = [
    _cov("l-rtn", 0.55, "--iters", "0", "--disable_opt_rtn", compile_="off"),
    _cov("l-ar", 0.85, "--iters", "200"),
    _cov("l-awq-ar", 0.85, "--alg", "awq,auto_round", "--iters", "200"),
    _cov("l-teq-ar", 0.85, "--alg", "teq,auto_round", "--iters", "200"),
    _cov("l-hadamard-ar", 0.83, "--alg", "hadamard,auto_round", "--iters", "200"),
    _cov("l-quarot-ar", 0.83, "--alg", "quarot,auto_round", "--iters", "200"),
    # SpinQuant is experimental: no compile expectation.
    _cov("l-spinquant-ar", 0.80, "--alg", "spinquant,auto_round", "--iters", "200", compile_=None),
]

# Whole-network training paths; smoke only (quantize + load).
TRAIN = [
    Case("qwen2l-qat", "train", "qwen2l", ("--alg", "qat", "--iters", "20"), devices=XPU),
    Case("qwen2l-qad", "train", "qwen2l", ("--alg", "qad", "--iters", "20"), devices=XPU),
    Case("qwen2l-ar-qad", "train", "qwen2l", ("--alg", "auto_round,qad", "--iters", "20"), devices=XPU),
]

CASES = [*SMOKE, *ACCURACY, *COVERAGE, *TRAIN]

ORDER_CHECKS = [
    OrderCheck("acc_dense", "q-ar", "q-rtn"),
    OrderCheck("acc_dense", "q-arv2", "q-rtn", devices=XPU),
    OrderCheck("acc_dense", "q-awq-ar", "q-rtn", devices=XPU),
    OrderCheck("cov_llama", "l-ar", "l-rtn", devices=XPU),
]
