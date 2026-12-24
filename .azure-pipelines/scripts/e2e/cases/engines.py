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
"""Export format x inference engine cases (llama.cpp on CPU, vLLM on XPU)."""

from ..framework.cases import Case

AR = ("--iters", "200")


def _gguf(cid, scheme, *args, expect=None):
    return Case(
        cid,
        "gguf_llamacpp",
        "qwen",
        ("--scheme", scheme, "--format", scheme, *args),
        devices=("cpu",),
        tier="coverage",
        check="gguf",
        expect=expect,
    )


def _vllm(cid, fmt, *args):
    return Case(
        cid,
        "engine_vllm",
        "qwen",
        (*AR, "--format", fmt, *args),
        devices=("xpu",),
        tier="coverage",
        check="vllm",
        expect="Paris",
    )


CASES = [
    _gguf("q-gguf-q4km-rtn", "gguf:q4_k_m", "--iters", "0", expect="Paris"),
    _gguf("q-gguf-q4km-ar", "gguf:q4_k_m", "--iters", "50", expect="Paris"),
    # 2-bit on a 0.6B model is too lossy for a factual keyword; check load + non-empty generation only.
    _gguf("q-gguf-q2ks-ar", "gguf:q2_k_s", "--iters", "50"),
    _vllm("q-vllm-autoround", "auto_round"),
    _vllm("q-vllm-gptq", "auto_gptq"),
    _vllm("q-vllm-awq", "auto_awq"),
    _vllm("q-vllm-llmc", "llm_compressor"),
]

ORDER_CHECKS = []
