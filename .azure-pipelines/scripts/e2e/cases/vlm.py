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
"""VLM cases: text-only vs. vision-tower quantization, checked on a synthetic image (red circle)."""

from ..framework.cases import Case

CPU, XPU = ("cpu",), ("xpu",)

CASES = [
    # Tiny random-weight VLM: multimodal forward must stay finite after quantization.
    Case("tinyvl-text", "multimodal_light", "tiny_vl", ("--iters", "0"), devices=CPU, check="vlm"),
    Case(
        "tinyvl-nontext",
        "multimodal_light",
        "tiny_vl",
        ("--iters", "0", "--quant_nontext_module"),
        devices=CPU,
        check="vlm",
    ),
    # Real Qwen2.5-VL-3B: the answer must still name the circle color.
    Case(
        "qvl-text-ar",
        "vlm_omni",
        "qwen_vl",
        ("--iters", "200"),
        devices=XPU,
        tier="coverage",
        check="vlm",
        expect="red",
    ),
    Case(
        "qvl-nontext-ar",
        "vlm_omni",
        "qwen_vl",
        ("--iters", "200", "--quant_nontext_module"),
        devices=XPU,
        tier="coverage",
        check="vlm",
        expect="red",
    ),
]

ORDER_CHECKS = []
