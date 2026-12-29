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
"""MoE cases: seeded tiny Qwen3-MoE (compile rule, expert quantization) and a real small MoE (OLMoE)."""

from ..framework.cases import Case

CPU, XPU = ("cpu",), ("xpu",)


def _tiny(cid, group, compile_, *args, devices):
    # Random weights: only finiteness/loadability is meaningful, so use HF generation instead of lm-eval.
    return Case(cid, group, "tiny_moe", args, devices=devices, compile=compile_, check="generate")


CASES = [
    # MoE keeps torch.compile on even when iters < 10.
    _tiny("moe-optrtn", "moe", "off", "--iters", "0", devices=XPU),
    _tiny("moe-ar-i1", "moe", "on", "--iters", "1", devices=XPU),
    _tiny("moe-ar", "moe", "on", "--iters", "200", devices=XPU),
    _tiny("moe-awq-ar", "moe", "on", "--alg", "awq,auto_round", "--iters", "200", devices=XPU),
    _tiny("moe-mxfp4", "moe", "on", "--scheme", "MXFP4", "--iters", "200", devices=XPU),
    _tiny("moe-optrtn", "multimodal_light", "off", "--iters", "0", devices=CPU),
    _tiny("moe-ar-i1", "multimodal_light", "on", "--iters", "1", devices=CPU),
    Case(
        "olmoe-ar",
        "moe",
        "olmoe",
        ("--iters", "200"),
        devices=XPU,
        tier="coverage",
        check="acc",
        min_ratio=0.85,
        compile="on",
        calib=False,
    ),
]

ORDER_CHECKS = []
