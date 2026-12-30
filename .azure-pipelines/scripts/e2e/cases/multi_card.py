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
"""Multi-card XPU cases: quantization spreads blocks over 2 cards; the artifact is checked on a single card."""

from ..framework.cases import Case

XPU = ("xpu",)


def _mc(cid, model, args, device_map="auto", **kw):
    return Case(cid, "multi_card", model, args, devices=XPU, device_map=device_map, min_cards=2, **kw)


CASES = [
    _mc("mc-q-ar", "qwen", ("--iters", "200"), tier="accuracy", check="acc", min_ratio=0.85, compile="on"),
    _mc("mc-q-ar-01", "qwen", ("--iters", "200"), device_map="0,1", compile="on"),
    _mc("mc-q-autoscheme", "qwen", ("--scheme", "W2A16,W4A16", "--bits", "3", "--iters", "200"), max_ppl_ratio=6.0),
    _mc("mc-l-ar", "llama", ("--iters", "200"), tier="coverage", check="acc", min_ratio=0.85, calib=False),
    _mc("mc-moe-ar", "tiny_moe", ("--iters", "200"), check="generate", compile="on"),
    _mc("mc-olmoe-ar", "olmoe", ("--iters", "200"), tier="coverage", check="acc", min_ratio=0.85, calib=False),
    _mc("mc-qvl-text-ar", "qwen_vl", ("--iters", "200"), tier="coverage", check="vlm", expect="red"),
]

ORDER_CHECKS = []
