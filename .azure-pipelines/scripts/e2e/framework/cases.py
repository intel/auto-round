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
"""Declarative case model for the e2e matrix."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

DEVICES = ("cpu", "xpu")
TIERS = ("smoke", "accuracy", "coverage")

# What happens after quantization succeeds:
#   none      artifact exists (and NaN/compile checks on the quantization log)
#   load      lm-eval on a small limit: quantized model loads and produces a finite score
#   acc       lm-eval on the full limit, compared with the BF16 baseline of the same device
#   generate  HF greedy generation, optional keyword assertion
#   gguf      llama.cpp loads the .gguf and generates, optional keyword assertion
#   vllm      vLLM loads the checkpoint and generates, optional keyword assertion
#   vlm       HF multimodal generation on a synthetic image, optional keyword assertion
#   omni      Omni thinker text generation + quantized-submodule layout check
#   diffusion generate one image and compare it with the BF16 pipeline (cosine similarity)
CHECKS = ("none", "load", "acc", "generate", "gguf", "vllm", "vlm", "omni", "diffusion")

DEFAULT_TIMEOUT = {"smoke": 30 * 60, "accuracy": 90 * 60, "coverage": 120 * 60}

# Compile-state expectations were measured on XPU; other devices only record the state.
COMPILE_ASSERT_DEVICES = ("xpu",)


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    model: str
    args: tuple[str, ...]
    devices: tuple[str, ...] = DEVICES
    tier: str = "smoke"
    check: str = "load"
    compile: str | None = None  # "on" / "off" / None (unchecked)
    min_ratio: float | None = None  # acc: quantized/BF16 ; diffusion: cosine similarity floor
    max_ppl_ratio: float | None = None  # load: quantized/BF16 perplexity ceiling (default runner.SMOKE_PPL_RATIO)
    expect: str | None = None  # keyword for generate/gguf/vllm/vlm/omni checks
    calib: bool = True  # add the short calibration budget (--nsamples 32 --seqlen 512)
    timeout: int | None = None
    requires: tuple[str, ...] = ()  # importable modules needed by the check
    xfail: str | None = None  # reason (with issue link); run with strict=True
    probe: tuple[tuple[str, str], ...] = ()  # extra probe options, e.g. (("steps", "4"), ("size", "256"))
    env: dict[str, str] = field(default_factory=dict)
    device_map: str | None = None  # quantization --device_map override (e.g. "auto", "0,1"); None = the device
    min_cards: int = 1  # cards of ``device`` needed; fewer -> SKIP-deps

    def __post_init__(self):
        assert self.tier in TIERS, f"{self.id}: bad tier {self.tier}"
        assert self.check in CHECKS, f"{self.id}: bad check {self.check}"
        assert set(self.devices) <= set(DEVICES), f"{self.id}: bad devices {self.devices}"
        assert self.compile in (None, "on", "off"), f"{self.id}: bad compile {self.compile}"
        if self.check in ("acc", "diffusion"):
            assert self.min_ratio is not None, f"{self.id}: {self.check} needs min_ratio"

    @property
    def budget(self) -> int:
        return self.timeout or DEFAULT_TIMEOUT[self.tier]


@dataclass(frozen=True)
class OrderCheck:
    """Accuracy of ``better`` must not drop below ``worse - tol`` (both cases in the same run)."""

    group: str
    better: str
    worse: str
    tol: float = 0.01
    devices: tuple[str, ...] = DEVICES

    @property
    def id(self) -> str:
        return f"order:{self.better}>={self.worse}"


def all_cases() -> list[Case]:
    from ..cases import CASES

    keys = [(c.id, d) for c in CASES for d in c.devices]
    dup = {k for k in keys if keys.count(k) > 1}
    assert not dup, f"duplicate (case, device) keys: {sorted(dup)}"
    return list(CASES)


def all_order_checks() -> list[OrderCheck]:
    from ..cases import ORDER_CHECKS

    return list(ORDER_CHECKS)


def _split(value: str | None) -> set[str] | None:
    if not value or value == "all":
        return None
    return {v.strip() for v in value.split(",") if v.strip()}


def select(items, device: str, groups: str | None, tiers: str | None = None, pattern: str | None = None):
    groups_set, tiers_set = _split(groups), _split(tiers)
    regex = re.compile(pattern) if pattern else None
    out = []
    for item in items:
        if device not in item.devices:
            continue
        if groups_set is not None and item.group not in groups_set:
            continue
        if tiers_set is not None and getattr(item, "tier", None) not in tiers_set and isinstance(item, Case):
            continue
        if regex is not None and not regex.search(item.id):
            continue
        out.append(item)
    return out


def groups_for(device: str) -> list[str]:
    return sorted({c.group for c in all_cases() if device in c.devices})
