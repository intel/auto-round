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
"""Model registry for the e2e matrix: real checkpoints plus cached, seeded tiny builds."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass

CACHE_ROOT = os.environ.get("E2E_CACHE_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "tmp"))
_READY = ".e2e_ready.json"


@dataclass(frozen=True)
class ModelSpec:
    source: str  # HF id; also the reference model of tiny builds
    kind: str = "llm"  # llm / vlm / omni / diffusion
    extra_args: tuple[str, ...] = ()
    builder: Callable[[str, str], None] | None = None  # (source_path, dst) -> None
    build_version: int = 1  # bump to invalidate cached tiny builds


_LAYER_KEYS = ("num_hidden_layers", "num_layers", "num_single_layers", "depth", "n_layers", "n_layer")


def _shrink_config(cfg, num_layers: int, overrides: dict | None = None) -> None:
    """Cut layer counts (and apply ``overrides``) on a dict or HF config, including text/vision sub-configs."""

    def _apply(c):
        for key in _LAYER_KEYS:
            if isinstance(c, dict) and key in c:
                c[key] = num_layers
            elif not isinstance(c, dict) and hasattr(c, key):
                setattr(c, key, num_layers)
        layer_types = c.get("layer_types") if isinstance(c, dict) else getattr(c, "layer_types", None)
        if layer_types:
            if isinstance(c, dict):
                c["layer_types"] = layer_types[:num_layers]
            else:
                c.layer_types = layer_types[:num_layers]
        for key, value in (overrides or {}).items():
            if isinstance(c, dict) and key in c:
                c[key] = value
            elif not isinstance(c, dict) and hasattr(c, key):
                setattr(c, key, value)

    _apply(cfg)
    if not isinstance(cfg, dict):
        for sub in ("text_config", "vision_config"):
            if getattr(cfg, sub, None) is not None:
                _apply(getattr(cfg, sub))


def _build_truncated_llm(src: str, dst: str, num_layers: int = 2) -> None:
    """Real weights of the first ``num_layers`` decoder blocks, saved as a standalone checkpoint."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(src)
    _shrink_config(cfg, num_layers)
    AutoModelForCausalLM.from_pretrained(src, config=cfg, dtype=torch.bfloat16).save_pretrained(dst)
    AutoTokenizer.from_pretrained(src).save_pretrained(dst)


def _build_tiny_qwen3_moe(src: str, dst: str) -> None:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(src)
    cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok = 2, 8, 2
    cfg.hidden_size, cfg.intermediate_size, cfg.moe_intermediate_size = 1024, 2048, 512
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 8, 4, 128
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).save_pretrained(dst)
    AutoTokenizer.from_pretrained(src).save_pretrained(dst)


def _build_tiny_qwen25_vl(src: str, dst: str, num_layers: int = 2) -> None:
    """Real weights, truncated to ``num_layers`` language and vision blocks."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(src, dtype=torch.bfloat16)

    def _slice(module) -> None:
        for name, child in module.named_children():
            if isinstance(child, torch.nn.ModuleList) and len(child) > num_layers:
                setattr(module, name, torch.nn.ModuleList(child[:num_layers]))
            else:
                _slice(child)

    _slice(model)
    _shrink_config(model.config, num_layers)
    vision = getattr(model.config, "vision_config", None)
    if vision is not None and hasattr(vision, "fullatt_block_indexes"):
        vision.fullatt_block_indexes = [i for i in vision.fullatt_block_indexes if i < num_layers]
    model.save_pretrained(dst)
    AutoProcessor.from_pretrained(src).save_pretrained(dst)


def _build_tiny_flux(src: str, dst: str, num_layers: int = 1) -> None:
    """Random-weight FLUX pipeline: every component is rebuilt from a shrunken config (no weight download)."""
    import importlib

    import torch

    overrides = {
        "num_attention_heads": 2,
        "attention_head_dim": 128,
        "joint_attention_dim": 256,
        "pooled_projection_dim": 256,
        "hidden_size": 256,
        "max_position_embeddings": 128,
        "intermediate_size": 256,
    }
    weights = ("*.safetensors", "*.safetensors.index.json", "*.bin", "*.pth")
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=src, local_dir=dst, ignore_patterns=list(weights))
    with open(os.path.join(dst, "model_index.json"), encoding="utf-8") as f:
        index = json.load(f)
    torch.manual_seed(0)
    for name, entry in index.items():
        if name in ("scheduler", "tokenizer", "tokenizer_2") or not isinstance(entry, list):
            continue
        lib, cls_name = entry
        if lib not in ("diffusers", "transformers"):
            continue
        cls = getattr(importlib.import_module(lib), cls_name)
        cfg_path = os.path.join(dst, name, "config.json")
        if lib == "diffusers":
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
            _shrink_config(cfg, num_layers, overrides)
            module = cls.from_config(cfg)
        else:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(cfg_path)
            _shrink_config(cfg, num_layers, overrides)
            module = cls._from_config(cfg)
        module.save_pretrained(os.path.join(dst, name))


MODELS: dict[str, ModelSpec] = {
    # dense LLM
    "opt": ModelSpec("facebook/opt-125m"),
    # Built checkpoint (not ``--num_hidden_layers``) so the BF16 smoke baseline evaluates the same network.
    "qwen2l": ModelSpec("Qwen/Qwen3-0.6B", builder=_build_truncated_llm),
    "qwen": ModelSpec("Qwen/Qwen3-0.6B"),
    "llama": ModelSpec("meta-llama/Llama-3.2-1B"),
    # low-precision input checkpoint (re-quantize / re-export path)
    "qwen_fp8": ModelSpec("RedHatAI/Qwen3-0.6B-FP8-BLOCK"),
    # MoE
    "tiny_moe": ModelSpec("Qwen/Qwen3-30B-A3B", builder=_build_tiny_qwen3_moe),
    # ~14 GB in BF16: the BF16 baseline and tuning fit a 24 GB XPU.
    "olmoe": ModelSpec("allenai/OLMoE-1B-7B-0924"),
    # VLM / Omni
    "tiny_vl": ModelSpec("Qwen/Qwen2.5-VL-3B-Instruct", kind="vlm", builder=_build_tiny_qwen25_vl),
    "qwen_vl": ModelSpec("Qwen/Qwen2.5-VL-3B-Instruct", kind="vlm"),
    "qwen_omni": ModelSpec("Qwen/Qwen2.5-Omni-3B", kind="omni"),
    # diffusion
    # dev config (guidance_embeds=True) covers the guidance-embedding layers that schnell lacks; only configs are fetched.
    "tiny_flux": ModelSpec("black-forest-labs/FLUX.1-dev", kind="diffusion", builder=_build_tiny_flux, build_version=3),
    "flux": ModelSpec("black-forest-labs/FLUX.1-schnell", kind="diffusion"),
    "sdxl": ModelSpec("stabilityai/stable-diffusion-xl-base-1.0", kind="diffusion"),
}


def resolve(key: str) -> tuple[str, tuple[str, ...]]:
    """Return (model path or HF id, extra CLI args); tiny models are built once and cached."""
    spec = MODELS[key]
    src = spec.source
    if spec.builder is None:
        return src, spec.extra_args
    dst = os.path.join(CACHE_ROOT, "models", key)
    marker = os.path.join(dst, _READY)
    stamp = {"source": spec.source, "version": spec.build_version}
    if os.path.isfile(marker):
        with open(marker, encoding="utf-8") as f:
            if json.load(f) == stamp:
                return dst, spec.extra_args
    os.makedirs(dst, exist_ok=True)
    spec.builder(src, dst)
    with open(marker, "w", encoding="utf-8") as f:
        json.dump(stamp, f)
    return dst, spec.extra_args


def reference_path(key: str) -> str:
    """Original (unquantized) model of a case, used by BF16 references and pipeline reloads."""
    if MODELS[key].builder is not None:
        return resolve(key)[0]
    return MODELS[key].source
