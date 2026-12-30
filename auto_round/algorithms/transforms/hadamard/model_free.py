# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Grouped Hadamard rotation of checkpoint tensors before model-free RTN."""

from __future__ import annotations

import torch
from safetensors import safe_open

from auto_round.algorithms.transforms.hadamard.config import RotationConfig
from auto_round.algorithms.transforms.hadamard.dispatcher import resolve_hadamard_backend
from auto_round.algorithms.transforms.hadamard.inplace.hooks import GroupOnlineHadamardHook
from auto_round.algorithms.transforms.hadamard.inplace.model_config import MAPPING_REGISTRY
from auto_round.algorithms.transforms.hadamard.transforms import HadamardTransform
from auto_round.utils.path_safety import resolve_within_directory

_FUSION_MODEL_TYPES = ("llama", "qwen2", "qwen3")


def resolve_rotation(raw, scheme, output_format, model_type=None):
    from auto_round.algorithms.transforms import normalize_rotation_config

    config = normalize_rotation_config(raw)
    if not isinstance(config, RotationConfig) or config.hadamard_type not in ("hadamard", "inplace_hadamard"):
        raise ValueError("Model-free rotation requires deterministic Hadamard.")
    backend = resolve_hadamard_backend(config.model_copy(), scheme.data_type or "int")
    config = config.model_copy()
    if config.block_size is None:
        config.block_size = min(scheme.group_size, 128) if scheme.group_size > 0 else 128
    if config.fuse_online_to_weight is None and backend == "transform":
        config.fuse_online_to_weight = False
    elif config.fuse_online_to_weight is None and model_type is not None:
        from auto_round import envs

        config.fuse_online_to_weight = envs.AR_FUSE_ONLINE_ROTATION or model_type in _FUSION_MODEL_TYPES
    size = config.block_size
    if not 0 < size <= 128 or size & (size - 1):
        raise ValueError("Model-free Hadamard block_size must be a positive power of two <= 128.")
    if model_type is not None and not config.allow_online_rotation and not config.fuse_online_to_weight:
        raise ValueError("Disabling online rotation requires fuse_online_to_weight=True.")
    if output_format not in ("auto_round", "auto_round:auto_gptq", "fake"):
        raise ValueError("Model-free Hadamard requires auto_round or fake output, not compressed-tensors.")
    return config.model_dump()


def plan_fusion(config, weight_map):
    """Map each input projection to its source RMSNorm and locate any omitted tied head."""
    model_type = config.get("model_type")
    if model_type not in _FUSION_MODEL_TYPES:
        raise ValueError(f"Model-free fused Hadamard requires a supported dense RMSNorm model, got {model_type!r}.")
    mapping = MAPPING_REGISTRY[model_type]
    embedding = mapping.embedding + ".weight"
    head = mapping.lm_head + ".weight"
    tied = config.get("tie_word_embeddings", False) and head not in weight_map
    norms = {head: mapping.pre_head_ln + ".weight"}
    required = {embedding}
    for index in range(config["num_hidden_layers"]):
        prefix = f"{mapping.layers_attr}.{index}."
        for attr in (mapping.attn_q, mapping.attn_k, mapping.attn_v):
            norms[prefix + attr + ".weight"] = prefix + mapping.attn_input_ln + ".weight"
        for attr in mapping.mlp_in:
            norms[prefix + attr + ".weight"] = prefix + mapping.mlp_input_ln + ".weight"
        required.update(prefix + attr + ".weight" for attr in (mapping.attn_o, mapping.mlp_out))
    required.update(norms)
    required.update(norms.values())
    if tied:
        required.remove(head)
    missing = required.difference(weight_map)
    if missing:
        raise ValueError(f"Missing tensors for fused Hadamard: {sorted(missing)[:5]}")
    config["tie_word_embeddings"] = False
    by_shard = {}
    for weight, norm in norms.items():
        owner = weight_map[embedding if tied and weight == head else weight]
        by_shard.setdefault(owner, {})[weight] = (norm, weight_map[norm])
    return by_shard


def online_target(name, rotation, model_type):
    if not rotation["allow_online_rotation"] or "lm_head" in name:
        return False
    if not rotation["fuse_online_to_weight"]:
        return True
    mapping = MAPPING_REGISTRY[model_type]
    return name.endswith(("." + mapping.attn_o, "." + mapping.mlp_out))


class ShardRotation:
    """Keep only the small norm vectors and one Hadamard block live across weights."""

    def __init__(self, rotation, model_type, tensors, norm_sources, shard_name, shard_dir, device):
        self.rotation = rotation
        self.model_type = model_type
        self.transform = HadamardTransform(rotation["block_size"], device=device, precision=torch.float32)
        self.norms = {}
        self.mapping = None
        if not rotation["fuse_online_to_weight"]:
            return
        self.mapping = mapping = MAPPING_REGISTRY[model_type]
        head = mapping.lm_head + ".weight"
        if head in norm_sources and head not in tensors:
            tensors[head] = tensors[mapping.embedding + ".weight"]
        vectors = {}
        for weight, (norm, donor) in norm_sources.items():
            if donor == shard_name:
                vectors[norm] = tensors[norm]
            elif norm not in vectors:
                path = resolve_within_directory(shard_dir, donor, origin="Hadamard norm shard")
                with safe_open(str(path), framework="pt", device="cpu") as source:
                    vectors[norm] = source.get_tensor(norm)
            self.norms[weight] = vectors[norm]

    def _rotate(self, value):
        if value.shape[-1] % self.transform.size:
            raise ValueError(f"Hadamard block_size={self.transform.size} must divide dimension {value.shape[-1]}.")
        return self.transform(value.contiguous()).to(value)

    def apply(self, name, tensor, quantized):
        layer, _, parameter = name.rpartition(".")
        mapping = self.mapping
        online = quantized and parameter == "weight" and online_target(layer, self.rotation, self.model_type)
        if mapping is None and not online:
            return tensor
        value = tensor
        if mapping is not None:
            if layer == mapping.pre_head_ln or layer.endswith(
                ("." + mapping.attn_input_ln, "." + mapping.mlp_input_ln)
            ):
                return torch.ones_like(tensor)
            if name in self.norms:
                value = value * self.norms[name].to(value)
            if name in self.norms or name == mapping.embedding + ".weight":
                value = self._rotate(value.to(self.transform.weight.device))
            elif layer.endswith(("." + mapping.attn_o, "." + mapping.mlp_out)) and parameter in ("bias", "weight"):
                value = (
                    self._rotate(value.to(self.transform.weight.device).T).T.contiguous()
                    if parameter == "weight"
                    else self._rotate(value.to(self.transform.weight.device))
                )
        if online:
            value = self._rotate(value.to(self.transform.weight.device))
        return value.to(tensor.device)


def register_online_hooks(model, rotation, layer_configs):
    from auto_round.utils.model import check_to_quantized

    if not rotation["allow_online_rotation"]:
        return
    size = rotation["block_size"]
    if not 0 < size <= 128 or size & (size - 1):
        raise ValueError("Invalid model-free runtime Hadamard block_size; expected a power of two <= 128.")
    matrix = HadamardTransform(size, device="cpu", precision=torch.float32).weight.detach()
    hook = GroupOnlineHadamardHook(size, had_matrix=matrix)
    for name, config in layer_configs.items():
        if check_to_quantized(config) and online_target(name, rotation, model.config.model_type):
            model.get_submodule(name).register_forward_pre_hook(hook, prepend=True)
