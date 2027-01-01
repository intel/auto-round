# Copyright (c) 2023 Intel Corporation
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

import inspect
import json
import os
import sys
from collections.abc import Callable

import torch
import torch.nn as nn
import transformers
from tqdm import tqdm

from auto_round.algorithms.transforms.teq.protocol import ROTATION_COMMITTED_ATTR
from auto_round.compressors.utils import is_mx_fp, is_nv_fp
from auto_round.data_type.nvfp import calculate_gparam_by_dtype, validate_nvfp_global_scale
from auto_round.export.common.artifacts import save_artifacts
from auto_round.export.common.packing import pack_layers, prepare_model, release_layer_safely
from auto_round.export.common.serialization import (
    filter_quantization_config,
    is_immediate_saving_mode,
    save_model,
)
from auto_round.export.formats.autoround.qlinear_fp import QuantLinear
from auto_round.export.formats.compressed_tensors.config import initialize_quantization
from auto_round.export.formats.compressed_tensors.transform import (
    _export_hadamard_transform_config,
    _save_immediate_hadamard_weights,
)
from auto_round.export.formats.compressed_tensors.utils import (
    add_autoround_config,
    add_routed_experts_if_moe,
    assign_config_group_targets,
    finalize_llmcompressor_config_names,
    generate_ignore_regex_list,
    select_fallback_group,
)
from auto_round.logger import logger
from auto_round.schemes import is_nvfp4_e5m3_family, is_nvfp4_e5m3_gs, needs_nvfp_global_scale
from auto_round.utils import (
    SUPPORTED_LAYER_TYPES,
    check_start_with_block_name,
    check_to_quantized,
    get_block_names,
    get_lm_head_name,
    get_module,
    set_amax_for_all_moe_layers,
    set_module,
    unsupported_meta_device,
)
from auto_round.wrapper import WrapperWALayer

from .config import check_compressed_tensors_supported
from .static_fp import (
    _configure_gaudi2_fp8_dtype,
    _construct_kv_scheme,
    _construct_nvfp4_kv_scheme,
    _get_attention_config,
    _use_fp8_attention,
    _use_fp8_kv,
    _use_nvfp4_kv,
)

__all__ = [
    "pack_layer",
    "save_checkpoint",
]


def _prefix_agnostic_targets(targets):
    """Rewrite exact MLP/``lm_head`` override targets to prefix-agnostic regexes.

    Exact checkpoint names are remapped by the inference stack's weight mapper,
    but dot-less ``lm_head`` is skipped by that mapper (e.g. a Qwen3.5 VLM keeps
    it as ``language_model.lm_head``). The ``re:`` patterns match both the full
    checkpoint and the runtime namespace, including fused ``gate_up_proj``.
    """
    rewritten = []
    for name in targets:
        if name == "lm_head" or name.endswith(".lm_head"):
            target = "re:.*lm_head"
        elif name.endswith((".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj")):
            target = "re:.*mlp.*proj.*"
        else:
            target = name
        if target not in rewritten:
            rewritten.append(target)
    return rewritten


def _set_input_global_scale(layer, name, act_data_type=None, device="cpu"):
    input_global_scale = getattr(layer, "input_global_scale", None)
    if input_global_scale is None:
        if getattr(layer, "act_max", None) is None:
            raise ValueError(f"Missing activation statistics for '{name}.input_global_scale'.")
        layer_act_data_type = getattr(layer, "act_data_type", None) or act_data_type
        try:
            input_global_scale = calculate_gparam_by_dtype(layer.act_max, layer_act_data_type, layer.group_size, device)
        except ValueError as e:
            raise ValueError(f"Cannot generate '{name}.input_global_scale': {e}") from e
        validate_nvfp_global_scale(input_global_scale, f"{name}.input_global_scale")
        layer.input_global_scale = input_global_scale
        delattr(layer, "act_max")
    else:
        validate_nvfp_global_scale(input_global_scale, f"{name}.input_global_scale")


def pack_layer(name, model, device=None):
    layer = get_module(model, name)
    if type(layer) not in SUPPORTED_LAYER_TYPES and not isinstance(layer, WrapperWALayer):  ##already packed
        return

    if isinstance(layer, WrapperWALayer):  # revert WrapperWALayer for offline usage
        wp_layer = layer
        layer = wp_layer.orig_layer
        set_module(model, name, layer)

    orig_device = layer.weight.device
    data_type = layer.data_type
    act_bits = layer.act_bits
    act_data_type = layer.act_data_type
    bits = layer.bits
    if bits > 8:
        return
    group_size = layer.group_size
    sym = layer.sym

    if needs_nvfp_global_scale(act_data_type) and act_bits <= 8:
        _set_input_global_scale(layer, name)
    if needs_nvfp_global_scale(data_type):
        validate_nvfp_global_scale(getattr(layer, "weight_global_scale", None), f"{name}.weight_global_scale")

    # QuantLinear = get_fp_qlinear(backend, bits, group_size, sym)

    if type(layer) == nn.Linear:
        in_features = layer.in_features
        out_features = layer.out_features
    elif type(layer) == nn.Conv2d:
        in_features = layer.in_channels
        out_features = layer.out_channels
    elif type(layer) == transformers.pytorch_utils.Conv1D:
        in_features = layer.weight.shape[0]
        out_features = layer.weight.shape[1]

    bias = layer.bias is not None
    ##bias = True  ## if using the above, llama3 lambada RTN will be NAN , TODO why?
    qlayer = QuantLinear(  ##pylint: disable=E1123
        bits,
        group_size,
        in_features,
        out_features,
        bias,
        weight_dtype=layer.weight.dtype,
        sym=sym,
        data_type=data_type,
        act_bits=act_bits,
        act_data_type=act_data_type,
    )

    qlayer.device = orig_device
    scale = layer.scale
    global_scale = getattr(layer, "weight_global_scale", None)
    input_global_scale = getattr(layer, "input_global_scale", None)
    # zero = layer.zp # no zeros to handle, as mxfp/nvfp do not support asym quantization
    qlayer.pack(layer, scale, global_scale=global_scale, input_global_scale=input_global_scale, device=device)
    qlayer.to(orig_device)
    # Preserve the rotation commit marker across the layer/QuantLinear swap so
    # the exporter can declare transforms only for actually rotated layers.
    if getattr(layer, ROTATION_COMMITTED_ATTR, False):
        qlayer.__dict__[ROTATION_COMMITTED_ATTR] = True
    set_module(model, name, qlayer)
    # Note: release weight and bias explicitly, in case they are referenced elsewhere
    release_layer_safely(layer)


def _get_scheme(bits, data_type, act_bits=16):
    """Determine the compressed-tensors format string for a given data type and bit-width."""
    if data_type == "int" and 2 <= bits <= 8 and act_bits >= 16:
        return f"W{bits}A16"
    if is_mx_fp(data_type):
        return "MXFP4" if bits == 4 else "MXFP8"
    if is_nv_fp(data_type):
        return "NVFP4"
    if data_type == "nvfp4_v2":
        return "NVFP4_E5M3"
    if is_nvfp4_e5m3_gs(data_type):
        return "NVFP4_E5M3_GS"
    return None


def _get_group_format(bits, data_type):
    """Determine the compressed-tensors format string for a given data type and bit-width."""
    if data_type == "int":
        return "pack-quantized"
    if is_mx_fp(data_type):
        return "mxfp4-pack-quantized" if bits == 4 else "mxfp8-quantized"
    if is_nv_fp(data_type):
        return "nvfp4-pack-quantized"
    if data_type == "nvfp4_v2":
        return "nvfp4-e5m3-pack-quantized"
    if is_nvfp4_e5m3_gs(data_type):
        return "nvfp4-e5m3-gs-pack-quantized"
    return "float-quantized"


def _attention_modules_have_nvfp4_kv_scales(model: torch.nn.Module) -> bool:
    """True when every attention module collected NVFP4 KV global scales in calibration.

    The ``k_global_scale``/``v_global_scale`` parameters are only registered
    once the calibration forwards observed KV magnitudes, so their presence on
    all attention modules is the signal that an NVFP4 ``kv_cache_scheme`` can
    be exported with valid static scales.
    """
    from auto_round.experimental.utils import is_attention_module

    num_attention_modules = 0
    for module in model.modules():
        if is_attention_module(module):
            num_attention_modules += 1
            if not isinstance(getattr(module, "k_global_scale", None), torch.nn.Parameter) or not isinstance(
                getattr(module, "v_global_scale", None), torch.nn.Parameter
            ):
                return False
    return num_attention_modules > 0


def _build_mixed_fp_quantization_config(
    scheme_groups,
    layer_config,
    ignore,
    global_bits,
    global_data_type,
    global_act_bits,
    model,
    static_kv_dtype=None,
    static_attention_dtype=None,
    static_kv_granularity="tensor",
    static_attention_granularity="tensor",
):
    """Build a quantization config dict for mixed-precision scenarios.

    Creates multiple config groups with per-group format strings using compressed_tensors
    QuantizationScheme objects. Override groups (non-default schemes with specific layer
    targets) that aren't the configured global scheme follow it. The largest group still
    uses targets=["Linear"] as a catch-all. Top-level format is set to "mixed-precision".

    Args:
        scheme_groups: dict mapping (bits, data_type, act_bits) -> list of layer names
        layer_config: per-layer quantization configs
        ignore: list of layers/patterns to ignore
        global_bits: global quantization bit-width
        global_data_type: global quantization data type
    Returns:
        quantization_config dict
    """
    global_key = (global_bits, global_data_type, global_act_bits)
    # The ignore list is only trusted to complete a ["Linear"] target when a default group exists.
    fallback_key = select_fallback_group(scheme_groups, global_key) if global_key in scheme_groups else None
    group_targets = assign_config_group_targets(
        scheme_groups, ["Linear"] if fallback_key is not None else None, fallback_key
    )

    # Keep the configured global scheme at group_0 without changing which group is the fallback.
    override_groups = []
    fallback_group = None
    for key, layer_names in scheme_groups.items():
        if key == fallback_key:
            fallback_group = (key, layer_names)
        else:
            override_groups.append((key, layer_names))
    global_group = (global_key, scheme_groups[global_key]) if global_key in scheme_groups else None
    ordered = (
        ([global_group] if global_group else [])
        + [group for group in override_groups if group[0] != global_key]
        + ([fallback_group] if fallback_group and fallback_key != global_key else [])
    )

    config_groups = {}
    group_formats = {}
    for idx, ((lbits, ldata_type, lact_bits), layer_names) in enumerate(ordered):
        group_name = f"group_{idx}"
        scheme = _get_scheme(lbits, ldata_type, lact_bits)
        if scheme is None:
            raise ValueError(f"Unsupported layer scheme: data_type={ldata_type}, bits={lbits}, act_bits={lact_bits}.")
        tmp_quantization_config = initialize_quantization(scheme=scheme)
        tmp_quantization_config = tmp_quantization_config.config_groups["group_0"]
        targets = _prefix_agnostic_targets(group_targets[(lbits, ldata_type, lact_bits)])
        # A fallback group uses ["Linear"], which does not match ParallelLMHead in
        # vLLM; keep lm_head explicitly targeted when this group quantizes it.
        if "re:.*lm_head" not in targets and any(
            name == "lm_head" or name.endswith(".lm_head") for name in layer_names
        ):
            targets = [*targets, "re:.*lm_head"]
        tmp_quantization_config.targets = targets
        config_groups[group_name] = tmp_quantization_config
        group_formats[group_name] = _get_group_format(lbits, ldata_type)

    use_fp8_attention = _use_fp8_attention(static_attention_dtype)
    use_fp8_kv = _use_fp8_kv(static_kv_dtype)
    use_nvfp4_kv = _use_nvfp4_kv(static_kv_dtype)
    if use_fp8_attention:
        attention_config = _get_attention_config(model, static_attention_granularity)
    else:
        attention_config = None
    kv_granularity = static_attention_granularity if use_fp8_attention else static_kv_granularity
    kv_cache_scheme = _resolve_kv_cache_scheme(
        model,
        use_fp8_kv=use_fp8_kv,
        use_nvfp4_kv=use_nvfp4_kv,
        use_fp8_attention=use_fp8_attention,
        kv_granularity=kv_granularity,
    )
    quantization_config = initialize_quantization(
        scheme=None,
        config_groups=config_groups,
        kv_cache_scheme=kv_cache_scheme,
        ignore=ignore,
    )
    quantization_config = quantization_config.to_dict()

    # Set per-group format and top-level mixed-precision format
    quantization_config["format"] = "mixed-precision"
    for group_name, fmt in group_formats.items():
        quantization_config["config_groups"][group_name]["format"] = fmt
    quantization_config["provider"] = "auto-round"
    _configure_gaudi2_fp8_dtype(quantization_config)
    if attention_config is not None:
        quantization_config["attention_input_activations"] = attention_config

    return quantization_config


def _resolve_kv_cache_scheme(
    model: torch.nn.Module,
    use_fp8_kv: bool,
    use_nvfp4_kv: bool,
    use_fp8_attention: bool,
    kv_granularity: str = "tensor",
):
    """Pick the KV cache scheme for the exported compressed-tensors config."""
    if use_nvfp4_kv and (use_fp8_kv or use_fp8_attention):
        raise ValueError(
            "static_kv_dtype 'nvfp4' conflicts with the FP8 static attention/KV options; "
            "please set only one of them."
        )
    if use_nvfp4_kv:
        if not _attention_modules_have_nvfp4_kv_scales(model):
            raise ValueError(
                "NVFP4 static KV cache quantization was requested "
                "(static_kv_dtype='nvfp4') but no k_global_scale/v_global_scale "
                "parameters were collected. Quantize with calibration data and "
                "static_kv_dtype='nvfp4' set (or drop the NVFP4 KV option)."
            )
        return _construct_nvfp4_kv_scheme()
    if use_fp8_kv or use_fp8_attention:
        return _construct_kv_scheme(kv_granularity)
    return None


def save_checkpoint(
    output_dir: str,
    model: torch.nn.Module = None,
    tokenizer: Callable | None = None,
    layer_config: dict | None = None,
    inplace: bool = True,
    device: str | torch.device = "cpu",
    backend: str | None = None,
    serialization_dict: dict | None = None,
    **kwargs,
) -> torch.nn.Module:
    """
    Saves a quantized model of mxfp/nvfp data_type in the llm-compressor format.

    Args:
        output_dir (str): The directory where the quantized model will be saved.
        inplace (bool, optional): If True, modifies the model in place. Otherwise, creates a deepcopy of the model.
                                Default is True.
        backend (str, optional): The backend to be used for quantization.
                                  Default is "autoround:exllamav2".
        **kwargs: Additional keyword arguments including:
            - model (nn.Module): The model to be quantized.
            - layer_config (dict): The layer configuration for each layer.
            - serialization_dict (dict): The serialization configuration.
            - tokenizer (Tokenizer, optional): The tokenizer to be saved.

    Returns:
        None

    Raises:
        ValueError: If the backend is not supported.
    """
    bits = serialization_dict.get("bits", None)
    data_type = serialization_dict.get("data_type", None)
    act_bits = serialization_dict.get("act_bits", None)
    act_data_type = serialization_dict.get("act_data_type", None)
    safe_serialization = kwargs.get("safe_serialization", True)
    model = prepare_model(model, inplace, device="cpu" if not inplace else None)
    processor = kwargs.get("processor", None)
    regex_config = serialization_dict.pop("regex_config")
    extra_config = {}

    if act_bits <= 8:
        # revert WrapperWALayer for offline usage
        for n, m in model.named_modules():
            if isinstance(m, WrapperWALayer):
                orig_layer = m.orig_layer
                set_module(model, n, orig_layer)

    if needs_nvfp_global_scale(act_data_type or "") and "static_gs" in str(act_data_type).lower():
        # generate static input_global_scale
        for n, m in model.named_modules():
            if type(m) in SUPPORTED_LAYER_TYPES:
                layer = m
                if hasattr(layer, "act_bits") and layer.act_bits < 8:
                    _set_input_global_scale(layer, n, act_data_type, model.device)
        # update fused input_global_scale
        from auto_round.data_type.utils import update_fused_layer_global_scales

        modules = list(model.modules())
        for module in tqdm(modules, desc="Update input global scale for fuse modules"):
            update_fused_layer_global_scales(module, base_name="input")

    names = list(layer_config.keys())
    if not unsupported_meta_device(model):
        pack_layers(model, names, kwargs.get("_pack_layer") or pack_layer, device=device)

    ignore = generate_ignore_regex_list(regex_config=regex_config, layer_config=layer_config)
    lm_head_name = get_lm_head_name(model)
    if lm_head_name and lm_head_name not in layer_config and lm_head_name not in ignore:
        ignore.append(lm_head_name)

    # get llm-compressor format config
    check_compressed_tensors_supported(raise_error=True)

    # Detect mixed precision by grouping quantized layers by (bits, data_type)
    scheme_groups = {}  # (bits, data_type, act_bits) -> list of layer names
    for name, cfg in layer_config.items():
        layer_bits = cfg.get("bits", bits)
        layer_dt = cfg.get("data_type", data_type)
        if layer_bits > 8:
            continue
        layer_act_bits = cfg.get("act_bits")
        if layer_act_bits is None:
            layer_act_bits = act_bits if act_bits is not None else 16
        key = (layer_bits, layer_dt, layer_act_bits)
        scheme_groups.setdefault(key, []).append(name)

    is_mixed = len(scheme_groups) > 1

    use_fp8_attention = _use_fp8_attention(serialization_dict.get("static_attention_dtype", None))
    static_attention_granularity = serialization_dict.get("static_attention_granularity", "tensor")
    static_kv_granularity = serialization_dict.get("static_kv_granularity", "tensor")
    kv_granularity = static_attention_granularity if use_fp8_attention else static_kv_granularity
    kv_cache_scheme = _resolve_kv_cache_scheme(
        model,
        use_fp8_kv=_use_fp8_kv(serialization_dict.get("static_kv_dtype", None)),
        use_nvfp4_kv=_use_nvfp4_kv(serialization_dict.get("static_kv_dtype", None)),
        use_fp8_attention=use_fp8_attention,
        kv_granularity=kv_granularity,
    )

    if is_mixed:
        quantization_config = _build_mixed_fp_quantization_config(
            scheme_groups,
            layer_config,
            ignore,
            bits,
            data_type,
            act_bits if act_bits is not None else 16,
            model,
            static_kv_dtype=serialization_dict.get("static_kv_dtype", None),
            static_attention_dtype=serialization_dict.get("static_attention_dtype", None),
            static_kv_granularity=static_kv_granularity,
            static_attention_granularity=static_attention_granularity,
        )
    elif bits >= 16:
        if not scheme_groups:
            raise ValueError(
                "LLMCompressor export requires quantized layer overrides for a full-precision default scheme."
            )
        (layer_bits, layer_data_type, layer_act_bits), targets = next(iter(scheme_groups.items()))
        scheme = _get_scheme(layer_bits, layer_data_type, layer_act_bits)
        if scheme is None:
            raise ValueError(
                f"Unsupported layer override data_type={layer_data_type}, bits={layer_bits}, act_bits={layer_act_bits}."
            )
        quantization_config = initialize_quantization(
            scheme=scheme,
            targets=add_routed_experts_if_moe(list(targets), targets),
            kv_cache_scheme=kv_cache_scheme,
            ignore=ignore,
        )
        quantization_config.format = _get_group_format(layer_bits, layer_data_type)
        quantization_config = quantization_config.to_dict()
        quantization_config["provider"] = "auto-round"
    elif is_nvfp4_e5m3_family(data_type):
        from auto_round.export.formats.compressed_tensors.config import initialize_nvfp4_e5m3_quantization

        quantization_config = initialize_nvfp4_e5m3_quantization(
            ignore=ignore, with_global_scale=is_nvfp4_e5m3_gs(data_type)
        )
        quantization_config["provider"] = "auto-round"
    else:
        scheme = _get_scheme(bits, data_type, act_bits if act_bits is not None else 16)
        if scheme is None:
            raise ValueError(f"Unsupported combination of data_type={data_type} and bits={bits}.")

        format = _get_group_format(bits, data_type)
        quantization_config = initialize_quantization(
            scheme=scheme,
            kv_cache_scheme=kv_cache_scheme,
            ignore=ignore,
        )
        if use_fp8_attention:
            attention_config = _get_attention_config(model, static_attention_granularity)
        else:
            attention_config = None
        quantization_config.format = format
        quantization_config = quantization_config.to_dict()
        quantization_config["provider"] = "auto-round"
        _configure_gaudi2_fp8_dtype(quantization_config)
        if attention_config is not None:
            quantization_config["attention_input_activations"] = attention_config
    quantization_config = finalize_llmcompressor_config_names(
        quantization_config,
        model,
        [],
        [name for names in scheme_groups.values() for name in names],
    )
    quantization_config = add_autoround_config(quantization_config, serialization_dict)
    transform_config = _export_hadamard_transform_config(model, data_type, ignore=ignore)
    if transform_config is not None:
        quantization_config["transform_config"] = transform_config
    if hasattr(model, "config"):
        model.config.quantization_config = quantization_config
    if output_dir is None:
        return model

    immediate_saving = is_immediate_saving_mode(model, serialization_dict)
    if immediate_saving and transform_config is not None and not safe_serialization:
        raise ValueError("Hadamard immediate export requires safe_serialization=True")
    if os.path.exists(output_dir) and not immediate_saving:
        logger.warning(f"{output_dir} already exists, this may cause model conflict")
    save_artifacts(output_dir, tokenizer, processor, kwargs.get("image_processor"))

    dtype = None
    save_model(model, output_dir, safe_serialization=safe_serialization, dtype=dtype, immediate_saving=immediate_saving)
    if immediate_saving and transform_config is not None:
        _save_immediate_hadamard_weights(model, output_dir)

    return model
