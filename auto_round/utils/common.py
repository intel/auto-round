# Copyright (c) 2025 Intel Corporation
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
from __future__ import annotations

import copy
import importlib
import os
import re
import sys
from dataclasses import dataclass
from functools import lru_cache, wraps
from types import SimpleNamespace
from typing import Any

import torch
import transformers
from packaging import version

from auto_round.export.formats.gguf.config import GGUF_CONFIG
from auto_round.logger import logger
from auto_round.utils.regex import matches_any_regex, to_standard_regex  # noqa: F401


def _normalize_tensor_name_for_warning(name: str, numeric_replacement: str = "<idx>") -> str:
    """Normalize tensor names for warning deduplication.

    Replace standalone numeric path segments (e.g. ``layers.12.experts.3``)
    and bracket indices (e.g. ``layers[12]``) with a fixed placeholder
    (``<idx>`` by default) so warning keys are stable across different
    layer/expert ids.
    """
    parts = name.split(".")
    normalized_parts = []
    for part in parts:
        if part.isdigit():
            normalized_parts.append(numeric_replacement)
            continue
        normalized_parts.append(re.sub(r"\[(\d+)\]", f"[{numeric_replacement}]", part))
    return ".".join(normalized_parts)


def _compact_name_diffs(a: str, b: str) -> tuple[str, str]:
    """Return the minimal differing fragments of two dotted/comma-separated names.

    Handles comma-separated lists by diffing each corresponding part. For each
    dotted name pair, the common prefix and suffix are stripped and only the
    differing middle is returned. If nothing differs, returns the last segment.
    This keeps log messages short and focused on the changed fields.
    """

    def _single_diff(x: str, y: str) -> tuple[str, str]:
        x_parts = x.split(".")
        y_parts = y.split(".")
        # common prefix
        i = 0
        while i < len(x_parts) and i < len(y_parts) and x_parts[i] == y_parts[i]:
            i += 1
        # common suffix
        j = 0
        while j < len(x_parts) - i and j < len(y_parts) - i and x_parts[-1 - j] == y_parts[-1 - j]:
            j += 1
        x_mid = x_parts[i : len(x_parts) - j] if i < len(x_parts) - j else [x_parts[-1]]
        y_mid = y_parts[i : len(y_parts) - j] if i < len(y_parts) - j else [y_parts[-1]]
        return ".".join(x_mid), ".".join(y_mid)

    if "," in a or "," in b:
        a_list = [p.strip() for p in a.split(",")]
        b_list = [p.strip() for p in b.split(",")]
        max_len = max(len(a_list), len(b_list))
        a_list += [""] * (max_len - len(a_list))
        b_list += [""] * (max_len - len(b_list))
        a_out = []
        b_out = []
        for ax, bx in zip(a_list, b_list):
            ad, bd = _single_diff(ax, bx)
            a_out.append(ad)
            b_out.append(bd)
        return ",".join(a_out), ",".join(b_out)
    return _single_diff(a, b)


def download_audiocaps_csv():
    """Download AudioCaps train.csv and return the local cache path.

    Downloads from GitHub on first use and caches in a temporary directory.

    Returns:
        str: Path to the cached CSV file.
    """
    import tempfile

    import requests

    url = "https://raw.githubusercontent.com/cdjkim/audiocaps/master/dataset2.0/train.csv"
    # Prefer the documented AR_WORK_SPACE (or the legacy AR_WORKSPACE) for the cache location when set.
    ar_workspace = os.environ.get("AR_WORK_SPACE") or os.environ.get("AR_WORKSPACE")
    if ar_workspace:
        cache_dir = os.path.join(ar_workspace, "audiocaps_cache")
    else:
        cache_dir = os.path.join(tempfile.gettempdir(), "audiocaps_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, "train.csv")

    if os.path.exists(cache_file) and os.path.getsize(cache_file) > 0:
        logger.debug(f"Using cached AudioCaps dataset: {cache_file}")
        return cache_file

    logger.info("Downloading AudioCaps dataset from GitHub...")
    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        if not resp.text or len(resp.text.strip()) == 0:
            raise RuntimeError("Downloaded AudioCaps dataset is empty")
        with open(cache_file, "w", encoding="utf-8") as f:
            f.write(resp.text)
        logger.info(f"AudioCaps dataset cached at: {cache_file}")
    except requests.RequestException as e:
        raise RuntimeError(f"Failed to download AudioCaps from {url}: {e}") from e
    except OSError as e:
        raise RuntimeError(f"Failed to write AudioCaps cache to {cache_file}: {e}") from e

    return cache_file


def compare_versions(v1, v2):
    return version.parse(v1) >= version.parse(v2)


def torch_version_at_least(version_string):
    return compare_versions(torch.__version__, version_string)


TORCH_VERSION_AT_LEAST_2_6_PRE_RELEASE = torch_version_at_least("2.5.99")
TORCH_VERSION_AT_LEAST_2_6 = torch_version_at_least("2.6.0")
TORCH_VERSION_AT_LEAST_2_5 = torch_version_at_least("2.5.0")
TORCH_VERSION_AT_LEAST_2_4 = torch_version_at_least("2.4.0")


class LazyImport:
    """Lazy import python module till use."""

    def __init__(self, module_name):
        """Init LazyImport object.

        Args:
            module_name (string): The name of module imported later
        """
        self.module_name = module_name
        self.module = None

    def __getattr__(self, name):
        """Get the attributes of the module by name."""
        try:
            self.module = importlib.import_module(self.module_name)
            mod = getattr(self.module, name)
        except Exception:
            spec = importlib.util.find_spec(str(self.module_name + "." + name))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        return mod

    def __call__(self, *args, **kwargs):
        """Call the function in that module."""
        function_name = self.module_name.split(".")[-1]
        module_name = self.module_name.split(f".{function_name}")[0]
        self.module = importlib.import_module(module_name)
        function = getattr(self.module, function_name)
        return function(*args, **kwargs)


def _patch_classmethod_kwargs(cls, method_name, **name_map):
    """Wrap a classmethod to rename keyword arguments, preserving the descriptor protocol.

    This patches the method by extracting the underlying function via ``__func__``,
    wrapping it, and re-assigning it as a proper ``classmethod``.  This ensures that
    ``__func__`` remains accessible to downstream code that relies on the standard
    classmethod protocol (e.g. ``compressed_tensors.offload.load.patch_from_pretrained``).

    Args:
        cls: The class whose classmethod should be patched.
        method_name: Name of the classmethod to patch.
        **name_map: ``old_kwarg_name=new_kwarg_name`` pairs.  When the patched method
            is called with *old_kwarg_name*, it is transparently renamed to
            *new_kwarg_name* before forwarding to the original implementation.
    """
    underlying_func = getattr(cls, method_name).__func__

    @wraps(underlying_func)
    def patched(klass, *args, **kwargs):
        for old_name, new_name in name_map.items():
            if old_name in kwargs:
                if new_name in kwargs:
                    raise TypeError(f"Cannot specify both '{old_name}' and '{new_name}'")
                kwargs[new_name] = kwargs.pop(old_name)
        return underlying_func(klass, *args, **kwargs)

    setattr(cls, method_name, classmethod(patched))


def normalize_no_split_modules(no_split_modules):
    if not no_split_modules:
        return []

    def flatten_items(value):
        if isinstance(value, (list, tuple, set)):
            for item in value:
                yield from flatten_items(item)
        else:
            yield value

    flattened = []
    for item in flatten_items(no_split_modules):
        if item is None:
            continue
        flattened.append(item)
    return flattened


def _patch_transpose_for_buffers():
    """Patch Transpose.convert() to skip transposition for buffer tensors.

    transformers 5.2.0 calls model.get_parameter() inside Transpose.convert(),
    but auto_round registers weight_packed/weight_scale as buffers, not Parameters,
    causing AttributeError. This patch returns buffer tensors unchanged.
    """
    try:
        from transformers.core_model_loading import Transpose
    except ImportError:
        return  # Not present in this transformers version

    _original_convert = Transpose.convert

    @wraps(_original_convert)
    def _patched_convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        if not self.check_dims:
            return _original_convert(self, input_dict, source_patterns, target_patterns, **kwargs)

        model = kwargs.get("model")
        full_layer_name = kwargs.get("full_layer_name")

        if model is not None and full_layer_name is not None:
            module_path, _, param_name = full_layer_name.rpartition(".")
            try:
                module_obj = model.get_submodule(module_path) if module_path else model
                buffer_tensor = module_obj.get_buffer(param_name) if hasattr(module_obj, "get_buffer") else None
                if buffer_tensor is not None:
                    # Buffer tensors must not be transposed – return as-is.
                    target_pattern = self.get_target_pattern(input_dict, source_patterns, target_patterns)
                    tensors = next(iter(input_dict.values()))
                    tensor = tensors[0] if isinstance(tensors, list) else tensors
                    return {target_pattern: tensor}
            except Exception as exc:
                logger.debug(
                    "Failed to apply buffer transpose patch for model=%r, full_layer_name=%r, module_path=%r; "
                    "falling back to original Transpose.convert behavior. Error: %s",
                    model,
                    full_layer_name,
                    module_path,
                    exc,
                    exc_info=True,
                )

        return _original_convert(self, input_dict, source_patterns, target_patterns, **kwargs)

    Transpose.convert = _patched_convert


def _patch_tensor_get_dtype_for_prequantized_loading():
    """Add a minimal ``torch.Tensor.get_dtype()`` shim for transformers 5.3.0.

    transformers 5.3.0 added a pre-quantized loading branch in
    ``core_model_loading.convert_and_load_state_dict_in_model()`` that calls
    ``tensor.get_dtype()`` on checkpoint values. During actual weight loading,
    those values are plain ``torch.Tensor`` instances returned by
    ``modeling_utils.load_state_dict()``, which do not implement that method.

    Older transformers versions only disabled dtype casting when a key was
    renamed. The new version additionally inspects non-floating tensors, but it
    does so through a safetensors-slice API that is not available on regular
    tensors. Providing the method here preserves the new intent while restoring
    compatibility for plain tensors.
    """
    if hasattr(torch.Tensor, "get_dtype"):
        return

    from safetensors.torch import _TYPES

    torch_to_safetensors_dtype = {v: k for k, v in _TYPES.items()}

    def _tensor_get_dtype(self):
        return torch_to_safetensors_dtype.get(self.dtype, str(self.dtype).removeprefix("torch.").upper())

    torch.Tensor.get_dtype = _tensor_get_dtype


def _patch_default_rope_init():
    """Restore legacy ``rope_type='default'`` support for older remote-code models.

    Some third-party model implementations still look up ``ROPE_INIT_FUNCTIONS["default"]``
    directly when no explicit rope scaling is configured. Newer transformers releases no
    longer register that key, even though the standard RoPE parameterization is still valid.
    Register a small compatibility shim that computes the original default inverse frequencies.
    """
    try:
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    except ImportError:
        return

    if "default" in ROPE_INIT_FUNCTIONS:
        return

    def _compute_default_rope_parameters(config=None, device=None, seq_len=None, layer_type=None):
        del seq_len  # Unused for the default RoPE type.

        if config is None:
            raise ValueError("config must be provided to compute default RoPE parameters")

        rope_parameters = {}
        if hasattr(config, "standardize_rope_params") and hasattr(config, "rope_parameters"):
            config.standardize_rope_params()
            rope_parameters = config.rope_parameters[layer_type] if layer_type is not None else config.rope_parameters
        elif hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            rope_parameters = config.rope_scaling

        base = rope_parameters.get("rope_theta", getattr(config, "rope_theta", 10000.0))
        partial_rotary_factor = rope_parameters.get(
            "partial_rotary_factor", getattr(config, "partial_rotary_factor", 1.0)
        )
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)
        if dim <= 0:
            raise ValueError(f"Invalid RoPE dimension {dim} for config {config.__class__.__name__}")

        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0

    ROPE_INIT_FUNCTIONS["default"] = _compute_default_rope_parameters


def _patch_rotary_embedding_init_for_legacy_remote_code():
    """Patch transformers weight init to support legacy remote-code RotaryEmbedding modules.

    transformers 5.5+ expects RotaryEmbedding modules using ``rope_type='default'``
    to expose ``compute_default_rope_parameters``. Older remote-code models often do
    not define that helper and instead looked up the default entry in
    ``ROPE_INIT_FUNCTIONS`` directly.
    """
    pre_trained_model = transformers.modeling_utils.PreTrainedModel
    original_init_weights = pre_trained_model._init_weights

    if getattr(original_init_weights, "_auto_round_rotary_default_patch", False):
        return

    @wraps(original_init_weights)
    def _patched_init_weights(self, module):
        try:
            return original_init_weights(self, module)
        except AttributeError as exc:
            if (
                "compute_default_rope_parameters" not in str(exc)
                or "RotaryEmbedding" not in module.__class__.__name__
                or not hasattr(module, "original_inv_freq")
                or not hasattr(module, "inv_freq")
                or getattr(module, "rope_type", None) != "default"
            ):
                raise

            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            buffer_value, _ = ROPE_INIT_FUNCTIONS["default"](module.config)
            with torch.no_grad():
                module.inv_freq.copy_(buffer_value)
                module.original_inv_freq.copy_(buffer_value)

    _patched_init_weights._auto_round_rotary_default_patch = True
    pre_trained_model._init_weights = _patched_init_weights


# TODO: only AutoModelForCausalLM is patched; other Auto* classes are not covered yet
def monkey_patch_transformers():
    transformers_version = getattr(transformers, "__version__", None)
    if transformers_version is None:
        logger.warning("transformers.__version__ is not available; skipping transformers monkey patching.")
        return
    try:
        parsed_version = version.parse(transformers_version)
    except Exception as exc:
        logger.warning(
            "Failed to parse transformers version '%s'; skipping transformers monkey patching. Error: %s",
            transformers_version,
            exc,
        )
        return

    if parsed_version >= version.parse("5.0.0"):
        from transformers.initialization import no_init_weights

        transformers.modeling_utils.no_init_weights = no_init_weights
    if parsed_version >= version.parse("5.2.0"):
        # transformers 5.2.0 added Transpose.convert() which calls get_parameter() on
        # quantized buffer tensors (weight_packed, weight_scale), causing AttributeError.
        _patch_transpose_for_buffers()
    if parsed_version >= version.parse("5.3.0"):
        # transformers 5.3.0 calls tensor.get_dtype() on plain torch.Tensor objects
        # while loading pre-quantized checkpoints.
        _patch_tensor_get_dtype_for_prequantized_loading()
    _patch_auto_round_config_block_group_size()
    _patch_default_rope_init()
    _patch_rotary_embedding_init_for_legacy_remote_code()
    _patch_nvfp4_quantizers()
    _patch_qwen4_exp_qsa_indexer()
    if parsed_version >= version.parse("4.56.0"):
        _patch_classmethod_kwargs(transformers.AutoModelForCausalLM, "from_pretrained", torch_dtype="dtype")
    else:
        _patch_classmethod_kwargs(transformers.AutoModelForCausalLM, "from_pretrained", dtype="torch_dtype")


def _patch_auto_round_config_block_group_size():
    """Accept 2D block group sizes (e.g. FP8_BLOCK ``[128, 128]``) in Transformers' AutoRoundConfig.

    Transformers only validates integer ``group_size`` values, so reloading block-quantized
    checkpoints fails with ``TypeError`` before AutoRound's backend is reached.
    """
    try:
        from transformers.utils.quantization_config import AutoRoundConfig
    except ImportError:
        return

    original_post_init = AutoRoundConfig.post_init
    if getattr(original_post_init, "_auto_round_block_group_size_patch", False):
        return

    def patched_post_init(self):
        group_size = self.group_size
        if not isinstance(group_size, (list, tuple)):
            return original_post_init(self)
        if len(group_size) != 2 or not all(isinstance(v, int) and v > 0 for v in group_size):
            raise ValueError(f"block group_size must contain two positive integers, but got {group_size}")
        self.group_size = -1
        try:
            original_post_init(self)
        finally:
            self.group_size = tuple(group_size)

    patched_post_init._auto_round_block_group_size_patch = True
    AutoRoundConfig.post_init = patched_post_init


def _patch_qwen4_exp_qsa_indexer():
    """Vectorize the Qwen4-Exp / Qwen3.8-Flash-Next QSA indexer.

    The upstream indexer walks every (batch, query) pair in Python and issues a
    handful of tiny kernels per token, so the full-attention blocks of
    Qwen3.8-Flash-Next take minutes each during tuning. See
    ``auto_round/modeling/qwen4_exp_qsa.py`` and intel/auto-round#2323.
    """
    from auto_round.modeling.qwen4_exp_qsa import patch_qwen4_exp_indexer

    if patch_qwen4_exp_indexer():
        logger.debug("Applied vectorized QSA indexer patch for Qwen4-Exp.")


_NVFP4_E5M3_FORMATS = ("nvfp4-e5m3-pack-quantized", "nvfp4-e5m3-gs-pack-quantized")
# Related issues & PR:
# https://github.com/huggingface/transformers/issues/48371
# https://github.com/huggingface/transformers/pull/50245
_NVFP4_OVERRIDE_WARNING = (
    "AutoRound's NVFP4 implementation is used for this model; Transformers' native NVFP4 implementation is bypassed."
)


def _has_activation_quant(ct_config) -> bool:
    groups = getattr(ct_config, "config_groups", None) or {}
    return bool(groups) and all(getattr(group, "input_activations", None) is not None for group in groups.values())


def _patch_nvfp4_quantizers():
    """Route NVFP4 checkpoints through AutoRound qmodules where supported."""
    _patch_nvfp4_compressed_tensors_quantizer()
    _patch_nvfp4_auto_round_quantizer()


def _patch_nvfp4_compressed_tensors_quantizer():
    try:
        from transformers.quantizers.quantizer_compressed_tensors import CompressedTensorsHfQuantizer
    except ImportError:
        return

    original_before = CompressedTensorsHfQuantizer._process_model_before_weight_loading
    if getattr(original_before, "_auto_round_nvfp4_quantizer_patch", False):
        return
    original_after = CompressedTensorsHfQuantizer._process_model_after_weight_loading

    def patched_before(self, model, **kwargs):
        ct_config = getattr(getattr(self, "compressor", None), "quantization_config", None)
        config_format = getattr(ct_config, "format", None)
        # Only W4A4 NVFP4 has an AutoRound backend; NVFP4A16 shares the format name.
        is_standard_nvfp4 = config_format == "nvfp4-pack-quantized" and _has_activation_quant(ct_config)
        if config_format not in _NVFP4_E5M3_FORMATS and not is_standard_nvfp4:
            return original_before(self, model, **kwargs)
        logger.warning_once(_NVFP4_OVERRIDE_WARNING)
        from auto_round.inference.convert_model import convert_hf_model
        from auto_round.utils.device_manager import get_major_device

        model.config.quantization_config = self.compressor.quantization_config
        model, _ = convert_hf_model(model, target_device=get_major_device())
        self.run_compressed = True
        self._auto_round_converted = True
        if hasattr(self.quantization_config, "dequantize"):
            self.quantization_config.dequantize = False
        return model

    def patched_after(self, model, **kwargs):
        if getattr(self, "_auto_round_converted", False):
            return model
        return original_after(self, model, **kwargs)

    patched_before._auto_round_nvfp4_quantizer_patch = True
    CompressedTensorsHfQuantizer._process_model_before_weight_loading = patched_before
    CompressedTensorsHfQuantizer._process_model_after_weight_loading = patched_after

    if hasattr(CompressedTensorsHfQuantizer, "get_load_operations"):
        original_get_load_operations = CompressedTensorsHfQuantizer.get_load_operations

        def patched_get_load_operations(self):
            if getattr(self, "_auto_round_converted", False):
                return {}
            return original_get_load_operations(self)

        CompressedTensorsHfQuantizer.get_load_operations = patched_get_load_operations

    if hasattr(CompressedTensorsHfQuantizer, "get_weight_conversions"):
        original_get_weight_conversions = CompressedTensorsHfQuantizer.get_weight_conversions

        def patched_get_weight_conversions(self):
            if getattr(self, "_auto_round_converted", False):
                return []
            return original_get_weight_conversions(self)

        CompressedTensorsHfQuantizer.get_weight_conversions = patched_get_weight_conversions

    if hasattr(CompressedTensorsHfQuantizer, "update_weight_conversions"):
        original_update_weight_conversions = CompressedTensorsHfQuantizer.update_weight_conversions

        def patched_update_weight_conversions(self, weight_conversions, model):
            if getattr(self, "_auto_round_converted", False):
                return weight_conversions
            return original_update_weight_conversions(self, weight_conversions, model)

        CompressedTensorsHfQuantizer.update_weight_conversions = patched_update_weight_conversions


def _patch_nvfp4_auto_round_quantizer():
    try:
        from transformers.quantizers.quantizer_auto_round import AutoRoundQuantizer
    except ImportError:
        return

    original_auto_round_before = AutoRoundQuantizer._process_model_before_weight_loading
    if getattr(original_auto_round_before, "_auto_round_nvfp4_quantizer_patch", False):
        return

    def patched_auto_round_before(self, model, **kwargs):
        config = self.quantization_config
        is_standard_nvfp4 = (
            getattr(config, "packing_format", None) == "auto_round:llm_compressor"
            and getattr(config, "data_type", None) == "nv_fp"
            and getattr(config, "act_data_type", None) == "nv_fp4_with_static_gs"
        )
        if is_standard_nvfp4:
            from auto_round.inference.convert_model import get_moe_router_names

            logger.warning_once(_NVFP4_OVERRIDE_WARNING)
            model_config = model.config.quantization_config
            extra_config = dict(getattr(model_config, "extra_config", None) or {})
            for name in get_moe_router_names(model):
                extra_config.setdefault(name, {"bits": 16, "act_bits": 16})
            model_config.extra_config = extra_config
        return original_auto_round_before(self, model, **kwargs)

    patched_auto_round_before._auto_round_nvfp4_quantizer_patch = True
    AutoRoundQuantizer._process_model_before_weight_loading = patched_auto_round_before


@lru_cache(None)
def monkey_patch():
    monkey_patch_transformers()


def monkey_patch_model(model) -> None:
    """Apply model-instance-level monkey patches after a model is loaded.

    This is the central place for all instance-level patches (as opposed to the
    class-level patches in ``monkey_patch_transformers``).
    """
    _patch_prepare_inputs_for_generation(model)
    _patch_mimo_attention_forward(model)


def _patch_prepare_inputs_for_generation(model) -> None:
    """Fix positional-arg mismatch in models whose prepare_inputs_for_generation
    passes arguments positionally to GenerationMixin.prepare_inputs_for_generation.

    transformers >= 5.1 inserted ``next_sequence_length`` as the 2nd positional
    parameter in the base ``GenerationMixin.prepare_inputs_for_generation``.
    Some model implementations (e.g. Qwen2.5-Omni / Qwen3-Omni MoE talker)
    still pass ``past_key_values`` etc. positionally, causing a
    "got multiple values for argument 'next_sequence_length'" TypeError.

    This function monkey-patches the affected sub-model to use keyword arguments
    instead, which works with both old and new transformers.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", None)

    if model_type == "qwen2_5_omni":
        _patch_qwen25_omni_talker(model)
    elif model_type == "qwen3_omni_moe":
        _patch_qwen3_omni_moe_talker(model)


def _patch_mimo_attention_forward(model) -> None:
    """Patch MiMo remote-code attention helpers for newer transformers call sites."""
    # Check if this is a MiMo model by class name (remote code models may not have model_type)
    model_class_name = model.__class__.__name__
    logger.debug(f"_patch_mimo_attention_forward called for {model_class_name}")

    if "MiMo" not in model_class_name and "mimo" not in model_class_name.lower():
        logger.debug(f"Skipping patch: not a MiMo model (class name: {model_class_name})")
        return

    try:
        module = importlib.import_module(model.__class__.__module__)
        logger.debug(f"Imported module: {model.__class__.__module__}")
    except ImportError as e:
        logger.warning(f"Could not import module {model.__class__.__module__}: {e}")
        return

    eager_attention_forward = getattr(module, "eager_attention_forward", None)
    logger.debug(f"eager_attention_forward found: {eager_attention_forward is not None}")

    if eager_attention_forward is None:
        logger.debug("Skipping patch: eager_attention_forward not found in module")
        return

    if getattr(eager_attention_forward, "_auto_round_mimo_patch", False):
        logger.debug("Skipping patch: already patched")
        return

    @wraps(eager_attention_forward)
    def _patched_eager_attention_forward(
        module_obj,
        query,
        key,
        value,
        attention_mask,
        scaling,
        dropout=0.0,
        sinks=None,
        **kwargs,
    ):
        del kwargs
        return eager_attention_forward(module_obj, query, key, value, attention_mask, scaling, dropout, sinks)

    _patched_eager_attention_forward._auto_round_mimo_patch = True
    module.eager_attention_forward = _patched_eager_attention_forward
    logger.debug(f"Successfully patched eager_attention_forward in {model.__class__.__module__}")


def _patch_qwen25_omni_talker(model) -> None:
    """Patch Qwen2.5-Omni talker prepare_inputs_for_generation."""
    talker = getattr(model, "talker", None)
    if talker is None:
        return

    import types

    def _fixed_prepare_inputs_for_generation(
        self,
        input_ids,
        input_text_ids=None,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        thinker_reply_part=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        input_audio_features=None,
        audio_feature_attention_mask=None,
        audio_feature_lengths=None,
        use_audio_in_video=None,
        video_second_per_grid=None,
        **kwargs,
    ):
        from transformers.generation.utils import GenerationMixin

        model_inputs = GenerationMixin.prepare_inputs_for_generation(
            self,
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            use_cache=use_cache,
            thinker_reply_part=thinker_reply_part,
            input_text_ids=input_text_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            input_audio_features=input_audio_features,
            audio_feature_attention_mask=audio_feature_attention_mask,
            audio_feature_lengths=audio_feature_lengths,
            use_audio_in_video=use_audio_in_video,
            video_second_per_grid=video_second_per_grid,
            **kwargs,
        )
        model_inputs["position_ids"] = None
        return model_inputs

    talker.prepare_inputs_for_generation = types.MethodType(_fixed_prepare_inputs_for_generation, talker)
    from auto_round.logger import logger

    logger.info("Patched Qwen2.5-Omni talker prepare_inputs_for_generation for transformers compat.")


def _patch_qwen3_omni_moe_talker(model) -> None:
    """Patch Qwen3-Omni MoE talker prepare_inputs_for_generation.

    The talker passes past_key_values, attention_mask, inputs_embeds positionally
    to super().prepare_inputs_for_generation(), colliding with the new
    next_sequence_length parameter in transformers >= 5.1.
    """
    talker = getattr(model, "talker", None)
    if talker is None:
        return

    import types

    _orig_prepare = (
        talker.prepare_inputs_for_generation.__func__
        if hasattr(talker.prepare_inputs_for_generation, "__func__")
        else talker.prepare_inputs_for_generation
    )

    def _fixed_prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        is_first_iteration=False,
        **kwargs,
    ):
        from transformers.generation.utils import GenerationMixin

        hidden_states = kwargs.pop("hidden_states", None)
        inputs = GenerationMixin.prepare_inputs_for_generation(
            self,
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

        # Qwen3-Omni will prepare position ids in forward with deltas
        inputs["position_ids"] = None

        # Reproduce the talker's codec logic for non-first iterations
        if not is_first_iteration and kwargs.get("use_cache", True):
            import torch

            input_ids_last = input_ids[:, -1:]
            generation_step = kwargs.get("generation_step")
            trailing_text_hidden = kwargs.get("trailing_text_hidden")
            tts_pad_embed = kwargs.get("tts_pad_embed")
            last_id_hidden = self.get_input_embeddings()(input_ids_last)

            past_hidden = hidden_states[0][-1][:, -1:].to(last_id_hidden.device)
            predictor_result = self.code_predictor.generate(
                inputs_embeds=torch.cat((past_hidden, last_id_hidden), dim=1),
                max_new_tokens=self.config.num_code_groups - 1,
                do_sample=True,
                top_k=50,
                top_p=0.8,
                output_hidden_states=True,
                return_dict_in_generate=True,
            )
            residual_codes = torch.cat((input_ids_last, predictor_result.sequences.to(input_ids_last.device)), dim=-1)

            mid_residual_hiddens = [hid[0].to(last_id_hidden.device) for hid in predictor_result.hidden_states[1:]]
            last_residual_hidden = self.code_predictor.get_input_embeddings()[-1](
                predictor_result.sequences[..., -1:]
            ).to(last_id_hidden.device)
            codec_hiddens = torch.cat(
                [last_id_hidden] + mid_residual_hiddens + [last_residual_hidden],
                dim=1,
            )
            inputs_embeds_new = codec_hiddens.sum(1, keepdim=True)

            if generation_step < trailing_text_hidden.shape[1]:
                inputs_embeds_new = inputs_embeds_new + trailing_text_hidden[:, generation_step].unsqueeze(1).to(
                    inputs_embeds_new.device
                )
            else:
                inputs_embeds_new = inputs_embeds_new + tts_pad_embed.to(inputs_embeds_new.device)
            inputs["inputs_embeds"] = inputs_embeds_new
            inputs["residual_codes"] = residual_codes

        return inputs

    talker.prepare_inputs_for_generation = types.MethodType(_fixed_prepare_inputs_for_generation, talker)
    from auto_round.logger import logger

    logger.info("Patched Qwen3-Omni MoE talker prepare_inputs_for_generation for transformers compat.")


auto_gptq = LazyImport("auto_gptq")
htcore = LazyImport("habana_frameworks.torch.core")


class SupportedFormats:
    """Live view of public registered formats and GGUF configuration aliases."""

    @staticmethod
    def _names():
        from auto_round.export.registry import public_format_names

        return public_format_names()

    def __contains__(self, key):
        return key in self._names()

    def __str__(self):
        return f"({', '.join(self._names())})"

    def __getitem__(self, key):
        return self._names()[key]


SHARED_CACHE_KEYS = ("position_ids", "cache_position", "position_embeddings", "cu_seqlens")

deepspeed_exists = False
if importlib.util.find_spec("deepspeed"):  # check if deepspeed is installed
    deepspeed_exists = True

SUPPORTED_DTYPES = ("int", "mx_fp", "fp", "nv_fp", "mx_int")
SUPPORTED_FORMATS = SupportedFormats()
SUPPORTED_LAYER_TYPES = (torch.nn.Linear, transformers.pytorch_utils.Conv1D)
# Changed to str as it relies on triton or others lib to load this
INNER_SUPPORTED_LAYER_TYPES = ("FP8Linear", "CompressedLinear")
# transformers.integrations.finegrained_fp8.FP8Linear
if deepspeed_exists:
    from deepspeed.module_inject import LinearAllreduce, LinearLayer

    SUPPORTED_LAYER_TYPES = SUPPORTED_LAYER_TYPES + (LinearLayer, LinearAllreduce)

VISION_MM_KEYS = (
    "vision",
    "visual",
    "image",
    "img",
)
AUDIO_MM_KEYS = (
    "audio",
    "speech",
    "wav",
    "waveform",
)
MM_MODULE_KEYS = [
    "multi_modal_projector",
    "vision_tower",
    "multimodal_projector",
    "thinker",
    "talker",
    "token2wav",
    "code2wav",
    "code_predictor",
    "vqmodel",
    "vision_model",
    "audio_tower",
    "audio_model",
    "vision_encoder",
    "vision_language_adapter",
    "patch_merger",
    "pre_mm_projector_norm",
    "image_newline",
    "model.connector",
    "audio",
    *VISION_MM_KEYS,
]
MM_KEYS = [*MM_MODULE_KEYS, "speech", "wav", "waveform"]


def contain_any_mm_keys(name: str) -> bool:
    for key in MM_MODULE_KEYS:
        if key in name:
            return True
    return False


def is_debug_mode():
    """Checks if the Python interpreter is running in debug mode.

    Returns:
        bool: True if debugging is enabled, False otherwise.
    """
    return sys.gettrace() is not None or sys.flags.debug == 1


def is_local_path(path):
    """Checks if a given path exists locally.

    Args:
        path (str): The path to check.

    Returns:
        bool: True if the path exists locally, False otherwise.
    """
    format_list = (
        "json",
        "txt",
    )
    flag = None
    for x in format_list:
        flag = True if x in path else flag
    return flag and os.path.exists(path)


def get_library_version(library_name):
    from packaging.version import Version

    python_version = Version(sys.version.split()[0])
    if python_version < Version("3.8"):
        import warnings

        warnings.filterwarnings("ignore", category=DeprecationWarning)
        import pkg_resources  # pylint: disable=E0401

        try:
            version = pkg_resources.get_distribution(library_name).version
            return version
        except pkg_resources.DistributionNotFound:
            return f"{library_name} is not installed"
    else:
        import importlib.metadata  # pylint: disable=E0401

        try:
            version = importlib.metadata.version(library_name)
            return version
        except importlib.metadata.PackageNotFoundError:
            return f"{library_name} is not installed"


def str2bool(v):
    import argparse

    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def flatten_list(nested_list):
    flattened = []
    for item in nested_list:
        if isinstance(item, (list, tuple)):
            flattened.extend(flatten_list(item))
        else:
            flattened.append(item)
    return flattened


def json_serialize(obj: Any):
    """Convert non-JSON-serializable objects into JSON-friendly formats."""
    if isinstance(obj, torch.dtype):
        return str(obj).split(".")[-1]  # e.g., torch.float16 -> "float16"
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def get_reciprocal(tensor):
    """
    Memory-frugal reciprocal:
    - Uses torch.where to avoid boolean indexing (aten.nonzero),
      which is not supported by torch.compile inductor backend.
    """
    eps = 1e-5 if tensor.dtype == torch.float16 else 1e-30

    # Create mask for very small elements
    safe = tensor.abs() >= eps

    # Use torch.where to avoid graph breaks under torch.compile
    # Replace near-zero values with 1.0 before dividing to avoid inf,
    # then mask the result. Both branches are evaluated by torch.where,
    # so the dummy 1.0 prevents division-by-zero in the unsafe branch.
    safe_tensor = torch.where(safe, tensor, torch.ones_like(tensor))
    recip = torch.where(safe, 1.0 / safe_tensor, torch.zeros_like(tensor))

    return recip


@dataclass
class GlobalState:
    replaced_module_count = 0


global_state = GlobalState()


@lru_cache(None)
def is_transformers_version_greater_or_equal_5_4_0():
    import transformers
    from packaging import version

    return version.parse(transformers.__version__) >= version.parse("5.4.0")


@lru_cache(None)
def is_transformers_version_greater_or_equal_5():
    import transformers
    from packaging import version

    return version.parse(transformers.__version__) >= version.parse("5.0.0")


# TODO: (yiliu30) refine version check logic
@lru_cache(None)
def is_transformers_version_greater_or_equal_4():
    import transformers
    from packaging import version

    return version.parse(transformers.__version__) >= version.parse("4.0.0")


import json


def parse_layer_config_arg(s: str) -> dict:
    def strip_matching_quotes(token: str) -> str:
        token = token.strip().replace("“", '"').replace("”", '"')
        if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
            return token[1:-1]
        return token

    def normalize_scalar(value):
        if not isinstance(value, str):
            return value

        value = strip_matching_quotes(value)
        if value.lstrip("-").isdigit():
            return int(value)
        try:
            return float(value)
        except ValueError:
            pass

        lower_value = value.lower()
        if lower_value == "true":
            return True
        if lower_value == "false":
            return False
        if lower_value in ("null", "none"):
            return None
        return value

    def normalize_tree(value):
        if isinstance(value, dict):
            return {normalize_scalar(k): normalize_tree(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize_tree(item) for item in value]
        return normalize_scalar(value)

    def escape_invalid_json_backslashes(text: str) -> str:
        escaped = []
        in_string = False
        index = 0

        while index < len(text):
            ch = text[index]
            if not in_string:
                if ch == '"':
                    in_string = True
                escaped.append(ch)
                index += 1
                continue

            if ch == "\\":
                next_ch = text[index + 1] if index + 1 < len(text) else ""
                if next_ch not in {'"', "\\", "/", "b", "f", "n", "r", "t", "u"}:
                    escaped.append("\\\\")
                    index += 1
                    continue

            if ch == '"':
                in_string = False
            escaped.append(ch)
            index += 1

        return "".join(escaped)

    s = strip_matching_quotes(s)

    # 1. Prefer strict JSON.
    try:
        return normalize_tree(json.loads(s))
    except Exception:
        pass

    # 2. Repair shell-friendly regex strings like "\d" into valid JSON escapes.
    try:
        return normalize_tree(json.loads(escape_invalid_json_backslashes(s)))
    except Exception:
        pass

    # 3. Fallback parser for CLI-friendly dict syntax.
    tokens = re.findall(r"[{}:,]|[^\s{}:,]+", s)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def consume(expected=None):
        nonlocal pos
        tok = peek()
        if tok is None:
            raise ValueError("Unexpected end of input")
        if expected and tok != expected:
            raise ValueError(f"Expected '{expected}', got '{tok}'")
        pos += 1
        return tok

    def parse_value():
        tok = peek()
        if tok == "{":
            return parse_dict()

        consume()
        return normalize_scalar(tok)

    def parse_dict():
        consume("{")
        result = {}

        while True:
            tok = peek()
            if tok == "}":
                consume("}")
                break

            key = normalize_scalar(consume())
            consume(":")
            value = parse_value()
            result[key] = value

            if peek() == ",":
                consume(",")

        return result

    result = parse_dict()
    if not isinstance(result, dict):
        raise ValueError("--layer_config must parse to a dictionary")
    return result


def compress_layer_names(names: list) -> str:
    """Compress numbered layer names, e.g. layer.0, layer.1, layer.2 → layer.[0-2].

    Runs the compression pass repeatedly until stable so that multi-level
    numbering is fully reduced.  For example::

        layers.0.experts.[0-255].down_proj
        layers.10.experts.[0-255].down_proj
        →  layers.[0,10].experts.[0-255].down_proj
    """
    import re as _re
    from collections import defaultdict

    def _compress_once(name_list: list) -> list:
        groups: dict = defaultdict(list)
        singles: list = []
        for name in name_list:
            m = _re.match(r"^(.*\.)?(\d+)(\..+)?$", name)
            if m:
                prefix = m.group(1) or ""
                num = int(m.group(2))
                suffix = m.group(3) or ""
                groups[(prefix, suffix)].append(num)
            else:
                singles.append(name)
        parts: list = []
        for (prefix, suffix), nums in groups.items():
            nums_sorted = sorted(set(nums))
            if len(nums_sorted) == 1:
                parts.append(f"{prefix}{nums_sorted[0]}{suffix}")
            else:
                # Build comma-separated contiguous ranges, e.g. [0,2-3,5]
                ranges = []
                start = prev = nums_sorted[0]
                for n in nums_sorted[1:]:
                    if n == prev + 1:
                        prev = n
                        continue
                    # Close the current range
                    if start == prev:
                        ranges.append(str(start))
                    else:
                        ranges.append(f"{start}-{prev}")
                    start = prev = n
                # Close the final range
                if start == prev:
                    ranges.append(str(start))
                else:
                    ranges.append(f"{start}-{prev}")
                range_str = ",".join(ranges)
                parts.append(f"{prefix}[{range_str}]{suffix}")
        parts.extend(singles)
        return parts

    current = list(names)
    while True:
        compressed = _compress_once(current)
        # Stop when no further merging occurred
        if len(compressed) >= len(current):
            break
        current = compressed

    current.sort()
    return ", ".join(current)


def infer_bits_by_data_type(data_type: str):
    """Infer bits by data_type

    Args:
        data_type (str): data_type

    Returns:
        int: bits inferred by data_type, None means cannot infer correct bits by data_type
    """
    from auto_round.utils import SUPPORTED_DTYPES

    if data_type is None:
        return 16
    for supported_dtype in SUPPORTED_DTYPES:
        if data_type.startswith(supported_dtype) and len(data_type) > len(supported_dtype):
            ##first check the following two bits
            suc_2str = data_type[len(supported_dtype) : len(supported_dtype) + 2]
            if str.isdigit(suc_2str):
                return int(suc_2str)
            if str.isdigit(data_type[len(supported_dtype)]):
                return int(data_type[len(supported_dtype)])
    return None


def get_checkpoint_conversion_mapping(model):
    """Get the checkpoint conversion mapping for a given model, if it exists."""
    checkpoint_conversion_mapping = {}

    # transformers <= 5.3.0 use _checkpoint_conversion_mapping
    checkpoint_conversion_mapping.update(getattr(model, "_checkpoint_conversion_mapping", {}))

    # transformers > 5.3.0 use get_checkpoint_conversion_mapping
    if hasattr(transformers, "conversion_mapping") and (
        hasattr(model, "config") and hasattr(model.config, "model_type")
    ):
        from transformers.conversion_mapping import (
            get_checkpoint_conversion_mapping as transformers_get_checkpoint_conversion_mapping,
        )

        conversion_mappings = transformers_get_checkpoint_conversion_mapping(model.config.model_type)

        # For composite models (e.g. VLMs) loaded as text sub-models via AutoModelForCausalLM,
        # the composite model_type may not have a mapping, but the text sub-model type does.
        if conversion_mappings is None:
            text_config = getattr(getattr(model, "config", None), "text_config", None)
            text_model_type = getattr(text_config, "model_type", None)
            if text_model_type:
                conversion_mappings = transformers_get_checkpoint_conversion_mapping(text_model_type)

        if conversion_mappings is not None:
            for conversion_mapping in conversion_mappings:
                for source_pattern in conversion_mapping.source_patterns:
                    checkpoint_conversion_mapping[source_pattern] = conversion_mapping.target_patterns
    return checkpoint_conversion_mapping


def get_reverse_checkpoint_conversion_mapping(model):
    """Get the reverse checkpoint conversion mapping for a given model, if it exists."""
    reverse_checkpoint_conversion_mapping = {
        v: k for k, v in getattr(model, "_checkpoint_conversion_mapping", {}).items()
    }

    weight_conversions = getattr(model, "_weight_conversions", None)

    # Models built from config (e.g. AutoRound's meta / disk-stream skeleton in
    # ``build_meta_model`` via ``model_cls(config)``) are NOT created through
    # ``from_pretrained``, so transformers never attaches ``_weight_conversions``.
    # Without it the per-family renames registered centrally in
    # ``transformers/conversion_mapping.py`` (transformers >= 5.x) are lost, and
    # module-side names such as ``attn_hc.base`` / ``self_attn.forget_gate.*``
    # (glm5_next, deepseek_v4, ...) get written to the checkpoint verbatim instead
    # of their original ``hc_attn_base`` / ``self_attn.*`` names, breaking reload
    # (e.g. vLLM ``KeyError: 'layers.0.attn_hc.base'``). Fall back to the central
    # registry and reverse those entries ourselves in that case.
    if not weight_conversions and hasattr(transformers, "conversion_mapping"):
        try:
            from transformers.conversion_mapping import (
                get_checkpoint_conversion_mapping as transformers_get_checkpoint_conversion_mapping,
            )
        except ImportError:  # pragma: no cover - transformers < 5
            transformers_get_checkpoint_conversion_mapping = None

        config = getattr(model, "config", None)
        if transformers_get_checkpoint_conversion_mapping is not None and config is not None:
            # Include the text sub-model type for composite models (e.g. VLMs), where
            # the MoE / hyper-connection renames are registered on the text config.
            model_types = []
            for candidate in (
                getattr(config, "model_type", None),
                getattr(getattr(config, "text_config", None), "model_type", None),
            ):
                if candidate and candidate not in model_types:
                    model_types.append(candidate)

            weight_conversions = []
            seen = set()
            for model_type in model_types:
                mapping = transformers_get_checkpoint_conversion_mapping(model_type)
                if not mapping:
                    continue
                for entry in mapping:
                    sig = (tuple(entry.source_patterns), tuple(entry.target_patterns))
                    if sig in seen:
                        continue
                    seen.add(sig)
                    weight_conversions.append(entry)

    # ``PrefixChange`` transforms (e.g. ``qwen3_5_text``'s
    # ``PrefixChange(prefix_to_remove="language_model", model_prefix="model")``)
    # rely on a ``^`` anchor plus a negative look-ahead to add/remove a full
    # prefix exactly once. The flattened regex applier
    # (:func:`revert_checkpoint_conversion_mapping`) strips that ``^`` anchor, so
    # the reverse ``^model\.(?:(?!language_model\.))(.+)$`` -> ``model.language_model.\1``
    # no longer anchors at the start and instead matches the ``model.`` embedded
    # inside ``language_model.``, doubling the prefix
    # (``model.language_model.language_model.layers.*``) and bloating the export.
    # These prefix changes are handled safely by the scope-aware
    # :func:`get_reverse_weight_transforms` path, so drop them here.
    try:
        from transformers.core_model_loading import PrefixChange
    except Exception:  # pragma: no cover - transformers < 5 has no such primitive
        PrefixChange = None

    if weight_conversions:
        for weight_conversion in weight_conversions:
            if PrefixChange is not None and isinstance(weight_conversion, PrefixChange):
                continue
            try:
                reverse_conversion_mapping = weight_conversion.reverse_transform()
            except Exception:  # pragma: no cover - not every transform is reversible (e.g. quantized converters)
                continue
            if PrefixChange is not None and isinstance(reverse_conversion_mapping, PrefixChange):
                continue
            for source_pattern in reverse_conversion_mapping.source_patterns:
                reverse_checkpoint_conversion_mapping[source_pattern] = reverse_conversion_mapping.target_patterns

    return reverse_checkpoint_conversion_mapping


def get_reverse_weight_transforms(model):
    """Build transformers' scope-aware reverse weight transforms for ``model``.

    Returns a ``(renamings, converters)`` tuple of reversed ``WeightTransform``
    objects, or ``None`` when transforms are unavailable (transformers too old,
    or nothing to revert).

    This mirrors ``transformers.core_model_loading.revert_weight_conversion`` so
    AutoRound reverts parameter names exactly the way transformers itself does
    when saving, honouring each transform's ``scope_prefix`` / ``base_model_prefix``
    and ``^`` anchors. Two sources are used, in order:

    * ``model._weight_conversions`` -- attached only to ``from_pretrained`` models;
      the exact, already-scoped transforms that were used at load time.
    * ``get_model_conversion_mapping(model, add_legacy=False)`` -- for models built
      ``from_config`` (e.g. AutoRound's meta / disk-stream skeleton), rebuilt from
      the model's real module tree so every transform is correctly scoped. As
      transformers does in this case, ``PrefixChange`` transforms are dropped:
      because the model was not loaded from a checkpoint we cannot know whether a
      prefix was present, and re-adding it corrupts keys -- doubling
      ``language_model`` (``model.language_model.language_model.layers.*``) or
      nesting the sibling vision tower (``model.language_model.visual.*``).

    The flattened ``{source: target}`` regex path in
    :func:`revert_checkpoint_conversion_mapping`, by contrast, drops both the
    ``^`` anchor and the per-sub-model scope, which is precisely what triggers the
    prefix-doubling / vision-nesting corruption above.
    """
    try:
        from transformers.core_model_loading import PrefixChange, WeightConverter, WeightRenaming
    except Exception:  # pragma: no cover - transformers < 5 has no such primitives
        return None

    weight_conversions = getattr(model, "_weight_conversions", None)

    if not weight_conversions:
        # Model not created via ``from_pretrained`` -> rebuild scoped transforms
        # from the real module tree and drop ``PrefixChange`` (see docstring).
        try:
            from transformers.conversion_mapping import get_model_conversion_mapping

            weight_conversions = get_model_conversion_mapping(model, add_legacy=False)
        except Exception:  # pragma: no cover - no module tree / older transformers
            return None
        weight_conversions = [c for c in weight_conversions if not isinstance(c, PrefixChange)]

    if not weight_conversions:
        return None

    try:
        # Mirror transformers.core_model_loading.revert_weight_conversion: reverse
        # the conversion order first, then reverse each individual transform.
        reversed_conversions = [conversion.reverse_transform() for conversion in list(weight_conversions)[::-1]]
    except Exception:  # pragma: no cover - not every transform is reversible
        return None

    renamings = [entry for entry in reversed_conversions if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in reversed_conversions if isinstance(entry, WeightConverter)]
    if not renamings and not converters:
        return None
    return renamings, converters


def revert_name_with_weight_transforms(name: str, transforms) -> str:
    """Revert ``name`` to its original checkpoint form using scope-aware transforms.

    ``transforms`` is the ``(renamings, converters)`` tuple returned by
    :func:`get_reverse_weight_transforms`. Applies transformers'
    ``rename_source_key`` (reverse mode) so the reverse honours each transform's
    ``scope_prefix`` / ``base_model_prefix`` and ``^`` anchors, avoiding the
    prefix-leak / double-prefix corruption of the flattened regex fallback. On
    any failure it returns ``name`` unchanged so saving never crashes.
    """
    if "," in name:
        return ",".join(revert_name_with_weight_transforms(part, transforms) for part in name.split(","))

    renamings, converters = transforms
    try:
        from transformers.core_model_loading import rename_source_key

        renamed_key, _ = rename_source_key(name, renamings, converters, reverse=True)
        if renamed_key != name:
            norm_orig = _normalize_tensor_name_for_warning(name, numeric_replacement="[idx]")
            norm_new = _normalize_tensor_name_for_warning(renamed_key, numeric_replacement="[idx]")
            a_diff, b_diff = _compact_name_diffs(norm_orig, norm_new)
            logger.warning_once(
                "Transformers checkpoint->model renaming detected: '%s' -> '%s'. Using reverted checkpoint name.",
                a_diff,
                b_diff,
            )
        return renamed_key
    except Exception:  # pragma: no cover - defensive: never break saving on rename
        return name


def revert_checkpoint_conversion_mapping(name: str, key_mapping: dict[str, str]) -> str:
    original_name = name
    if "," in name:
        # handle comma-separated lists by mapping each part independently
        reverted = ",".join(revert_checkpoint_conversion_mapping(part, key_mapping) for part in name.split(","))
        if reverted != original_name:
            norm_orig = _normalize_tensor_name_for_warning(original_name, numeric_replacement="[idx]")
            norm_rev = _normalize_tensor_name_for_warning(reverted, numeric_replacement="[idx]")
            a_diff, b_diff = _compact_name_diffs(norm_orig, norm_rev)
            logger.warning_once(
                "Transformers checkpoint->model flattened conversion detected: '%s' -> '%s'.",
                a_diff,
                b_diff,
            )
        return reverted

    for source_pattern, target_patterns in key_mapping.items():
        if isinstance(target_patterns, str):
            target_patterns = [target_patterns]
        for target_pattern in target_patterns:
            source_pattern = source_pattern.lstrip("^")  # strip off un-needed chars and patterns
            # Skip stripping the capture group if the target backreferences it,
            # otherwise re.subn raises "invalid group reference".
            if not re.search(r"\\g?<?\d+>?", target_pattern):
                # A capture group that matches a numeric index (e.g.
                # ``ngram_embedding.shard_(\d+).weight``) must NOT be stripped:
                # dropping it and applying the rule would rewrite every
                # ``shard_0, shard_1, ... shard_N`` onto the *same* reverted name,
                # silently collapsing hundreds of distinct tensors into one (all
                # but the first are then dropped by the saver's dedup guard).
                # Such a rule cannot be expressed without a backreference, so skip
                # it entirely and keep the original (indexed) name intact.
                if re.search(r"\([^)]*(?:\\d|\[0-9\])[^)]*\)", source_pattern):
                    continue
                source_pattern = re.sub(r"\(.*\)", "", source_pattern)

            # Weight-conversion reverse mappings may expose bare tensor names
            # such as "weight" -> ".weight_packed". Treat those as terminal
            # tensor suffixes so they do not rewrite already-quantized names
            # like ".weight_packed" into malformed keys such as
            # "..weight_packed_packed".
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", source_pattern) and target_pattern.startswith("."):
                match_pattern = rf"\.{re.escape(source_pattern)}$"
            else:
                match_pattern = source_pattern

            name, n_replace = re.subn(match_pattern, target_pattern, name)
            # Early exit of the loop
            if n_replace > 0:
                if name != original_name:
                    norm_orig = _normalize_tensor_name_for_warning(original_name, numeric_replacement="[idx]")
                    norm_new = _normalize_tensor_name_for_warning(name, numeric_replacement="[idx]")
                    a_diff, b_diff = _compact_name_diffs(norm_orig, norm_new)
                    logger.warning_once(
                        "Transformers checkpoint->model flattened conversion detected [Recover]: '%s' -> '%s'.",
                        a_diff,
                        b_diff,
                    )
                return name
    return name


def preserve_original_visual_block_name(original_name: str | None, reverted_name: str) -> str:
    """Keep composite multimodal block prefixes stable in serialized quant configs.

    Some multimodal models expose block names under the composite model path
    (for example ``model.visual.*`` or ``model.language_model.*``) during
    quantization, but checkpoint conversion rules can rewrite those config-only
    block prefixes to text-submodel paths such as ``visual.*`` or
    ``model.layers``. The direct multimodal loaders expect the composite path to
    remain intact in ``block_name_to_quantize``.
    """
    if not (isinstance(original_name, str) and isinstance(reverted_name, str)):
        return reverted_name

    original_parts = [part.strip() for part in original_name.split(",")]
    reverted_parts = [part.strip() for part in reverted_name.split(",")]
    if len(original_parts) != len(reverted_parts):
        return reverted_name

    preserved_parts = []
    for original_part, reverted_part in zip(original_parts, reverted_parts):
        if original_part.startswith("model.visual.") and reverted_part == original_part[len("model.") :]:
            preserved_parts.append(original_part)
        elif original_part.startswith("model.language_model.") and reverted_part.startswith("model.layers"):
            preserved_parts.append(original_part)
            preserved_parts.append(reverted_part)
        elif original_part.startswith("thinker.model.language_model.") and reverted_part.startswith(
            "thinker.model.layers"
        ):
            # Qwen-Omni checkpoints use ``thinker.model.layers`` while newer
            # Transformers exposes them as ``thinker.model.language_model.layers``.
            # Keep both so runtimes can match either layout.
            preserved_parts.append(original_part)
            preserved_parts.append(reverted_part)
        elif original_part.startswith("thinker.model.") and reverted_part == original_part.replace(
            "thinker.model.", "thinker.", 1
        ):
            # Vision/audio towers move between ``thinker.<tower>`` and
            # ``thinker.model.<tower>`` across Transformers releases.
            preserved_parts.append(original_part)
            preserved_parts.append(reverted_part)
        else:
            preserved_parts.append(reverted_part)

    deduped_parts = []
    for preserved_part in preserved_parts:
        if preserved_part not in deduped_parts:
            deduped_parts.append(preserved_part)

    return ",".join(deduped_parts)


def apply_checkpoint_conversion_mapping(name: str, key_mapping: dict[str, str]) -> str:
    for source_pattern, target_patterns in key_mapping.items():
        if isinstance(target_patterns, str):
            target_patterns = [target_patterns]
        for target_pattern in target_patterns:
            name, n_replace = re.subn(source_pattern, target_pattern, name)
            if n_replace > 0:
                break
    return name


def expand_layer_config_for_weight_renames(
    layer_config: dict | None,
    *,
    model=None,
    model_type: str | None = None,
    to_model_names: bool,
) -> dict:
    """Add layer-config aliases across Transformers checkpoint renames.

    Existing keys always win over generated aliases. Regular model workflows
    use ``to_model_names=True`` because matching happens against
    ``model.named_modules()``; model-free workflows use checkpoint-side names
    from the source shards and therefore set it to ``False``.
    """
    expanded = copy.deepcopy(layer_config) if layer_config else {}
    if not expanded:
        return expanded

    if model is None:
        model = SimpleNamespace(config=SimpleNamespace(model_type=model_type))

    if to_model_names and getattr(getattr(model, "config", None), "model_type", None) == "deepseek_v4":
        from auto_round.modeling.deepseek_v4 import expand_layer_config

        return expand_layer_config(expanded)

    if to_model_names:
        # get_reverse_checkpoint_conversion_mapping is intended.
        # get_checkpoint_conversion_mapping cannot handle all cases correctly.
        reverse_mapping = get_reverse_checkpoint_conversion_mapping(model)
        key_mapping = {}
        for source_pattern, target_patterns in reversed(list(reverse_mapping.items())):
            if isinstance(target_patterns, str):
                target_patterns = [target_patterns]
            for target_pattern in target_patterns:
                key_mapping.setdefault(target_pattern, []).append(source_pattern)
        convert_name = lambda name: apply_checkpoint_conversion_mapping(name, key_mapping)
    else:
        key_mapping = get_reverse_checkpoint_conversion_mapping(model)
        convert_name = lambda name: revert_checkpoint_conversion_mapping(name, key_mapping)

    if not key_mapping:
        return expanded

    for name, config in list(expanded.items()):
        converted_name = convert_name(name)
        if converted_name != name:
            expanded.setdefault(converted_name, copy.deepcopy(config))
    return expanded
