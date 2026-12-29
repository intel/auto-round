# Copyright (c) 2024 Intel Corporation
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

import functools
import math
from collections.abc import Callable
from functools import lru_cache
from math import ceil
from typing import Any

import torch
from torch.nn import Linear, Module

from auto_round import envs
from auto_round.data_type.register import QUANT_FUNC_WITH_DTYPE
from auto_round.schemes import needs_nvfp_global_scale
from auto_round.utils import check_to_quantized, logger


def calculate_fp8_e4m3_scale(amax: torch.Tensor) -> torch.Tensor:
    """Calculate the FP8 E4M3 scale using the vLLM-compatible lower bound."""
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    return torch.clamp(amax.to(torch.float32) / fp8_max, min=float(1.0 / (fp8_max * 512.0)))


def reshape_pad_tensor_by_group_size(data: torch.Tensor, group_size: int | list, val: float = 0.0):
    """Reshapes and pads the tensor to ensure that it can be quantized in groups of `group_size`.

    This function adjusts the
    input tensor's shape so that its last dimension is a multiple
    of the specified `group_size`. If padding is required, it adds padding to the tensor
    to achieve this. If the tensor's last dimension is already divisible by `group_size`,
    no padding is applied.

    Args:
        data (torch.Tensor): The input tensor to be reshaped and padded.
        group_size (int or tuple): The size of the groups that the tensor should be reshaped into.

    Returns:
        torch.Tensor: The reshaped and padded tensor, if necessary.
        tuple: The original shape of the input tensor.
        int: The padding length applied to the tensor. Returns 0 if no padding is applied.
    """
    orig_shape = data.shape
    pad_len = 0
    if isinstance(group_size, tuple):
        assert len(group_size) == 2, f"Only support 2D group_size, but get {len(group_size)}"
        M, N = group_size
        pad_len_m = ceil(orig_shape[0] / M) * M - orig_shape[0]
        pad_len_n = ceil(orig_shape[1] / N) * N - orig_shape[1]
        data_new = torch.nn.functional.pad(data, (0, pad_len_n, 0, pad_len_m))
        data_new = data_new.view(data_new.shape[0] // M, M, data_new.shape[1] // N, N).permute(0, 2, 1, 3)
        return data_new, orig_shape, (pad_len_m, pad_len_n)
    if group_size == 0:
        data = data.reshape(1, -1)
        return data, orig_shape, pad_len
    if len(data.shape) > 2:
        data = data.reshape(-1, orig_shape[-1])
    if group_size == -1 or data.shape[1] < group_size:
        return data, orig_shape, pad_len
    elif data.shape[1] % group_size == 0:
        data = data.reshape(-1, group_size)
        return data, orig_shape, pad_len
    else:
        pad_len = ceil(data.shape[1] / group_size) * group_size - data.shape[1]
        data_new = torch.nn.functional.pad(data, (0, pad_len), value=val)
        data_new = data_new.reshape(-1, group_size)
        return data_new, orig_shape, pad_len


def revert_tensor_by_pad(data: torch.Tensor, orig_shape: tuple, pad_len: int | list):
    """Reverts the tensor to its original shape by removing padding.

    This function removes the padding added during reshaping and returns the tensor to
    its original shape.

    Args:
        data (torch.Tensor): The reshaped and possibly padded tensor.
        orig_shape (tuple): The original shape of the tensor before reshaping.
        pad_len (int or tuple): The length of the padding to be removed.

    Returns:
        torch.Tensor: The tensor restored to its original shape.
    """
    if isinstance(pad_len, tuple):
        assert len(pad_len) == 2, f"Only support 2D group_size, but get {len(pad_len)}"
        data = data.permute(0, 2, 1, 3).reshape(orig_shape[0] + pad_len[0], orig_shape[1] + pad_len[1])
        return data[: data.shape[0] - pad_len[0], : data.shape[1] - pad_len[1]]
    if pad_len == 0:
        return data.reshape(orig_shape)
    else:
        if len(orig_shape) > 2:
            tmp_shape = torch.prod(torch.tensor(orig_shape[:-1])).item()
        else:
            tmp_shape = orig_shape[0]
        data_new = data.reshape(tmp_shape, -1)
        data_new = data_new[:, :-pad_len]
        data_new = data_new.reshape(orig_shape)
        return data_new


def get_quant_func(
    dtype: str, bits: int, sym: bool, disable_opt_rtn=False, group_size=None, iters=200, enable_neuqi=False
) -> tuple[callable, str]:
    """Retrieve the quantization function based on data type, bit width, and symmetry.

    This function returns the appropriate quantization function from the QUANT_FUNC_WITH_DTYPE
    dictionary based on the provided data type (`dtype`), bit width (`bits`), and whether
    the quantization is symmetric (`sym`). If the function does not exist, raise ValueError.

    Args:
        dtype (str): The data type for the quantization (e.g., 'int', 'mxfp4').
        bits (int): The bit width for the quantization (e.g., 2,4,8).
        sym (bool): A flag indicating whether the quantization is symmetric (True) or asymmetric (False).
        disable_opt_rtn(bool): whether to disable optimized rtn.
        group_size (tuple): The block size for weight quantization (e.g., (128, 128)).
        enable_neuqi (bool): Opt into the NeUQI grid search (arXiv 2505.17595).
            For ``sym=False`` the joint (scale, zero-point) search replaces the
            plain min/max initialization on the optimized path; for ``sym=True``
            the two-stage symmetric scale search
            (``opt_rtn_int_sym_neuqi``) replaces the uniform ``search_scales``
            grid. ``False`` (default) keeps the incumbent behavior byte-identical.

    Returns:
        function: The quantization function corresponding to the specified parameters.
        str
    """

    def pad_sym(data_type):
        if sym:
            data_sym = data_type + "_sym"
        else:
            data_sym = data_type + "_asym"
        return data_sym

    def pad_bits(data_type):
        return data_type + str(bits)

    if not disable_opt_rtn and iters == 0:
        rtn_data_type = "opt_rtn_" + dtype
        data_types = [rtn_data_type, pad_bits(rtn_data_type), pad_sym(rtn_data_type), pad_sym(pad_bits(rtn_data_type))]
        if not enable_neuqi and not sym:
            # the joint NeUQI search is opt-in: without it the asymmetric
            # optimized path has no search (the integer zero point breaks the
            # scale-only grid) and resolves to the plain min/max function
            data_types = [dt for dt in data_types if not dt.endswith("_asym") and not dt.endswith(f"_asym{bits}")]
        if sym and enable_neuqi:
            # two-stage symmetric scale search (NeUQI grid machinery, zero point
            # fixed at 0) -- preferred over the uniform search_scales grid
            data_types = [f"{rtn_data_type}_sym_neuqi"] + data_types
        for data_type in data_types:
            from auto_round.data_type import QUANT_FUNC_WITH_DTYPE

            if data_type in QUANT_FUNC_WITH_DTYPE:
                return QUANT_FUNC_WITH_DTYPE[data_type], data_type
    if iters == 0:
        rtn_data_type = "rtn_" + dtype
        data_types = [rtn_data_type, pad_bits(rtn_data_type), pad_sym(rtn_data_type), pad_sym(pad_bits(rtn_data_type))]
        for data_type in data_types:
            from auto_round.data_type import QUANT_FUNC_WITH_DTYPE

            if data_type in QUANT_FUNC_WITH_DTYPE:
                return QUANT_FUNC_WITH_DTYPE[data_type], data_type

    if group_size is not None and isinstance(group_size, tuple):
        block_data_type = "block_" + dtype
        data_types = [
            block_data_type,
            pad_bits(block_data_type),
            pad_sym(block_data_type),
            pad_sym(pad_bits(block_data_type)),
        ]

        from auto_round.data_type import QUANT_FUNC_WITH_DTYPE

        for data_type in data_types:
            if data_type in QUANT_FUNC_WITH_DTYPE:
                return QUANT_FUNC_WITH_DTYPE[data_type], data_type

    data_types = [dtype, pad_bits(dtype), pad_sym(dtype), pad_sym(pad_bits(dtype))]
    for data_type in data_types:
        from auto_round.data_type import QUANT_FUNC_WITH_DTYPE

        if data_type in QUANT_FUNC_WITH_DTYPE:
            return QUANT_FUNC_WITH_DTYPE[data_type], data_type
    raise ValueError(
        f"No quantization function found for dtype={dtype}, bits={bits}, sym={sym}, group_size={group_size}"
    )


def _int_search_with_thresh(search_scales: Any, q_scale_thresh: float) -> "Callable[..., torch.Tensor]":
    """Stable partial for the clamped int init-scale search.

    A module-level partial (captures visible as ``keywords``) instead of a
    per-call closure, so resolved callables compare equal across calls and can
    safely key same-shape search batches.
    """

    def _clamped(
        weight_reshape: torch.Tensor, bits: int, imatrix: "torch.Tensor | None", *, _thresh: float
    ) -> torch.Tensor:
        init_scale = search_scales(weight_reshape, bits, imatrix)
        return torch.where(
            init_scale < 0,
            torch.clamp(init_scale, max=-_thresh),
            torch.clamp(init_scale, min=_thresh),
        )

    return functools.partial(_clamped, _thresh=q_scale_thresh)


def _resolve_optimized_dtype_funcs(data_type: str, q_scale_thresh: float = 1e-5):
    """Resolve the SignRound optimized ``(scale_search_fn, quant_func)`` for a data type.

    Single source of truth for the optimized-path dispatch shared by
    ``SignRoundOptimizedWrapperLinear`` and AWQ's internal QDQ:

    * ``scale_search_fn(weight_reshape, bits, imatrix) -> init_scale`` searches the
      data-type-specific per-group init scale (the int variant clamps to
      ``q_scale_thresh`` to avoid a degenerate zero scale).
    * ``quant_func`` is the matching *plain* quant function (``init_scale`` already
      encodes the searched scale, so no opt-rtn / rtn variant is needed).

    Returns ``(None, None)`` for data types without an optimized path
    (asym int, ``*_dq``, or unrelated types).
    """
    dt = str(data_type)
    if dt.endswith("dq"):
        return None, None
    if dt.startswith("int"):
        # The optimized int init-scale search is symmetric-only for the generic
        # single-tensor contract; asym int instead pairs the plain
        # ``quant_tensor_asym`` with a (scale, zero-point) search resolved via
        # ``resolve_optimized_init_scale_zero_fn`` (its tuple return can't travel
        # on the single-tensor search_fn path, so search_fn stays None here --
        # AWQ / ``search_optimized_init_scale`` are unaffected).
        if "asym" in dt:
            # Only the exact ``int_asym`` type has an optimized path pairing the
            # plain ``quant_tensor_asym`` (rounded integer zero-point) with the
            # NeUQI (scale, integer zero-point) search. Other asymmetric int
            # variants deliberately use a different quantizer -- e.g.
            # ``int_asym_float_zp`` (GGUF q4_1/q5_1) keeps a *floating* zero point
            # via ``quant_tensor_asym_float_zp`` -- so they must NOT be silently
            # rerouted to rounded-zero-point quantization (which would write
            # incompatible metadata). They have no optimized path here.
            if dt != "int_asym":
                return None, None
            from auto_round.data_type.int import quant_tensor_asym

            return None, quant_tensor_asym
        from auto_round.data_type.int import quant_tensor_sym, search_scales

        return _int_search_with_thresh(search_scales, q_scale_thresh), quant_tensor_sym
    if dt.startswith("mx"):
        from auto_round.data_type.mxfp import quant_mx, search_mx_scale

        return search_mx_scale, quant_mx
    if dt.startswith("nv"):
        from auto_round.data_type.nvfp import nv_fp4, search_nvfp4_scale

        return search_nvfp4_scale, nv_fp4
    return None, None


def resolve_optimized_init_scale_fn(
    data_type: str, q_scale_thresh: float = 1e-5
) -> "Callable[..., torch.Tensor] | None":
    """Resolve the per-group init-scale search callable for a data type.

    Returns the exact callable ``search_optimized_init_scale`` would invoke --
    ``(weight_reshape, bits, imatrix) -> init_scale`` -- or ``None`` for data
    types without an optimized path. The resolved callable can be staged and
    invoked later (batched wrap searches) with identical semantics, so future
    dispatch changes travel with the caller automatically.
    """
    search_fn, _ = _resolve_optimized_dtype_funcs(data_type, q_scale_thresh)
    return search_fn


def resolve_optimized_init_scale_zero_fn(
    data_type: str, q_scale_thresh: float = 1e-5
) -> "Callable[..., tuple[torch.Tensor, torch.Tensor]] | None":
    """Resolve the asym-int joint ``(scale, integer zero-point)`` init search callable.

    Asymmetric sibling of :func:`resolve_optimized_init_scale_fn`. The symmetric
    optimized path threads a single ``init_scale`` tensor, but asym int also needs
    a per-group integer zero point, so this returns a callable
    ``(weight_reshape, bits, imatrix) -> (init_scale, init_zp)`` (NeUQI joint
    search) for asymmetric int data types, or ``None`` otherwise.

    The returned closure is intentionally per-call: the batched wrap-search
    dispatcher keys closures by ``repr`` (never merging lookalikes), so asym
    modules always take the per-module (singleton) lane -- its tuple result is
    incompatible with the stacked single-tensor write-back.
    """
    dt = str(data_type)
    # Only the exact ``int_asym`` type uses the NeUQI integer (scale, zero-point)
    # search. Other asymmetric int variants keep a different zero-point contract
    # (e.g. ``int_asym_float_zp`` uses a floating zero point), so they must not be
    # routed through this integer-zero-point search.
    if dt != "int_asym":
        return None
    from auto_round.data_type.neuqi import neuqi_search_scale_zero

    def _search_scale_zero(weight_reshape, bits, imatrix):
        qw = imatrix if isinstance(imatrix, torch.Tensor) else None
        scale, zp = neuqi_search_scale_zero(
            weight_reshape.to(torch.float32), bits, qw=qw, q_scale_thresh=q_scale_thresh
        )
        return scale.to(weight_reshape.dtype), zp.to(weight_reshape.dtype)

    return _search_scale_zero


def search_optimized_init_scale(
    weight_reshape: torch.Tensor,
    data_type: str,
    bits: int,
    imatrix=None,
    q_scale_thresh: float = 1e-5,
):
    """Compute the SignRoundV2 optimized per-group ``init_scale`` for a grouped weight.

    Mirrors ``SignRoundOptimizedWrapperLinear``: dispatches on ``data_type`` so that
    any caller (the optimized wrapper itself or AWQ's internal QDQ used for the
    smooth/clip grid search) seeds the quantizer with the same initial scale.
    Returns ``None`` for data types that do not use the optimized init-scale search
    (asym int, ``*_dq``, or unrelated types).

    Args:
        weight_reshape: Weight reshaped/padded to ``[..., group_size]``.
        data_type: Resolved weight data type (e.g. ``"int_sym"``, ``"mx_fp4"``, ``"nv_fp4"``).
        bits: Weight bit-width.
        imatrix: Per-element importance matrix matching ``weight_reshape`` (or ``None``/scalar).
        q_scale_thresh: Minimum scale magnitude used to clamp the int init_scale.

    Returns:
        The per-group ``init_scale`` tensor, or ``None`` if unsupported.
    """
    search_fn, _ = _resolve_optimized_dtype_funcs(data_type, q_scale_thresh)
    if search_fn is None:
        return None
    if imatrix is None or not isinstance(imatrix, torch.Tensor):
        imatrix = torch.ones_like(weight_reshape)
    return search_fn(weight_reshape, bits, imatrix)


def get_optimized_quant_func(data_type: str):
    """Return the plain quant function used by the SignRound optimized path.

    The optimized init-scale search always pairs with the *plain* (non opt-rtn /
    non rtn) quant function for the data type, since ``init_scale`` already
    encodes the searched scale. Returns ``None`` for data types without an
    optimized path (asym int, ``*_dq``, or unrelated types).
    """
    _, quant_func = _resolve_optimized_dtype_funcs(data_type)
    return quant_func


def reshape_imatrix_for_weight(imatrix, weight_reshape: torch.Tensor, group_size):
    """Reshape/pad an importance matrix to match a group-reshaped weight.

    Encapsulates the imatrix grouping logic shared by the SignRound optimized
    wrapper and AWQ's internal QDQ so callers never handle the low-level reshape.
    Returns a tensor of ones when no imatrix is available (uniform importance),
    keeping every downstream optimized dtype implementation on its tensor path.
    """
    if imatrix is None or not isinstance(imatrix, torch.Tensor):
        return torch.ones_like(weight_reshape)
    # relocate the RAW column first: moving the expanded copy after the fact
    # would pay a weight-sized cross-device transfer for sharded placements
    imatrix = imatrix.reshape(1, -1).to(weight_reshape.device)
    imatrix = reshape_pad_tensor_by_group_size(imatrix, group_size, val=1e-5)[0].view(1, -1)
    imatrix = imatrix.expand(weight_reshape.numel() // imatrix.numel(), -1)
    return imatrix.reshape(weight_reshape.shape)


def compute_optimized_init_scale(
    weight: torch.Tensor,
    data_type: str,
    bits: int,
    group_size,
    imatrix=None,
    q_scale_thresh: float = 1e-5,
):
    """Compute the SignRound optimized per-group ``init_scale`` for a full weight.

    Group-reshapes ``weight``, prepares the ``imatrix`` layout, and runs the
    data-type-specific scale search. Unlike :func:`search_optimized_init_scale`
    (which expects an already group-reshaped weight), this is the entry point for
    callers holding a full 2-D weight, e.g. AWQ's internal QDQ. Pair it with
    :func:`get_optimized_quant_func` (resolved once) to obtain the matching quant
    function, so the smooth/clip grid-search loss mirrors what
    ``SignRoundOptimizedWrapperLinear`` applies.

    Returns ``None`` for data types without an optimized init-scale path
    (asym int, ``*_dq``, or unrelated types).
    """
    search_fn, _ = _resolve_optimized_dtype_funcs(data_type, q_scale_thresh)
    if search_fn is None:
        return None
    weight_reshape, _, _ = reshape_pad_tensor_by_group_size(weight, group_size)
    imatrix = reshape_imatrix_for_weight(imatrix, weight_reshape, group_size)
    return search_fn(weight_reshape, bits, imatrix)


def divide_for_int_quantization(tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Keep FP16 codes finite before rounding and clamping."""
    if tensor.dtype == scale.dtype == torch.float16:
        # Preserve FP16 rounding for representable quotients.
        limit = torch.finfo(torch.float16).max
        return (tensor / scale.float()).clamp(-limit, limit).to(torch.float16)
    return tensor / scale


def round_ste(x: torch.Tensor):
    """Straight-Through Estimator for rounding.

    Args:
        x: torch.Tensor

    Returns:
        torch.Tensor
    """
    return (x.round() - x).detach() + x


def floor_ste(x: torch.Tensor):
    """Straight-Through Estimator for floor.

    Args:
        x: torch.Tensor

    Returns:
        torch.Tensor
    """
    return (x.floor() - x).detach() + x


def ceil_ste(x: torch.Tensor):
    """Straight-Through Estimator for ceil.

    Args:
        x: torch.Tensor

    Returns:
        torch.Tensor
    """
    return (x.ceil() - x).detach() + x


@torch._dynamo.disable()
def float8_e4m3fn_ste(x: torch.Tensor):
    """Straight-Through Estimator (STE) for float8.

    Applies a quantization and dequantization step with float8 precision while maintaining
    gradient flow using a straight-through estimator.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Quantized and dequantized tensor using float8 format.
    """
    fp8 = (x.to(torch.float8_e4m3fn).to(x.dtype) - x).detach() + x

    return fp8


def float8_e5m2_ste(x: torch.Tensor):
    """Straight-Through Estimator (STE) for float8.

    Applies a quantization and dequantization step with float8 precision while maintaining
    gradient flow using a straight-through estimator.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Quantized and dequantized tensor using float8 format.
    """
    fp8 = (x.to(torch.float8_e5m2).to(x.dtype) - x).detach() + x

    return fp8


def float8_e4m3fn_hpu_ste(x: torch.Tensor):
    """Straight-Through Estimator (STE) for float8.

    Applies a quantization and dequantization step with float8 precision while maintaining
    gradient flow using a straight-through estimator.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Quantized and dequantized tensor using float8 format.
    """
    fp8 = ((torch.ops.hpu.cast_to_fp8_v2(x, 1.0, False, False, torch.float8_e4m3fn)[0]).to(x.dtype) - x).detach() + x

    return fp8


def float8_e4m3fnuz_hpu_ste(x: torch.Tensor):
    """Straight-Through Estimator (STE) for float8.

    Applies a quantization and dequantization step with float8 precision while maintaining
    gradient flow using a straight-through estimator.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Quantized and dequantized tensor using float8 format.
    """
    fp8 = ((torch.ops.hpu.cast_to_fp8_v2(x, 1.0, False, False, torch.float8_e4m3fn)[0]).to(x.dtype) - x).detach() + x
    return fp8


@lru_cache(None)
def get_gaudi_fp8_ste_func():
    from auto_round.utils import is_hpex_available

    if is_hpex_available():
        fn = float8_e4m3fn_hpu_ste
        logger.warning_once("Using HPU STE for FP8")
    else:
        fn = float8_e4m3fn_ste
        logger.warning_once("Using CUDA/CPU STE for FP8")
    return fn


def register_act_max_hooks(block: Module, act_data_type=None) -> list:
    """Collect static activation maxima, including NVFP's per-tensor global maximum.

    The caller owns the returned handles and must remove them after calibration.
    """
    from auto_round.compressors.utils import check_need_act_calibration
    from auto_round.parallel.tp.runtime import is_dtensor
    from auto_round.utils import SUPPORTED_LAYER_TYPES

    @torch.no_grad()
    def collect_act_max(module, inputs, output):
        inputs = inputs[0] if isinstance(inputs, (tuple, list)) else inputs

        if is_dtensor(inputs):
            inputs = inputs.to_local()
        if inputs.numel() == 0:
            return
        module_dtype = getattr(module, "act_data_type", None) or getattr(module, "data_type", None) or act_data_type
        is_nvfp = needs_nvfp_global_scale(module_dtype or "")
        inputs, _, _ = reshape_pad_tensor_by_group_size(inputs, module.act_group_size)
        act_max = inputs.abs().amax(dim=-1)
        if is_nvfp:
            act_max = act_max.amax().reshape(1).to(torch.float32) * envs.AR_NVFP_ACT_AMAX_ALPHA
        previous = getattr(module, "act_max", None)
        if previous is not None and previous.numel():
            act_max = act_max.to(previous.device)
            if is_nvfp:
                previous = previous.amax().reshape(1)
            act_max = torch.maximum(act_max, previous)
        module.act_max = act_max

    def should_collect(module):
        if isinstance(module, tuple(SUPPORTED_LAYER_TYPES)):
            return (
                hasattr(module, "act_dynamic")
                and check_need_act_calibration(module.act_dynamic, module.act_data_type, module.act_bits)
                and check_to_quantized(module)
            )
        if hasattr(module, "bits"):
            return (
                module.bits <= 8
                and check_need_act_calibration(
                    getattr(module, "act_dynamic", True),
                    getattr(module, "act_data_type", None),
                    getattr(module, "act_bits", 16),
                )
                and check_to_quantized(module)
            )
        return False

    if should_collect(block):
        return [block.register_forward_hook(collect_act_max)]
    return [
        module.register_forward_hook(collect_act_max)
        for name, module in block.named_modules()
        if name and should_collect(module)
    ]


# please refer from https://github.com/vllm-project/llm-compressor/blob/
# 29f4d5644b48e9c8ebb7e36d5be9f7c92747ceb7/src/llmcompressor/modifiers/utils/helpers.py#L11
def update_fused_layer_global_scales(
    submodule: Module,
    base_name: str = "weight",
):
    """
    Update global scales for fused layers under NVFP4 quantization.

    For attention layers:
      - q/k/v projections share a single global scale.
      - Diffusers self-attention uses to_q/to_k/to_v (e.g. Wan).

    For MLP layers:
      - gate_proj and up_proj share a single global scale.

    Set ``AR_NVFP4_FUSED_LAYER_GLOBAL_SCALE=0`` to retain per-projection
    global scales. The default keeps scales compatible with vLLM fused kernels.
    """
    if not envs.AR_NVFP4_FUSED_LAYER_GLOBAL_SCALE:
        return

    global_scale_name = f"{base_name}_global_scale"

    def _collect_scales(mods: list[Module]) -> list[torch.Tensor]:
        """Collect valid global_scale tensors from modules."""
        scales = []
        for m in mods:
            if hasattr(m, global_scale_name):
                scale = getattr(m, global_scale_name)
                if isinstance(scale, torch.Tensor):
                    # Normalize shape early
                    scales.append(scale.reshape(1))
        return scales

    def _is_attention_module(module: Module):
        return all(hasattr(module, projection) for projection in ("q_proj", "k_proj", "v_proj"))

    def _is_mlp_module(module: Module):
        return all(hasattr(module, projection) for projection in ("gate_proj", "up_proj"))

    def _is_moe_expert_module(module: Module):
        """Check for MoE expert naming: w1 (gate) and w3 (up)."""
        return all(hasattr(module, projection) for projection in ("w1", "w3"))

    def _update_global_scales(modules: list[Module]):
        """Update global scales for a list of modules."""
        from auto_round.algorithms.transforms.svdquant.wrapper import SVDQuantLinear

        # SVDQuant keeps the quantized projection inside its residual branch.
        modules = [module.residual_linear if isinstance(module, SVDQuantLinear) else module for module in modules]
        scales = _collect_scales(modules)
        if not scales:
            return

        # Move all scales to the same device before stacking
        target_device = scales[0].device
        scales_on_device = [s.to(target_device) for s in scales]
        global_scale = torch.min(torch.stack(scales_on_device), dim=0).values

        for proj in modules:
            if hasattr(proj, global_scale_name):
                # Move global_scale to the same device as the projection's current scale
                proj_scale = getattr(proj, global_scale_name)
                setattr(proj, global_scale_name, global_scale.clone().to(proj_scale.device))

    # ---------------- Attention ----------------
    if _is_attention_module(submodule):
        _update_global_scales([submodule.q_proj, submodule.k_proj, submodule.v_proj])
        return

    # Diffusers self-attention (e.g. Wan) uses to_q/to_k/to_v. Cross-attention
    # Q consumes different inputs from K/V and must not join their scale group.
    if not getattr(submodule, "is_cross_attention", False) and all(
        hasattr(submodule, projection) for projection in ("to_q", "to_k", "to_v")
    ):
        _update_global_scales([submodule.to_q, submodule.to_k, submodule.to_v])
        return

    # ---------------- MLP ----------------
    if _is_mlp_module(submodule):
        _update_global_scales([submodule.gate_proj, submodule.up_proj])
        return

    # ---------------- MoE Expert (w1/w3) ----------------
    if _is_moe_expert_module(submodule):
        _update_global_scales([submodule.w1, submodule.w3])


def update_block_global_scale_if_needed(block, data_type, group_size):
    from auto_round.data_type.nvfp import calculate_gparam_by_dtype

    has_nvfp = needs_nvfp_global_scale(data_type)

    # Calculate block wise weight global scale
    for _, m in block.named_modules():
        if not check_to_quantized(m):
            continue
        # Check per-layer data_type for mixed-scheme scenarios
        module_data_type = getattr(m, "data_type", data_type)
        module_group_size = getattr(m, "group_size", group_size)
        if needs_nvfp_global_scale(module_data_type):
            has_nvfp = True
            if not hasattr(m, "weight_global_scale"):
                weight_global_scale = calculate_gparam_by_dtype(m.weight, module_data_type, module_group_size)
                m.weight_global_scale = weight_global_scale

    if not has_nvfp:
        return

    # Update fused layer global scales
    for module in block.modules():
        update_fused_layer_global_scales(module)
