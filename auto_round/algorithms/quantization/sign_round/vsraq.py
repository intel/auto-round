# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Value-and-structure alignment for Qwen MoE routing during SignRound tuning."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

VSRAQ_SCHEMES = {
    "W4A16": dict(bits=4, group_size=128, data_type="int", sym=True, act_bits=16),
    "MXFP4": dict(
        bits=4,
        group_size=32,
        data_type="mx_fp",
        sym=True,
        act_bits=4,
        act_group_size=32,
        act_data_type="mx_fp",
        act_sym=True,
        act_dynamic=True,
    ),
    "NVFP4": dict(
        bits=4,
        group_size=16,
        data_type="nv_fp",
        sym=True,
        act_bits=4,
        act_group_size=16,
        act_data_type="nv_fp4_with_static_gs",
        act_sym=True,
        act_dynamic=True,
    ),
}


def _masked_mean(values: torch.Tensor, token_mask: torch.Tensor | None) -> torch.Tensor:
    if token_mask is None:
        return values.mean()
    if token_mask.numel() != values.numel():
        raise ValueError("VSRAQ token mask does not match the number of routed tokens")
    valid = token_mask.reshape_as(values).to(device=values.device, dtype=torch.bool)
    return values.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


def router_loss(
    quantized: torch.Tensor,
    reference: torch.Tensor,
    top_k: int,
    token_mask: torch.Tensor | None = None,
    *,
    alpha: float = 0.3,
) -> torch.Tensor:
    """Unweighted VSRAQ on teacher-selected experts (Park et al., Eqs. 8–17)."""
    if quantized.ndim != 2 or quantized.shape != reference.shape or not quantized.shape[0]:
        raise ValueError("VSRAQ requires matching nonempty [tokens, experts] router logits")
    if not 1 <= top_k <= quantized.shape[-1]:
        raise ValueError("VSRAQ top_k must be between one and the number of experts")

    reference = reference.detach().to(device=quantized.device, dtype=torch.float32)
    quantized = quantized.float()
    order = reference.argsort(dim=-1, descending=True, stable=True)
    top = order[:, :top_k]
    ref_top, quant_top = reference.gather(-1, top), quantized.gather(-1, top)
    raw_mse = (quant_top - ref_top).square().mean(dim=-1)
    loss = raw_mse
    if alpha:
        ref_prob = ref_top.sigmoid()
        weights = ref_prob * (1 - ref_prob) + 1e-3
        weighted_mse = (weights * (quant_top.sigmoid() - ref_prob).square()).mean(dim=-1)
        loss = (1 - alpha) * raw_mse + alpha * weighted_mse
    if top_k > 1:
        loss = loss + 0.01 * F.softplus(quant_top[:, 1:] - quant_top[:, :-1]).mean(dim=-1)
    if top_k < quantized.shape[-1]:
        boundary = order[:, top_k : top_k + 1]
        ref_gap = ref_top[:, -1:] - reference.gather(-1, boundary)
        quant_gap = quant_top[:, -1:] - quantized.gather(-1, boundary)
        loss = loss + 0.05 * (quant_gap - ref_gap).square().squeeze(-1)
    return _masked_mean(loss, token_mask)


def probe_rounding_parameter(block: torch.nn.Module) -> tuple[str, torch.Tensor]:
    """Use the token-mixer output rounding parameter, upstream of both Qwen loss paths."""
    for path in ("linear_attn.out_proj", "self_attn.o_proj"):
        try:
            projection = block.get_submodule(path)
        except AttributeError:
            continue
        parameter = getattr(projection, "params", {}).get("value")
        if parameter is not None and parameter.requires_grad:
            return f"{path}.value", parameter
    raise ValueError("VSRAQ probes require dense rounding on the Qwen attention output projection")


def probe_objectives(reconstruction, weighted_router, parameter, normalizer):
    """Return mean-scale loss values and pre-SignSGD gradient L2 norms without touching .grad."""
    metrics = []
    for objective in (reconstruction, weighted_router):
        mean = objective / normalizer
        (gradient,) = torch.autograd.grad(mean, parameter, retain_graph=True)
        metrics.extend((mean.detach(), torch.linalg.vector_norm(gradient.detach().float())))
    return torch.stack(metrics).tolist()


def qwen_router(block: torch.nn.Module, block_name: str) -> torch.nn.Module:
    try:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTopKRouter
    except ImportError as exc:
        raise ValueError("VSRAQ requires a Transformers version with Qwen3.5 MoE router support.") from exc

    gate = getattr(getattr(block, "mlp", None), "gate", None)
    if not isinstance(gate, Qwen3_5MoeTopKRouter):
        raise ValueError(f"VSRAQ requires a supported Qwen3.5/3.6 MoE router in {block_name}.")
    return gate


def register_router_capture(router: torch.nn.Module, logits: list[torch.Tensor], *, reference: bool = False):
    def capture(_module, _inputs, output):
        if (
            not isinstance(output, tuple)
            or len(output) != 3
            or not isinstance(output[0], torch.Tensor)
            or output[0].ndim != 2
            or output[0].shape[-1] != router.num_experts
        ):
            raise ValueError("VSRAQ expected Qwen router output (raw logits, top-k weights, expert indices)")
        raw_logits = output[0]
        logits.append(raw_logits.detach().to("cpu", copy=True) if reference else raw_logits)

    return router.register_forward_hook(capture)


@contextmanager
def capture_router(router: torch.nn.Module, logits: list[torch.Tensor]):
    handle = register_router_capture(router, logits)
    try:
        yield
    finally:
        handle.remove()
