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

"""Tensor-parallel MoE shard views preserving native communication."""

from types import MethodType

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, Shard


class _AllReduceInputGrad(torch.autograd.Function):
    """Identity forward; sum the partial input gradients of sharded experts."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        ctx.group = group
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        grad = grad.contiguous().clone()
        dist.all_reduce(grad, group=ctx.group)
        return grad, None


class _AllReduceOutput(torch.autograd.Function):
    """Sum the partial expert outputs; the gradient is already replicated."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        value = value.contiguous().clone()
        dist.all_reduce(value, group=group)
        return value

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad, None


def _install_tp_experts_forward(module: nn.Module, group: dist.ProcessGroup) -> None:
    """Wrap an intermediate-sharded experts forward with its TP collectives."""
    forward = module.forward

    def tp_forward(hidden_states, *routing_args, **kwargs):
        if isinstance(hidden_states, DTensor):
            hidden_states = hidden_states.to_local()
        hidden_states = _AllReduceInputGrad.apply(hidden_states, group)
        if len(routing_args) >= 2:
            top_k_index, top_k_weights, *extra = routing_args
            if isinstance(top_k_weights, DTensor):
                top_k_weights = top_k_weights.to_local()
            routing_args = (top_k_index, _AllReduceInputGrad.apply(top_k_weights, group), *extra)
        output = forward(hidden_states, *routing_args, **kwargs)
        return None if output is None else _AllReduceOutput.apply(output, group)

    module.forward = tp_forward


def _local_linear_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Apply an expert projection without duplicating parent-owned TP collectives.

    Args:
        self: Expert Linear module containing local or distributed weight storage.
        x: Local expert input activations.

    Returns:
        The shard-local linear projection output.
    """
    # The parent experts forward owns input-gradient and output reductions.
    # Installing colwise/rowwise communication on these children would double it.
    weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
    return torch.nn.functional.linear(x, weight, self.bias)


def _validate_experts(module: nn.Module) -> None:
    """Accept only the native concatenated [expert, output, input] TP layout.

    Args:
        module: Fused expert module with gate/up and down projection parameters.

    Raises:
        NotImplementedError: Storage, expert features, mesh, or placements are unsupported.
        ValueError: Projection shapes disagree or intermediate shards are uneven or empty.
    """
    gate_up, down = module.gate_up_proj, module.down_proj
    if not isinstance(gate_up, DTensor) or not isinstance(down, DTensor):
        raise NotImplementedError("Fused TP experts require DTensor gate_up_proj and down_proj weights.")
    if (
        not getattr(module, "is_concatenated", False)
        or getattr(module, "is_transposed", True)
        or getattr(module, "has_bias", True)
        or getattr(module, "has_post_expert_norm", False)
        or getattr(module, "_is_expert_parallel", False)
        or gate_up.ndim != 3
        or down.ndim != 3
        or gate_up.device_mesh.ndim != 1
        or down.device_mesh != gate_up.device_mesh
        or len(gate_up.placements) != 1
        or len(down.placements) != 1
    ):
        raise NotImplementedError("TP MoE requires concatenated, non-transposed, bias-free experts without EP.")
    packed, row = gate_up.placements[0], down.placements[0]
    # Do not import PyTorch's private _StridedShard: inspect its public layout
    # properties. An ordinary Shard(1) would split gate and up incorrectly.
    if (
        getattr(packed, "dim", -1) % 3 != 1
        or getattr(packed, "split_factor", None) != 2
        or not isinstance(row, Shard)
        or row.dim % 3 != 2
        or getattr(row, "split_factor", 1) != 1
    ):
        raise NotImplementedError("TP MoE requires packed_colwise gate/up and rowwise down projections.")
    experts, outputs, hidden = gate_up.shape
    intermediate = outputs // 2
    size = gate_up.device_mesh.size()
    if (
        outputs % 2
        or down.shape != (experts, hidden, intermediate)
        or intermediate == 0
        or intermediate % size
        or tuple(gate_up.to_local().shape) != (experts, 2 * intermediate // size, hidden)
        or tuple(down.to_local().shape) != (experts, hidden, intermediate // size)
    ):
        raise ValueError("TP MoE requires evenly sized, nonempty intermediate shards and matching expert shapes.")


def _shard_unsharded_experts(model: nn.Module, candidates: list[tuple[str, nn.Module]]) -> None:
    """Shard fused experts that Transformers left unsharded (e.g. no expert TP plan in >=5.26)."""
    mesh = next((parameter.device_mesh for parameter in model.parameters() if isinstance(parameter, DTensor)), None)
    if mesh is None:
        raise NotImplementedError("Fused TP experts require DTensor gate_up_proj and down_proj weights.")
    if mesh.ndim != 1:
        raise NotImplementedError("TP MoE requires a one-dimensional tensor-parallel mesh.")

    from transformers.distributed.tensor_parallel import PackedColwiseParallel, RowwiseParallel

    for name, module in candidates:
        gate_up, down = module.gate_up_proj, module.down_proj
        if (
            not getattr(module, "is_concatenated", False)
            or getattr(module, "is_transposed", True)
            or getattr(module, "has_bias", True)
            or getattr(module, "has_post_expert_norm", False)
            or getattr(module, "_is_expert_parallel", False)
            or gate_up.ndim != 3
            or down.ndim != 3
        ):
            raise NotImplementedError(f"Unsupported unsharded fused TP experts on {name!r}.")
        experts, outputs, hidden = gate_up.shape
        intermediate = outputs // 2
        if (
            outputs % 2
            or down.shape != (experts, hidden, intermediate)
            or intermediate == 0
            or intermediate % mesh.size()
        ):
            raise ValueError("TP MoE requires evenly sized, nonempty intermediate shards and matching expert shapes.")

    packed_colwise = PackedColwiseParallel()
    rowwise = RowwiseParallel()
    for _, module in candidates:
        packed_colwise.shard_param(module, "gate_up_proj", mesh)
        rowwise.shard_param(module, "down_proj", mesh)
        _install_tp_experts_forward(module, mesh.get_group())


def prepare_tp_moe(model: nn.Module) -> list[str]:
    """Expose local expert projections for QDQ; keep every native TP forward.

    Native fused parameters are replaced with empty sharded markers. Transformers
    checks for sharded parameters after forward to decide whether to reduce the
    output; QDQ wrappers hide their originals from registered parameter walks.
    These markers preserve that check and are omitted from CPU export. Keeping
    full aliases would duplicate expert storage when Module.to() moves each
    parent and child parameter independently.

    Args:
        model: Native TP model to adapt in place after validating all candidate experts.

    Returns:
        Names of the fused expert modules adapted during this call.

    Raises:
        NotImplementedError: Fused projections or their native TP layouts are unsupported.
        ValueError: Expert shapes are incompatible or shards are uneven or empty.
        RuntimeError: Transformers does not provide the required experts interface.
    """
    from auto_round.modeling.fused_moe.fusion_spec import build_standard_moe_fusion_spec, register_moe_fusion_spec
    from auto_round.modeling.fused_moe.moe_experts_interface import (
        KNOWN_PROJECTION_PATTERNS,
        _ExpertContainer,
        _new_meta_linear,
        register_linear_loop_experts,
    )

    candidates = []
    unsharded_candidates = []
    for name, module in model.named_modules():
        if getattr(module, "_auto_round_tp_moe", False):
            continue
        parameters = dict(module.named_parameters(recurse=False))
        if not any(
            p.ndim == 3 and (isinstance(p, DTensor) or key in KNOWN_PROJECTION_PATTERNS)
            for key, p in parameters.items()
        ):
            continue
        if set(parameters) != {"gate_up_proj", "down_proj"}:
            raise NotImplementedError(f"Unsupported fused TP expert projections on {name!r}.")
        if any(not isinstance(parameter, DTensor) for parameter in parameters.values()):
            if any(isinstance(parameter, DTensor) for parameter in parameters.values()):
                raise NotImplementedError(
                    f"Fused TP expert projections on {name!r} must use a consistent DTensor layout."
                )
            unsharded_candidates.append((name, module))
        else:
            _validate_experts(module)
            candidates.append((name, module))
    if unsharded_candidates:
        _shard_unsharded_experts(model, unsharded_candidates)
        for name, module in unsharded_candidates:
            _validate_experts(module)
            candidates.append((name, module))
    if not candidates:
        return []
    if not register_linear_loop_experts():
        raise RuntimeError("Native TP MoE requires the Transformers experts interface.")
    # Validate all candidates before mutating any of them.
    for _, module in candidates:
        gate_up, down = module.gate_up_proj, module.down_proj
        count, _, hidden = gate_up.shape
        intermediate = down.shape[-1]
        gate, up = gate_up.to_local().detach().chunk(2, dim=1)
        down_local = down.to_local().detach()
        spec = build_standard_moe_fusion_spec(
            {key: KNOWN_PROJECTION_PATTERNS[key] for key in ("gate_up_proj", "down_proj")},
            count,
            False,
            module,
        )
        for index in range(count):
            expert = _ExpertContainer()
            for key, local, shape, axis in (
                ("gate_proj", gate[index], (intermediate, hidden), 0),
                ("up_proj", up[index], (intermediate, hidden), 0),
                ("down_proj", down_local[index], (hidden, intermediate), 1),
            ):
                linear = _new_meta_linear(shape[1], shape[0], False, local.dtype)
                linear.weight = nn.Parameter(
                    DTensor.from_local(
                        local,
                        gate_up.device_mesh,
                        [Shard(axis)],
                        run_check=False,
                        shape=torch.Size(shape),
                        stride=(shape[1], 1),
                    ),
                    requires_grad=False,
                )
                linear.forward = MethodType(_local_linear_forward, linear)
                linear._auto_round_tp_local_forward = True
                expert.add_module(key, linear)
            module.add_module(str(index), expert)
        for key in ("gate_up_proj", "down_proj"):
            module.register_parameter(
                key,
                nn.Parameter(
                    DTensor.from_local(
                        gate_up.to_local().new_empty(0), gate_up.device_mesh, [Shard(0)], run_check=False
                    ),
                    requires_grad=False,
                ),
            )
        module.config._experts_implementation = "linear_loop"
        module._unfused_experts = True
        module._auto_round_tp_moe = True
        register_moe_fusion_spec(module, spec)
    model.config._experts_implementation = "linear_loop"
    return [name for name, _ in candidates]
