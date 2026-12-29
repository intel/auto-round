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

import json
import os

import torch

from auto_round.experimental.qmodules.base import QModuleBase


#: Projection groups that common inference stacks (e.g. vLLM) fuse into a
#: single module sharing one input. A transform can only be applied to all
#: partitions or to none; mixing rotated and unrotated partitions cannot be
#: expressed (vLLM rejects it at load time).
_FUSED_SIBLING_GROUPS = (
    ("q_proj", "k_proj", "v_proj"),
    ("gate_proj", "up_proj"),
)


def _is_head_module(name: str, head_name: str | None) -> bool:
    """Whether *name* refers to the model's output head (never rotated)."""
    if not name:
        return False
    if head_name and name == head_name:
        return True
    return "lm_head" in name


def _rotation_committed(module) -> bool:
    """Whether the module's weight was actually committed in the rotated basis."""
    from auto_round.algorithms.transforms.teq.protocol import ROTATION_COMMITTED_ATTR

    return bool(getattr(module, ROTATION_COMMITTED_ATTR, False))


def _fused_sibling_conflicts(targeted: set[str], candidates: list[str]) -> list[str]:
    """Return unrotated candidates that share a fused input with a rotated sibling.

    vLLM's transform method requires every partition of a fused projection
    (q/k/v, gate/up) to use the same input transform; a mixed rotated/unrotated
    group is not representable and would fail at load time. Surfacing it here
    produces a clear export-time error instead.
    """
    by_parent: dict[str, dict[str, str]] = {}
    for name in candidates:
        parent, _, leaf = name.rpartition(".")
        by_parent.setdefault(parent, {})[leaf] = name

    conflicts: list[str] = []
    for leaves in by_parent.values():
        for group in _FUSED_SIBLING_GROUPS:
            present = [leaves[leaf] for leaf in group if leaf in leaves]
            if len(present) < 2:
                continue
            flags = {name in targeted for name in present}
            if len(flags) > 1:
                conflicts.extend(name for name in present if name not in targeted)
    return sorted(set(conflicts))


def _export_hadamard_transform_config(model, data_type, ignore=None):
    rotation_config = getattr(model, "_rotation_config", None)
    if rotation_config is None:
        return None

    from auto_round.utils import logger

    if isinstance(rotation_config, dict):
        algorithm = rotation_config.get("algorithm", None)
        # A dict without either key is ambiguous (historic rotation configs
        # defaulted to spinquant on the load side); only treat it as Hadamard
        # when it names the algorithm or carries Hadamard fields.
        if algorithm is None and "hadamard_type" not in rotation_config:
            return None
    else:
        algorithm = getattr(rotation_config, "algorithm", None)
    if algorithm is not None and algorithm != "hadamard":
        logger.warning(
            "A %r rotation config is attached to the model, but the llm_compressor "
            "transform_config can only express per-Linear Hadamard transforms; the exported "
            "checkpoint will not carry this rotation.",
            algorithm,
        )
        return None

    from auto_round.algorithms.transforms.hadamard.config import (
        RotationConfig,
        normalize_rotation_config,
    )
    from auto_round.algorithms.transforms.hadamard.dispatcher import (
        resolve_hadamard_backend,
    )

    rotation_config = RotationConfig.model_validate(normalize_rotation_config(rotation_config, data_type))
    if rotation_config.hadamard_type != "hadamard":
        raise NotImplementedError("llm_compressor Hadamard export currently supports only hadamard_type='hadamard'")
    if resolve_hadamard_backend(rotation_config, data_type) != "transform":
        raise NotImplementedError("llm_compressor Hadamard export requires the per-Linear transform backend")

    from auto_round.algorithms.transforms.hadamard.apply import (
        ROTATED_MODULE_NAMES_ATTR,
        TRANSFORM_APPLIED_ATTR,
    )
    from auto_round.utils import get_lm_head_name

    from compressed_tensors.base import TRANSFORM_CONFIG_NAME
    from compressed_tensors.offload import register_offload_module
    from compressed_tensors.transform import (
        TransformArgs,
        TransformConfig,
        TransformScheme,
    )
    from compressed_tensors.transform.apply import (
        _register_tied_transform_weights,
    )
    from compressed_tensors.transform.factory.base import TransformFactory

    # Collect the modules inference stacks may target (the class ``Linear`` at
    # runtime, plus packed / compressed-tensors layers in the exported tree).
    # No last-leaf fallback: for objects without an output head it would return
    # an ordinary layer and silently exclude it from the transform.
    head_name = get_lm_head_name(model, allow_fallback=False)
    target_types = (torch.nn.Linear, QModuleBase)
    candidates: list[tuple[str, torch.nn.Module]] = []
    for name, module in model.named_modules():
        if _is_head_module(name, head_name):
            continue
        if (
            not isinstance(module, target_types)
            and not hasattr(module, "weight_packed")
            and not hasattr(module, "quantization_scheme")
        ):
            continue
        candidates.append((name, module))

    # The quantization ignore list (regex + exact names) marks every layer that
    # was not quantized, hence never rotated. Carry it into the transform ignore
    # as well: unlike the quantization targets, the transform args are not
    # re-mapped to the inference stack's module names (e.g. vLLM maps
    # ``model.language_model.`` -> ``model.``), so the original ``re:`` patterns
    # are what keep those layers un-rotated at runtime.
    transform_ignore: list[str] = list(ignore or [])
    if head_name and head_name not in transform_ignore:
        transform_ignore.append(head_name)
    if "lm_head" not in transform_ignore:
        transform_ignore.append("lm_head")

    # The rotation backend records the modules that received transform metadata;
    # their weights are only committed once a quantization wrapper runs. Declare
    # transforms for exactly the committed set so the online activation rotation
    # is never applied to a layer whose weight is still in the original basis.
    transform_applied = bool(getattr(model, TRANSFORM_APPLIED_ATTR, False))
    rotated_names = getattr(model, ROTATED_MODULE_NAMES_ATTR, None)
    if transform_applied or rotated_names is not None:
        rotated_names = frozenset(rotated_names or ())
        candidate_names = [name for name, _ in candidates]
        committed = {name for name, module in candidates if name in rotated_names and _rotation_committed(module)}
        ignored_names = sorted(set(candidate_names) - committed)
        conflicts = _fused_sibling_conflicts(committed, candidate_names)
        if conflicts:
            raise NotImplementedError(
                "llm_compressor Hadamard export cannot express partially rotated fused projections "
                f"(they share one input at inference): {conflicts[:8]}. Quantize the full q/k/v or "
                "gate/up group, or disable the rotation."
            )
        if not committed:
            logger.warning(
                "Hadamard rotation is configured but no layer committed a rotated weight; "
                "omitting transform_config from the llm_compressor export."
            )
            return None
        if ignored_names:
            logger.warning(
                "Hadamard rotation was not committed for %d module(s) matched by the inference "
                "transform (e.g. %s); adding them to transform ignore so unrotated weights are not "
                "combined with an online activation rotation.",
                len(ignored_names),
                ", ".join(ignored_names[:5]),
            )
            transform_ignore.extend(name for name in ignored_names if name not in transform_ignore)
        targeted = [(name, module) for name, module in candidates if name in committed]
    else:
        # The transform backend did not run in this process (e.g. a rotation
        # config attached by hand): keep the previous declare-everything
        # behaviour rather than silently dropping the transform.
        targeted = candidates

    online_args = TransformArgs(
        targets=["Linear"],
        location="input",
        ignore=transform_ignore,
    )
    offline_args = TransformArgs(
        targets=["Linear"],
        location="weight_input",
        inverse=True,
        ignore=transform_ignore,
    )
    scheme = TransformScheme(
        type="hadamard",
        apply=[online_args, offline_args],
        head_dim=rotation_config.block_size,
        precision=torch.float64,
    )
    transform_config = TransformConfig(config_groups={"v": scheme})

    factory = TransformFactory.from_scheme(scheme, name="v")
    transform_name = f"v_{online_args.location}"
    for _, module in targeted:
        if transform_name in module._modules:
            continue
        transform = factory.create_transform(module, online_args)
        register_offload_module(module, transform_name, transform)

    _register_tied_transform_weights(model)
    setattr(model, TRANSFORM_CONFIG_NAME, transform_config)
    return transform_config.model_dump()


#: Byte width of the safetensors dtype strings returned by ``Slice.get_dtype``.
_SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2": 1,
    "F8_E5M2FNUZ": 1,
    "F8_E8M0": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
    "C64": 8,
}


def _save_immediate_hadamard_weights(model, output_dir):
    transform_config = getattr(model, "transform_config", None)
    if transform_config is None:
        return

    matrix_name = next(
        (f"{name}.weight" for name, _ in model.named_modules() if name.endswith(".v_input")),
        None,
    )
    if matrix_name is None:
        raise ValueError("Hadamard transform_config is present but no online transform module was registered")

    from compressed_tensors.transform.utils.hadamard import deterministic_hadamard_matrix
    from safetensors import safe_open
    from safetensors.torch import save_file

    block_size = transform_config.config_groups["v"].head_dim
    matrix = deterministic_hadamard_matrix(block_size, torch.float64, "cpu").contiguous()
    transform_path = os.path.join(output_dir, "transform.safetensors")
    save_file({matrix_name: matrix}, transform_path)
    # HF's index metadata counts tensor bytes (ShardWriter does the same), not
    # on-disk file sizes, so account for the matrix by its payload size.
    matrix_bytes = matrix.numel() * matrix.element_size()

    index_path = os.path.join(output_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
        weight_map = index["weight_map"]
        total_size = index.get("metadata", {}).get("total_size", 0)
    else:
        index = {}
        weight_map = {}
        total_size = 0
        for filename in sorted(os.listdir(output_dir)):
            if not filename.endswith(".safetensors") or filename == "transform.safetensors":
                continue
            path = os.path.join(output_dir, filename)
            with safe_open(path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    weight_map[key] = filename
                    tensor_slice = f.get_slice(key)
                    numel = 1
                    for dim in tensor_slice.get_shape():
                        numel *= dim
                    dtype_size = _SAFETENSORS_DTYPE_BYTES.get(tensor_slice.get_dtype())
                    if dtype_size is None:
                        dtype_size = f.get_tensor(key).element_size()
                    total_size += numel * dtype_size

    if matrix_name not in weight_map:
        total_size += matrix_bytes
    weight_map[matrix_name] = os.path.basename(transform_path)
    index["metadata"] = {**index.get("metadata", {}), "total_size": total_size}
    index["weight_map"] = weight_map
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
