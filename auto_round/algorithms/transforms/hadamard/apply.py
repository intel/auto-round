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
"""Hadamard rotation – concrete ``BaseRotation`` implementation.

Public entry points
-------------------
* :class:`HadamardRotation` – the stateful algorithm object.
* :func:`apply_rotation_transform` – convenience one-shot function.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
import torch.nn as nn
import tqdm

from auto_round.algorithms.transforms.base import BaseRotation, SerializerMixin
from auto_round.algorithms.transforms.hadamard.config import RotationConfig, normalize_rotation_config
from auto_round.algorithms.transforms.hadamard.transforms import build_hadamard_transform
from auto_round.compressors.utils import is_nv_fp
from auto_round.experimental.qmodules.base import QModuleBase
from auto_round.utils import get_lm_head_name, logger

__all__ = [
    "ROTATED_MODULE_NAMES_ATTR",
    "TRANSFORM_APPLIED_ATTR",
    "HadamardRotation",
    "apply_rotation_transform",
]

#: Full module paths that received the per-Linear transform metadata (the
#: input/weight pair published via the TEQ-equivalent protocol). Exporters use
#: this to tell which layers the rotation could have touched.
ROTATED_MODULE_NAMES_ATTR = "_autoround_rotated_module_names"

#: Marks a model whose per-Linear transform backend actually ran in this
#: process. Exporters pair it with the commit marker to decide whether a layer
#: declaration is trustworthy or whether they must fall back to legacy behavior.
TRANSFORM_APPLIED_ATTR = "_autoround_hadamard_transform_applied"


def _triton_available(data_type: str = "mx_fp") -> bool:
    """Best-effort check for whether Triton kernel path can be used."""
    if is_nv_fp(data_type):
        return False
    try:
        import triton  # noqa: F401  # pylint: disable=E0401

        if not torch.cuda.is_available():
            return False
        from auto_round.algorithms.transforms.hadamard.utils.triton.mxfp4 import (  # noqa: F401
            mxfp4_forward_kernel_wrapper,
        )

        return True
    except Exception:
        return False


@BaseRotation.register("hadamard")
class HadamardRotation(BaseRotation, SerializerMixin):
    """Hadamard rotation algorithm.

    Registered under ``"hadamard"`` in the
    :class:`~auto_round.algorithms.transforms.base.BaseRotation` registry.

    Implements :class:`SerializerMixin` for save/load support — the config
    is persisted under ``"rotation_config"`` in ``config.json``.

    Typical usage (via the top-level helper)::

        from auto_round.algorithms.transforms import apply_rotation
        model = apply_rotation(model, config={"hadamard_type": "random_hadamard"})

    Or directly::

        from auto_round.algorithms.transforms.hadamard import apply_rotation_transform
        model = apply_rotation_transform(model, config=RotationConfig(), need_calib=True)
    """

    def __init__(self, config: RotationConfig) -> None:
        super().__init__(config)

    @classmethod
    def from_config(cls, config: dict | RotationConfig) -> HadamardRotation:
        """Build a :class:`HadamardRotation` from a raw dict or :class:`RotationConfig`."""
        if isinstance(config, dict):
            config = RotationConfig.model_validate(config)
        return cls(config)

    def apply_to_model(
        self,
        model: torch.nn.Module,
        location: str = "weight",
        use_tqdm: bool = True,
        desc: str | None = None,
        data_type: str = "mx_fp",
        **kwargs: Any,
    ) -> torch.nn.Module:
        """Apply the Hadamard rotation to *model*.

        Args:
            model:           Target model; modified in-place.
            location:        ``"weight"`` (eager, fused into weights) or
                             ``"input"`` (activation-side, via forward hook).
            use_tqdm:        Show a progress bar while iterating modules.
            desc:            Custom progress-bar description.
            data_type:       Quantization data type (e.g. ``"mx_fp"``).
            **kwargs:        Reserved for future use.

        Returns:
            The mutated *model* with ``model._rotation_config`` set to the
            normalised :class:`RotationConfig` dict.
        """
        cfg = self.config

        # Dispatch by backend.  The transform backend (triton-fused per-Linear)
        # is implemented below; the inplace (QuaRot) backend is delegated to
        # :mod:`auto_round.algorithms.transforms.hadamard.inplace`.
        from auto_round.algorithms.transforms.hadamard.dispatcher import resolve_hadamard_backend

        backend = resolve_hadamard_backend(cfg, data_type)
        if backend == "inplace":
            import auto_round.envs as envs
            from auto_round.algorithms.transforms.hadamard.inplace import apply_rotation_transform as _inplace_apply

            # Resolve fuse flag: explicit > env var > default(False).
            fuse_online_to_weight = cfg.fuse_online_to_weight
            if cfg.fuse_online_to_weight is not None:
                fuse_online_to_weight = bool(cfg.fuse_online_to_weight)
            elif envs.AR_FUSE_ONLINE_ROTATION:
                fuse_online_to_weight = bool(envs.AR_FUSE_ONLINE_ROTATION)

            bs = cfg.block_size
            group_size = bs if (bs is not None and bs > 0) else None

            compute_device = kwargs.get("compute_device")
            model, _hooks = _inplace_apply(
                model,
                group_size=group_size,
                allow_online_rotation=cfg.allow_online_rotation,
                rotation_matrix=cfg.hadamard_type,
                fuse_online_to_weight=fuse_online_to_weight,
                compute_device=compute_device,
            )
            model._rotation_config = cfg
            return model

        # backend == "transform": original per-Linear triton-fused path.
        # Collect target modules.
        target_types = (torch.nn.Linear, QModuleBase)
        # Resolve the output head so non-standard names (e.g. ``embed_out``) are
        # skipped like ``lm_head``. No last-leaf fallback here: for objects
        # without an output head it would return an ordinary layer.
        head_name = get_lm_head_name(model, allow_fallback=False)
        rotated_names = set(getattr(model, ROTATED_MODULE_NAMES_ATTR, ()) or ())

        modules = [(name, module) for name, module in model.named_modules() if isinstance(module, target_types)]

        _desc = desc or f"Applying {cfg.hadamard_type} transforms"
        for name, module in tqdm.tqdm(modules, desc=_desc, disable=not use_tqdm):
            if name == head_name or "lm_head" in name:
                continue
            _apply_to_module(model, module, cfg, location, data_type)
            if location == "weight":
                rotated_names.add(name)

        # Store config on model for serialisation / downstream inspection.
        model._rotation_config = cfg
        # Record which layers could have been rotated (their weights are only
        # committed once a quantization wrapper runs) and that this backend ran.
        setattr(model, ROTATED_MODULE_NAMES_ATTR, frozenset(rotated_names))
        setattr(model, TRANSFORM_APPLIED_ATTR, True)
        return model

    # ------------------------------------------------------------------
    # Layer-wise (block-wise) rotation interface
    # ------------------------------------------------------------------
    #
    # The per-Linear ``transform`` backend fuses an independent Hadamard into
    # each Linear's weight/input; there is no cross-layer (residual-stream)
    # coupling, so applying it one decoder layer at a time is mathematically
    # identical to the full-model pass. That makes block-wise rotation a trivial
    # scoping of :meth:`apply_to_model` down to a single layer's sub-modules.
    #
    # The ``inplace`` / QuaRot backend rotates the shared residual stream and
    # therefore *couples* consecutive layers; it cannot be decomposed per-block,
    # so :attr:`supports_layerwise` reports ``False`` for it (clean fall back to
    # full-model rotation) and :meth:`prepare_layerwise` refuses it explicitly.

    @property
    def supports_layerwise(self) -> bool:
        """Hadamard supports layer-wise rotation for the per-Linear backend.

        The QuaRot ``inplace`` backend couples layers through the residual
        stream and cannot run per-block, so it reports ``False`` (the composer
        then falls back to full-model rotation).
        """
        cfg = self.config
        backend = getattr(cfg, "backend", "auto")
        hadamard_type = getattr(cfg, "hadamard_type", "") or ""
        return not (backend == "inplace" or "inplace" in hadamard_type)

    def prepare_layerwise(
        self,
        model: torch.nn.Module,
        data_type: str = "mx_fp",
        location: str = "weight",
        **kwargs: Any,
    ) -> HadamardRotation:
        """Prepare for per-block Hadamard rotation without touching weights.

        The per-Linear Hadamard needs no global pre-computation — matrices are
        built lazily inside :meth:`rotate_layer`. This only validates that the
        resolved backend is the per-Linear ``transform`` path and records the
        config on *model* (so serialization still works, since the model-level
        :meth:`apply_to_model` — which normally sets ``_rotation_config`` — is
        skipped in layer-wise mode).
        """
        from auto_round.algorithms.transforms.hadamard.dispatcher import resolve_hadamard_backend

        backend = resolve_hadamard_backend(self.config, data_type)
        if backend != "transform":
            raise NotImplementedError(
                "Layer-wise Hadamard rotation only supports the per-Linear 'transform' backend "
                f"(MXFP4 / NVFP4). Resolved backend={backend!r} for data_type={data_type!r}. "
                "Use full-model rotation (layerwise=False), or the inplace/QuaRot rotation path."
            )
        self._layerwise_location = location
        self._layerwise_data_type = data_type
        model._rotation_config = self.config
        self._layerwise_rotated_names: set[str] = set(getattr(model, ROTATED_MODULE_NAMES_ATTR, ()) or ())
        setattr(model, TRANSFORM_APPLIED_ATTR, True)
        return self

    def rotate_layer(
        self,
        layer: torch.nn.Module,
        layer_idx: int,
        **kwargs: Any,
    ) -> None:
        """Apply the per-Linear Hadamard to every target module inside *layer*."""
        cfg = self.config
        location = getattr(self, "_layerwise_location", "weight")
        data_type = getattr(self, "_layerwise_data_type", "mx_fp")
        target_types = (torch.nn.Linear, QModuleBase)
        prefix = getattr(layer, "global_name", None)
        rotated_names = getattr(self, "_layerwise_rotated_names", None)
        if rotated_names is None:
            rotated_names = self._layerwise_rotated_names = set()
        for name, module in layer.named_modules():
            if not isinstance(module, target_types):
                continue
            if "lm_head" in name:
                continue
            _apply_to_module(layer, module, cfg, location, data_type)
            rotated_names.add(f"{prefix}.{name}" if prefix and name else (name or prefix))

    def finalize_layerwise(self, model: torch.nn.Module) -> None:
        """Persist the layer-wise rotated-module registry on the model."""
        names = getattr(self, "_layerwise_rotated_names", None)
        if names is not None:
            setattr(model, ROTATED_MODULE_NAMES_ATTR, frozenset(names))

    # ------------------------------------------------------------------
    # SerializerMixin — Save side
    # ------------------------------------------------------------------

    def inject_buffers_on_layer(
        self,
        layer_name: str,
        qlayer: nn.Module,
        model: nn.Module,
    ) -> None:
        """No-op — Hadamard rotation does not use per-module buffers."""

    def inject_buffers_bulk(
        self,
        model: nn.Module,
        quantization_config: dict,
    ) -> None:
        """Write rotation_config into quantization_config for persistence."""
        config = getattr(model, "_rotation_config", None)
        if config is not None:
            cfg_dict = config.model_dump() if hasattr(config, "model_dump") else dict(config)
            quantization_config[self.config_key()] = cfg_dict

    def save_config(self, model: nn.Module, save_dir: str) -> None:
        """Persist rotation_config into config.json after model.save_pretrained()."""
        config = getattr(model, "_rotation_config", None)
        if config is None:
            return

        cfg_dict = config.model_dump() if hasattr(config, "model_dump") else dict(config)

        config_path = os.path.join(save_dir, "config.json")
        if not os.path.exists(config_path):
            logger.warning(f"[Hadamard] config.json not found at {save_dir}, cannot save rotation_config")
            return

        with open(config_path, "r", encoding="utf-8") as f:
            model_config = json.load(f)

        if "quantization_config" in model_config:
            model_config["quantization_config"][self.config_key()] = cfg_dict
        else:
            model_config[self.config_key()] = cfg_dict

        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(model_config, f, indent=2)

        logger.info(f"[Hadamard] Saved rotation_config to {config_path}")

    # ------------------------------------------------------------------
    # SerializerMixin — Load side
    # ------------------------------------------------------------------

    def preregister_buffers(self, model: nn.Module, config_dict: dict) -> int:
        """No-op — Hadamard rotation does not use per-module buffers."""
        return 0

    def rebuild_online(self, model: nn.Module) -> nn.Module:
        """No-op — Hadamard hooks are rebuilt via apply_rotation_hooks_from_config."""
        return model

    def has_rotation_buffers(self, module: nn.Module) -> bool:
        """Hadamard rotation does not inject buffers into modules."""
        return False

    @classmethod
    def config_key(cls) -> str:
        return "rotation_config"


# ---------------------------------------------------------------------------
# Module-level application helper
# ---------------------------------------------------------------------------


def _apply_to_module(
    model: torch.nn.Module,
    module: torch.nn.Module,
    config: RotationConfig,
    location: str,
    data_type: str = "mx_fp",
) -> None:
    """Apply the configured Hadamard transform to a single *module*."""
    if location == "input":
        _apply_input_transform(module, config, data_type)

    elif location == "weight":
        _apply_weight_transform(module, config)

    else:
        raise NotImplementedError(f"Unsupported transform location: {location!r}")


def _apply_input_transform(module: torch.nn.Module, config: RotationConfig, data_type: str = "mx_fp") -> None:
    """Register a forward pre-hook that applies the Hadamard to the input activation."""
    from auto_round.algorithms.transforms.hadamard.utils.matrix import multihead_matmul

    inp_transform = build_hadamard_transform(
        **config.model_dump(),
        location="input",
        inverse=True,
        device="cpu",
        precision=module.dtype if hasattr(module, "dtype") else None,
    )

    if config.hadamard_type != "random_hadamard":
        hadamard_weight = inp_transform.weight
    else:
        hadamard_weight = None

    if _triton_available(data_type):
        from auto_round.algorithms.transforms.hadamard.utils.triton.mxfp4 import mxfp4_forward_kernel_wrapper

        def _input_hook(self, args):
            x = args[0]
            orig_shape = x.shape
            orig_dtype = x.dtype
            x_flat = x.contiguous().flatten(end_dim=-2)
            w = hadamard_weight.to(orig_dtype) if hadamard_weight is not None else self.hadamard_matrix.T.to(orig_dtype)
            qdq_input, _ = mxfp4_forward_kernel_wrapper(x_flat, w)
            return qdq_input.reshape(orig_shape).to(orig_dtype)

        module.pre_dequantized_input = True
        module.register_forward_pre_hook(_input_hook, prepend=True)
    else:

        def _input_hook(self, args):
            x = args[0]
            ori_shape = x.shape
            orig_dtype = x.dtype
            if hadamard_weight is not None:
                x = x.view(-1, hadamard_weight.shape[0])
                return multihead_matmul(x, hadamard_weight.to(x.device).to(orig_dtype)).view(ori_shape).to(orig_dtype)
            else:
                x = x.view(-1, self.hadamard_matrix.shape[0])
                return multihead_matmul(x, self.hadamard_matrix.T.to(orig_dtype)).view(ori_shape).to(orig_dtype)

        module.pre_dequantized_input = False
        module.register_forward_pre_hook(_input_hook, prepend=True)


def _apply_weight_transform(
    module: torch.nn.Module,
    config: RotationConfig,
) -> None:
    """Fuse or patch the Hadamard rotation into the weight of *module*."""
    from auto_round.algorithms.transforms.hadamard.patch import (
        patch_quantlinear,
        patch_wrapperlinear_to_apply_transform,
        patch_wrapperwalayer_forward_to_apply_transform,
    )
    from auto_round.algorithms.transforms.teq.protocol import set_teq_equivalent_transforms

    assert hasattr(module, "weight"), "Weight transform requires module to have a 'weight' attribute"

    w_transform = build_hadamard_transform(
        **config.model_dump(),
        location="weight",
        device=module.weight.device,
    )

    # For random Hadamard, save the matrix as a submodule for serialisation.
    if config.hadamard_type == "random_hadamard":
        from auto_round.algorithms.transforms.hadamard.patch import patch_quantlinear as _patch_ql

        # ``patch_quantlinear`` reads the per-layer protocol when packing, so
        # registration can happen after both transform sides are published.
        # Do not capture this first layer's random matrix in a class-level
        # closure: each layer needs its own matrix.

    # Patch WrapperLinear and WrapperWALayer so the transform is applied
    # during calibration tuning.
    inp_transform = build_hadamard_transform(
        **config.model_dump(),
        location="input",
        inverse=True,
        device=module.weight.device,
        precision=module.weight.dtype,
    )

    # The final AutoRound wrapper and TEQ's temporary fake-QDQ wrapper must
    # see the identical per-layer rotation pair.  This is metadata rather than
    # a registered submodule, so it neither changes model topology nor leaks
    # calibration-only transform tensors into exported state dicts.
    set_teq_equivalent_transforms(module, weight=w_transform, input=inp_transform)

    patch_wrapperlinear_to_apply_transform(w_transform, inp_transform)
    patch_wrapperwalayer_forward_to_apply_transform(inp_transform)
    if config.hadamard_type == "random_hadamard":
        _patch_ql(w_transform)


# ---------------------------------------------------------------------------
# Convenience one-shot function
# ---------------------------------------------------------------------------


def apply_rotation_transform(
    model: torch.nn.Module,
    config: str | dict | RotationConfig | None,
    location: str = "weight",
    use_tqdm: bool = True,
    desc: str | None = None,
    data_type: str = "mx_fp",
) -> torch.nn.Module:
    """Apply a Hadamard rotation to *model*.

    This is the main public entry point when you only want Hadamard (rather
    than the polymorphic :func:`~auto_round.algorithms.transforms.apply_rotation`).

    Args:
        model:            Target model.
        config:           One of: :class:`RotationConfig`, ``dict``, ``str``
                          shorthand, or ``None`` (no-op).
        location:         ``"weight"`` or ``"input"``.
        use_tqdm:         Show progress bar.
        desc:             Custom progress-bar label.
        data_type:        Quantization data type (e.g. ``"mx_fp"``).

    Returns:
        The transformed model.
    """
    normalised = normalize_rotation_config(config)
    if not normalised:
        return model
    rotation = HadamardRotation.from_config(normalised)
    return rotation.apply_to_model(
        model,
        location=location,
        use_tqdm=use_tqdm,
        desc=desc,
        data_type=data_type,
    )
