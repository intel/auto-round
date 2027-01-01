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

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Union

import torch

from auto_round.auto_scheme.utils import compute_avg_bits_for_scheme
from auto_round.compressors.utils import gguf_type_fallback
from auto_round.export.formats.gguf.config import GGUF_INNER_CONFIG
from auto_round.logger import logger
from auto_round.schemes import QuantizationScheme
from auto_round.utils import get_layer_features, get_module


@dataclass
class AutoScheme:
    avg_bits: float | list[float]
    options: str | list[QuantizationScheme | str] | tuple[QuantizationScheme | str, ...]
    shared_layers: Iterable[Iterable[str]] | None = None
    method: str = "default"
    ignore_scale_zp_bits: bool = False
    batch_size: int | None = None
    nsamples: int | None = None
    seqlen: int | None = None
    dataset: str | None = None  # Import Notice no comma for each item
    device_map: str | torch.device | int | dict | None = None
    enable_torch_compile: bool | None = None
    low_gpu_mem_usage: bool = True
    low_cpu_mem_usage: bool = True
    trust_remote_code: bool = False
    # Share one scheme across vLLM-fused projections (q/k/v, MLA q_a/kv_a,
    # gate/up) by default for non-GGUF schemes: a fused serving kernel can only
    # apply a single scheme, so mixed bits there are not servable. GGUF stores
    # projections as separate tensors rather than fused kernels, so it defaults
    # to False. Set explicitly to True/False (or export
    # AR_DISABLE_DEFAULT_SHARED_LAYERS=1) to override.
    # Declared last so positional construction keeps its historical meaning.
    default_shared_layers: bool | None = None
    loss_type: str | None = None
    top_k: int | None = None
    _default_shared_layers_explicit: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self):
        from auto_round import envs

        if self.loss_type is None:
            self.loss_type = envs.AR_AUTO_SCHEME_LOSS
        self.loss_type = self.loss_type.strip().lower()
        if self.loss_type not in ("ce", "reverse_kl", "topk_kl"):
            raise ValueError("loss_type must be one of ('ce', 'reverse_kl', 'topk_kl')")
        if self.top_k is None:
            self.top_k = envs.AR_AUTO_SCHEME_TOPK
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {self.top_k!r}")

        if isinstance(self.options, str):
            options = self.options.upper().replace(" ", "")
            self.options = options.split(",")
        self.options = self._deduplicate_options(self.options)

        if self.default_shared_layers is None:
            self._default_shared_layers_explicit = False
            self.default_shared_layers = not self._is_gguf_options(self.options)
        else:
            self._default_shared_layers_explicit = True
            self.default_shared_layers = bool(self.default_shared_layers)

    @staticmethod
    def _is_gguf_options(options: Iterable[Union["QuantizationScheme", str]]) -> bool:
        """Return True if any candidate option targets GGUF."""
        from auto_round.schemes import QuantizationScheme, get_gguf_scheme

        for opt in options:
            if isinstance(opt, str) and opt.strip().upper().startswith("GGUF"):
                return True
            if isinstance(opt, QuantizationScheme) and bool(get_gguf_scheme(opt)):
                return True
        return False

    @staticmethod
    def _deduplicate_options(
        options: list[Union["QuantizationScheme", str]],
    ) -> list[Union["QuantizationScheme", str]]:
        """Remove options that resolve to the same quantization scheme.

        For example, GGUF:Q4_K_S and GGUF:Q4_K_M share identical quantization
        parameters (bits, group_size, sym, data_type, super_bits, super_group_size)
        so only the first one is kept.
        """
        from auto_round.schemes import QuantizationScheme, preset_name_to_scheme

        seen_schemes: list[QuantizationScheme] = []
        unique_options = []

        for opt in options:
            if isinstance(opt, str):
                try:
                    scheme = preset_name_to_scheme(opt.upper())
                except KeyError:
                    unique_options.append(opt)
                    continue
            elif isinstance(opt, QuantizationScheme):
                scheme = opt
            else:
                unique_options.append(opt)
                continue

            if any(scheme == s for s in seen_schemes):
                logger.info("AutoScheme: removed duplicate option '%s' (same scheme already present).", opt)
                continue
            seen_schemes.append(scheme)
            unique_options.append(opt)

        return unique_options


class GenScheme:
    """Generate and validate quantization schemes for model layers."""

    def __init__(
        self,
        auto_scheme: AutoScheme,
        model: torch.nn.Module,
        quant_layer_names: Iterable[str],
        fixed_layer_scheme: dict[str, dict],
        dataset: str = "pile-10k",
        device_map: str | torch.device | int | dict | None = None,
        tokenizer=None,
        enable_torch_compile=True,
        processor=None,
        export_format: str | None = None,
    ):
        self.auto_scheme = auto_scheme
        # Export-format context for the generation-time 8-bit-asym policy: the
        # compressor passes the format the run actually saves with (including
        # one supplied only to quantize_and_save). The AR_ALLOW_W8_ASYM env
        # opt-in is read at the policy gate itself.
        self.export_format = export_format
        # Upstream unconditionally forced low_cpu_mem_usage=False here
        # (commit 0c9c5b1d, "reduce memory consumption... for gguf") because of an
        # acknowledged bug for mixed INT4/INT8 schemes under the old OffloadManager-
        # based streaming path (see an earlier commit's "low_cpu_mem_usage: bool =
        # False # TODO bug for INT4 INT8 mixed bug"). We don't use that old path at
        # all -- see delta_loss.py's materialize_module/free_module-based streaming,
        # gated on this same flag -- so the bug that motivated disabling it doesn't
        # apply here.
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor
        self.quant_layer_names = quant_layer_names
        self.fixed_layer_scheme = fixed_layer_scheme
        self.dataset = dataset
        self.device_map = device_map if self.auto_scheme.device_map is None else self.auto_scheme.device_map
        self.enable_torch_compile = (
            enable_torch_compile
            if self.auto_scheme.enable_torch_compile is None
            else self.auto_scheme.enable_torch_compile
        )
        self.min_avg_bit, self.max_avg_bit, self.min_avg_bit_scheme = self.compute_avg_bit_range()
        self._check_configs()

    def _check_configs(self) -> None:
        """Validate auto_scheme configuration and ensure avg_bits target is valid."""
        if isinstance(self.model, torch.nn.Module) and self.tokenizer is None:
            raise ValueError("tokenizer must not be None if model is nn.Module")

        if not isinstance(self.dataset, str):
            raise TypeError("`dataset` must be a string, got {type(self.dataset).__name__}.")

        targets = (
            self.auto_scheme.avg_bits if isinstance(self.auto_scheme.avg_bits, list) else [self.auto_scheme.avg_bits]
        )
        if not targets:
            raise ValueError("`avg_bits` must not be an empty list.")

        min_avg_bit = self.min_avg_bit
        max_avg_bit = self.max_avg_bit
        normalized_targets = []
        for target in targets:
            logger.info("Average bits range: [%.3f, %.3f], target = %.3f", min_avg_bit, max_avg_bit, target)
            if abs(target - min_avg_bit) < 1e-3:
                target = min_avg_bit
            elif abs(target - max_avg_bit) < 1e-3:
                target = max_avg_bit
            normalized_targets.append(target)

            if not (min_avg_bit <= target <= max_avg_bit):
                details = ", ".join(f"{opt}={bits:.3f}" for opt, bits in getattr(self, "_option_avg_bits", []))
                hint = (
                    "Provide at least one option whose avg_bits is <= target and one whose avg_bits is >= target. "
                    "Note that layers fixed to high-precision (e.g. lm_head/embed kept at bf16) "
                    "inflate the lower bound; use `quant_lm_head=True`/adjust `layer_config`/`ignore_layers` if needed."
                )
                raise ValueError(
                    f"Target avg_bits={target:.3f} is outside the achievable range "
                    f"[{min_avg_bit:.3f}, {max_avg_bit:.3f}] for options={list(self.auto_scheme.options)} "
                    f"(per-option avg_bits: {details}). {hint}"
                )

        self.auto_scheme.avg_bits = (
            normalized_targets if isinstance(self.auto_scheme.avg_bits, list) else normalized_targets[0]
        )

    def get_layer_config(self) -> dict[str, dict] | dict[float, dict[str, dict]]:
        method_name = self.auto_scheme.method
        from auto_round import auto_scheme

        method_func = auto_scheme.AUTO_SCHEME_METHODS[method_name]
        if self.auto_scheme.low_gpu_mem_usage:
            self.enable_torch_compile = False

        target_bits = self.auto_scheme.avg_bits
        if not isinstance(target_bits, list):
            return self._get_layer_config(method_func)

        layer_configs = {}
        try:
            for target_bit in target_bits:
                self.auto_scheme.avg_bits = target_bit
                layer_configs[target_bit] = self._get_layer_config(method_func)
        finally:
            self.auto_scheme.avg_bits = target_bits
        return layer_configs

    def _get_layer_config(self, method_func) -> dict[str, dict]:
        layer_config = method_func(
            self.auto_scheme,
            self.model,
            self.quant_layer_names,
            self.fixed_layer_scheme,
            self.dataset,
            self.tokenizer,
            device_map=self.device_map,
            enable_torch_compile=self.enable_torch_compile,
            low_gpu_mem_usage=self.auto_scheme.low_gpu_mem_usage,
            min_avg_bit_scheme=self.min_avg_bit_scheme,
            processor=self.processor,
            export_format=self.export_format,
        )
        layer_config = self.fallback_gguf_layer_config(layer_config)
        return layer_config

    def fallback_gguf_layer_config(self, layer_config: dict[str, dict]) -> dict[str, dict]:
        """
        Apply fallback configurations for GGUF quantized layers when the current
        layer configuration is incompatible with input feature alignment.

        Args:
            layer_config (dict[str, dict]): Mapping from layer name to its quantization scheme.

        Returns:
            dict[str, dict]: Updated layer configuration with applied fallbacks if necessary.
        """
        for name, scheme in layer_config.items():
            if scheme.get("super_bits") is None:
                continue  # Skip non-GGUF k-quant layers

            layer = get_module(self.model, name)
            input_features, out_features = get_layer_features(layer)
            if input_features is None:
                continue
            if input_features % 256 == 0 or isinstance(layer, torch.nn.Embedding):
                continue

            # Determine fallback quantization type
            if input_features % 256 != 0 and input_features % 32 != 0:
                new_type = "gguf:bf16"
            elif input_features % 256 != 0:
                bits = scheme["bits"]
                prefix_idx = 0 if scheme["sym"] else 1
                new_type = f"gguf:q{bits}_" + f"{prefix_idx}"
                if new_type not in GGUF_INNER_CONFIG:
                    new_type = f"gguf:q{bits}_" + f"{1 - prefix_idx}"
                    if new_type not in GGUF_INNER_CONFIG:
                        current_type = f"gguf:q{bits}_k"
                        new_type = gguf_type_fallback(current_type)

            # Apply fallback configuration
            target_config = GGUF_INNER_CONFIG[new_type]
            for key in scheme.keys():
                if key in target_config:
                    scheme[key] = target_config[key]

            logger.warning(f"Fallback applied: {name} → {new_type}")

        return layer_config

    def compute_avg_bit_range(self) -> tuple[float, float, str | QuantizationScheme]:
        """Compute the min and max average bitwidths among candidate quantization options."""
        avg_bits = [
            compute_avg_bits_for_scheme(
                self.model,
                self.quant_layer_names,
                self.fixed_layer_scheme,
                option,
                self.auto_scheme.ignore_scale_zp_bits,
            )[0]
            for option in self.auto_scheme.options
        ]
        # Cache per-option avg bits so log/error messages can reference them.
        self._option_avg_bits = list(zip(list(self.auto_scheme.options), avg_bits))
        for opt, bits in self._option_avg_bits:
            logger.info("AutoScheme option %s -> avg_bits=%.4f", opt, bits)
        min_avg_bit, max_avg_bit = min(avg_bits), max(avg_bits)
        min_avg_bit_scheme = self.auto_scheme.options[avg_bits.index(min_avg_bit)]
        return min_avg_bit, max_avg_bit, min_avg_bit_scheme
