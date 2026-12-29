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

from collections.abc import Callable
from functools import partial
from typing import Any

import torch

from auto_round.export.base import BackendDataType, OutputFormat, _check_divisible_by_32
from auto_round.export.formats.awq.format import AutoAWQFormat
from auto_round.export.formats.gptq.format import AutoGPTQFormat
from auto_round.export.formats.mlx.format import MLXFormat
from auto_round.logger import logger
from auto_round.schemes import QuantizationScheme


@OutputFormat.register("auto_round")
@OutputFormat.register("auto_round:auto_awq")
@OutputFormat.register("auto_round:llm_compressor")
@OutputFormat.register("auto_round:gptqmodel", "auto_round:auto_gptq")
@OutputFormat.register("auto_round:fp8")
@OutputFormat.register("auto_round:mlx")
class AutoRoundFormat(OutputFormat):
    support_schemes = [
        "W4A16",
        "W4A16_MIXED",
        "W2A16",
        "W3A16",
        "W5A16",
        "W6A16",
        "W7A16",
        "W8A16",
        "MXFP4",
        "MXFP8",
        "NVFP4",
        "NVFP4_E5M3",
        "NVFP4_E5M3_GS",
        "FPW8A16",
        "W2A16G64",
        "W2A16G32",
        "FP8_STATIC",
        "BF16",
        "FP8_BLOCK",
        "MXINT4",
    ]
    format_name = "auto_round"

    def __init__(self, format: str, scheme: QuantizationScheme, ctx: Any):
        self._packing_data_type = scheme.data_type
        self.output_format = "auto_round"
        self.backend = None

        if format == "auto_round":
            if scheme.sym and "int" in scheme.data_type and "mx" not in scheme.data_type:
                self.backend = AutoGPTQFormat("auto_round:auto_gptq", scheme, ctx)
            elif scheme.bits == 4 and not scheme.sym and "int" in scheme.data_type:
                if ctx.layer_config is None:
                    enable_awq = True
                else:
                    enable_awq = all(
                        config["bits"] == scheme.bits or config["bits"] >= 16 for config in ctx.layer_config.values()
                    )
                if enable_awq:
                    self.backend = AutoAWQFormat("auto_round:auto_awq", scheme, ctx)
            elif (
                scheme.is_nv_fp()
                or scheme.is_mx_fp()
                or scheme.data_type == BackendDataType.NVFP4_E5M3.value
                or scheme.data_type == BackendDataType.NVFP4_E5M3_GS.value
                or (scheme.is_mx_int() and scheme.bits == 4)  # only add mx_int4 now
            ):
                self.backend = AutoRoundFormat(scheme.data_type, scheme, ctx)
            elif scheme.is_act_static():  # static wfp8afp8
                self.backend = AutoRoundFormat(BackendDataType.FP8_STATIC.value, scheme, ctx)
            elif scheme.data_type.startswith("fp") and scheme.bits == 8 and scheme.act_bits >= 16:  # woq fp8
                self.backend = AutoRoundFormat(BackendDataType.FP8.value, scheme, ctx)
            elif scheme.data_type.startswith("fp") and scheme.bits == 8 and isinstance(scheme.group_size, tuple):
                self.backend = AutoRoundFormat("auto_round:fp8", scheme, ctx)
            elif scheme.act_bits < 16:
                raise ValueError(
                    "AutoRound format does not support exporting "
                    "for the current quantization configuration, "
                    "please change to `fake` format for research purpose"
                )
        # for auto_round:fp8_static, auto_round:nv_fp etc.
        elif not format.startswith("auto_round"):
            if format == "mlx":
                self.backend = MLXFormat("mlx", scheme, ctx)
            elif format.upper() not in list(BackendDataType.__members__.keys()) and format not in {
                BackendDataType.NVFP4_E5M3.value,
                BackendDataType.NVFP4_E5M3_GS.value,
            }:
                raise KeyError(f"Unsupported backend format auto_round:{format}, please check")
            else:
                self.output_format = f"auto_round:{format}"
                self.backend = None
        elif format == "auto_round:mlx":
            self.backend = MLXFormat("mlx", scheme, ctx)
        else:
            backend = format.split(":")[1] if ":" in format else None
            self.backend = self._format_list.get(backend)(format, scheme, ctx) if backend else None

        if self.backend is not None:
            self.support_schemes = self.backend.support_schemes

    def check_and_reset_format(self, scheme: QuantizationScheme, ctx: Any):
        layer_config, quant_block_list = ctx.layer_config, ctx.quant_block_list
        if self.backend is not None:
            new_format, scheme, layer_config, quant_block_list = self.backend.check_and_reset_format(scheme, ctx)
            ctx.layer_config, ctx.quant_block_list = layer_config, quant_block_list
            self.backend = (
                OutputFormat._format_list[new_format](new_format, scheme, ctx) if new_format else self.backend
            )

        if scheme.act_bits <= 8:
            if scheme.is_act_standard_fp() and not scheme.act_dynamic:
                if (
                    scheme.act_group_size != 0
                    and not scheme.act_dynamic
                    and self.get_backend_name() == f"auto_round:{BackendDataType.FP8.value}"
                ):
                    logger.warning(
                        f"Please note that quantize activation with act_group_size={scheme.act_group_size}"
                        " may result in failure to export or import normally."
                    )
        if self.backend is None:
            layer_config = _check_divisible_by_32(
                scheme,
                ctx.model,
                layer_config,
                is_mllm=getattr(ctx, "mllm", False),
                quant_nontext_module=getattr(ctx, "quant_nontext_module", False),
                quant_block_list=getattr(ctx, "quant_block_list", None),
            )
        return None, scheme, layer_config, quant_block_list

    def _implementation(self):
        """Select packing and checkpoint writing together; metadata is resolved separately."""
        backend = self.get_backend_name()
        if backend in (
            f"auto_round:{BackendDataType.NVFP4_E5M3.value}",
            f"auto_round:{BackendDataType.NVFP4_E5M3_GS.value}",
        ):
            from auto_round.export.formats.autoround.float import save_checkpoint
            from auto_round.export.formats.compressed_tensors.float import pack_layer

            metadata_backend = "auto_round:llm_compressor_nvfp4_e5m3"
            if backend == f"auto_round:{BackendDataType.NVFP4_E5M3_GS.value}":
                metadata_backend += "_gs"
            return pack_layer, save_checkpoint, metadata_backend
        if any(
            kind in backend
            for kind in (BackendDataType.MX_FP.value, BackendDataType.NV_FP.value, BackendDataType.MX_INT.value)
        ):
            from auto_round.export.formats.autoround.float import pack_layer, save_checkpoint

            metadata_backend = "auto_round" if BackendDataType.MX_INT.value in backend else "auto_round:llm_compressor"
            return partial(pack_layer, backend=backend), save_checkpoint, metadata_backend
        if backend in ("auto_round:fp8", "auto_round:fp8_static"):
            from auto_round.export.formats.autoround.fp8 import pack_layer, save_checkpoint

            return partial(pack_layer, data_type=getattr(self, "_packing_data_type", "fp8")), save_checkpoint, backend
        from auto_round.export.formats.autoround.integer import pack_layer, save_checkpoint

        return partial(pack_layer, backend=backend), save_checkpoint, backend

    def pack_layer(self, layer_name, model, device=None, **kwargs):
        if self.backend is not None:
            return self.backend.pack_layer(layer_name, model, device=device, **kwargs)
        pack, _, _ = self._implementation()
        return pack(layer_name, model, device=device)

    def save_quantized(
        self,
        output_dir: str,
        model: torch.nn.Module = None,
        tokenizer: Callable | None = None,
        layer_config: dict | None = None,
        inplace: bool = True,
        device: str | torch.device = "cpu",
        serialization_dict: dict | None = None,
        **kwargs,
    ) -> torch.nn.Module:
        if self.backend is not None:
            extra_kwargs = {}
            if isinstance(self.backend, MLXFormat):
                extra_kwargs["autoround_format"] = True
            return self.backend.save_quantized(
                output_dir=output_dir,
                model=model,
                tokenizer=tokenizer,
                layer_config=layer_config,
                inplace=inplace,
                device=device,
                serialization_dict=serialization_dict,
                **extra_kwargs,
                **kwargs,
            )
        pack, save_checkpoint, backend = self._implementation()
        # The serialized activation scheme controls the packing_format metadata,
        # while the selected writer and packing implementation remain paired.
        if self.get_backend_name() in ("auto_round:fp8", "auto_round:fp8_static"):
            metadata = serialization_dict or {}
            backend = "auto_round:fp8_static" if metadata.get("act_bits", 16) == 8 else None
        return save_checkpoint(
            output_dir=output_dir,
            model=model,
            tokenizer=tokenizer,
            layer_config=layer_config,
            inplace=inplace,
            device=device,
            backend=backend,
            serialization_dict=serialization_dict,
            _pack_layer=pack,
            **kwargs,
        )
