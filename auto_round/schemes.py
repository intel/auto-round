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
import copy
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import TYPE_CHECKING, Any, Union

import torch

from auto_round.logger import logger

GGUF_SCHEME_FACTS: dict[str, dict] = {
    "gguf:q4_0": {
        "bits": 4,
        "act_bits": 16,
        "group_size": 32,
        "sym": True,
        "data_type": "int",
        "super_bits": None,
        "super_group_size": None,
    },
    "gguf:q4_1": {
        "bits": 4,
        "act_bits": 16,
        "group_size": 32,
        "sym": False,
        "data_type": "int_asym_float_zp",
        "super_bits": None,
        "super_group_size": None,
    },
    "gguf:q5_0": {
        "bits": 5,
        "act_bits": 16,
        "group_size": 32,
        "sym": True,
        "data_type": "int",
        "super_bits": None,
        "super_group_size": None,
    },
    "gguf:q5_1": {
        "bits": 5,
        "act_bits": 16,
        "group_size": 32,
        "sym": False,
        "data_type": "int_asym_float_zp",
        "super_bits": None,
        "super_group_size": None,
    },
    "gguf:q8_0": {
        "bits": 8,
        "act_bits": 16,
        "group_size": 32,
        "sym": True,
        "data_type": "int",
        "super_bits": None,
        "super_group_size": None,
    },
    "gguf:q2_k": {
        "bits": 2,
        "act_bits": 16,
        "group_size": 16,
        "sym": False,
        "data_type": "int_asym_dq",
        "super_bits": 4,
        "super_group_size": 16,
    },
    "gguf:q3_k": {
        "bits": 3,
        "act_bits": 16,
        "group_size": 16,
        "sym": True,
        "data_type": "int_sym_dq",
        "super_bits": 6,
        "super_group_size": 16,
    },
    "gguf:q4_k": {
        "bits": 4,
        "act_bits": 16,
        "group_size": 32,
        "sym": False,
        "data_type": "int_asym_dq",
        "super_bits": 6,
        "super_group_size": 8,
    },
    "gguf:q5_k": {
        "bits": 5,
        "act_bits": 16,
        "group_size": 32,
        "sym": False,
        "data_type": "int_asym_dq",
        "super_bits": 6,
        "super_group_size": 8,
    },
    "gguf:q6_k": {
        "bits": 6,
        "act_bits": 16,
        "group_size": 16,
        "sym": True,
        "data_type": "int_sym_dq",
        "super_bits": 8,
        "super_group_size": 16,
    },
    "gguf:bf16": {
        "bits": 16,
        "act_bits": 16,
        "group_size": None,
        "sym": True,
        "data_type": "int_sym_dq",
        "super_bits": None,
        "super_group_size": None,
    },
}
GGUF_SCHEME_FACTS["gguf:fp16"] = GGUF_SCHEME_FACTS["gguf:bf16"]

GGUF_PRESET_ALIASES: dict[str, str] = {
    "gguf:q4_0": "gguf:q4_0",
    "gguf:q4_1": "gguf:q4_1",
    "gguf:q5_0": "gguf:q5_0",
    "gguf:q5_1": "gguf:q5_1",
    "gguf:q2_k_s": "gguf:q2_k",
    "gguf:q2_k_mixed": "gguf:q2_k",
    "gguf:q3_k_s": "gguf:q3_k",
    "gguf:q3_k_m": "gguf:q3_k",
    "gguf:q3_k_l": "gguf:q3_k",
    "gguf:q4_k_s": "gguf:q4_k",
    "gguf:q4_k_m": "gguf:q4_k",
    "gguf:q5_k_s": "gguf:q5_k",
    "gguf:q5_k_m": "gguf:q5_k",
    "gguf:q6_k": "gguf:q6_k",
    "gguf:q8_0": "gguf:q8_0",
}

from auto_round.utils import SUPPORTED_DTYPES, contain_any_mm_keys, infer_bits_by_data_type

__all__ = [
    "GGUF_PRESET_ALIASES",
    "GGUF_SCHEME_FACTS",
    "BackendDataType",
    "QuantizationScheme",
    "get_gguf_scheme",
    "is_mx_fp",
    "is_mx_int",
    "is_nv_fp",
    "is_standard_fp",
    "preset_name_to_scheme",
]

if TYPE_CHECKING:
    from auto_round.auto_scheme.gen_auto_scheme import AutoScheme


class BackendDataType(str, Enum):
    STANDARD_FP = "fp"
    MX_FP = "mx_fp"
    NV_FP = "nv_fp"
    MX_INT = "mx_int"
    FP8_STATIC = "fp8_static"
    FP8 = "fp8"


# --- data_type string classifiers (single authority) ------------------------
# These classify a raw data_type / backend string (e.g. "mx_fp4", "nv_fp",
# "fp8_static"). They are the one place the substring rules live: both the
# ``QuantizationScheme.is_*`` methods and ``compressors.utils`` (which re-exports
# them for its many string call sites) delegate here, so there is no duplicate
# copy of the "what makes a dtype mx_fp/nv_fp/..." logic.


def is_mx_fp(backend: str) -> bool:
    return BackendDataType.MX_FP in backend.lower()


def is_nv_fp(backend: str) -> bool:
    return BackendDataType.NV_FP in backend.lower()


def is_mx_int(backend: str) -> bool:
    return BackendDataType.MX_INT in backend.lower()


def is_nvfp4_e5m3_gs(backend: str) -> bool:
    """NVFP4 E5M3 with per-tensor global scale (``nvfp4_v2_gs`` / ``nvfp4_v2_with_static_gs``)."""
    backend = backend.lower()
    return "nvfp4_v2" in backend and backend.endswith("_gs")


def is_nvfp4_e5m3_family(backend: str) -> bool:
    return "nvfp4_v2" in backend.lower()


def needs_nvfp_global_scale(backend: str) -> bool:
    """Whether the data type uses NVFP-style per-tensor weight/input global scales."""
    return is_nv_fp(backend) or is_nvfp4_e5m3_gs(backend)


def is_standard_fp(backend: str) -> bool:
    backend = backend.lower()
    return BackendDataType.STANDARD_FP in backend and not is_mx_fp(backend) and not is_nv_fp(backend)


@dataclass
class QuantizationScheme:
    bits: int = 4
    group_size: int = 128
    sym: bool = True
    data_type: str = "int"
    act_bits: int | None = None
    act_group_size: int | None = None
    act_sym: bool | None = None
    act_data_type: str | None = None
    act_dynamic: bool | None = None
    super_bits: int | None = None
    super_group_size: int | None = None
    rotation_config: dict | None = None

    @staticmethod
    def _is_valid_group_size(gs) -> bool:
        """Return True if gs is a valid group_size value.

        Accepts -1 (per-channel), 0 (per-tensor), a positive integer,
        or a tuple/list of such values (e.g. (128, 128) for block-wise FP8).
        """
        if isinstance(gs, (tuple, list)):
            return all(QuantizationScheme._is_valid_group_size(g) for g in gs)
        return gs == -1 or gs >= 0

    def validate(self) -> None:
        """Checks if the configurations are valid.

        Raises:
        ValueError, TypeError: If any of the configurations are invalid.
        """
        if self.bits is not None and self.bits <= 0:
            raise ValueError("`bits` must be positive")
        if self.act_bits is not None and self.act_bits <= 0:
            raise ValueError("`act_bits` must be positive")
        if self.group_size is not None and not self._is_valid_group_size(self.group_size):
            raise ValueError(
                "`group_size` must be -1 (per channel), 0 (per-tensor), a positive integer, "
                "or a tuple thereof (e.g. (128, 128) for block-wise quantization)"
            )
        if isinstance(self.act_group_size, (tuple, list)):
            raise ValueError(
                "`act_group_size` must be -1 (per channel), 0 (per-tensor), or a positive integer, not a tuple."
            )
        if self.act_group_size is not None and not self._is_valid_group_size(self.act_group_size):
            raise ValueError(
                "`act_group_size` must be -1 (per channel), 0 (per-tensor), a positive integer, " "or a tuple thereof"
            )
        # Block-wise (tuple group_size) is only valid for fp8 weight quantization
        if isinstance(self.group_size, (tuple, list)):
            if not (self.data_type.startswith("fp") and self.bits == 8):
                raise ValueError(
                    "Block-wise quantization (tuple group_size) only supports fp8 weight quantization, "
                    f"but got data_type='{self.data_type}', bits={self.bits}."
                )
            if not (self.act_dynamic and self.act_data_type.startswith("fp") and self.act_bits == 8):
                raise NotImplementedError(
                    "Block-wise fp8 weight quantization only supports dynamic fp8 activation quantization. "
                    f"Got act_dynamic={self.act_dynamic}, act_data_type='{self.act_data_type}', "
                    f"act_bits={self.act_bits}."
                )
        # Reset the default value of super_bits and super_group_size
        if self.data_type is not None and self.bits is not None and self.data_type.endswith("_dq"):
            from auto_round.export.formats.gguf.config import GGUF_INNER_CONFIG

            gguf_config = GGUF_INNER_CONFIG[f"gguf:q{self.bits}_k"]
            self.super_bits = gguf_config.get("super_bits", None) if self.super_bits is None else self.super_bits
            self.super_group_size = (
                gguf_config.get("super_group_size", None) if self.super_group_size is None else self.super_group_size
            )

        if (
            self.data_type is not None
            and self.act_data_type is not None
            and self.is_act_quantize()
            and (not self.is_act_nv_fp() or "static_gs" not in self.act_data_type)
            and not is_nvfp4_e5m3_family(self.act_data_type or "")
            and not self.is_act_mx_fp()
            and not self.is_dynamic_wint8aint8()
            and not self.is_static_afp8()
        ):
            logger.warning_once(
                "activation quantization is an experimental feature with limited support and a complex API. "
                "And please save the quantized model to fake format as real deployment is not supported currently"
            )
        # For block-wise group_size (tuple), skip the scalar-only warnings
        scalar_gs = self.group_size if not isinstance(self.group_size, (tuple, list)) else None
        if self.is_mx_fp() and scalar_gs != 32:
            logger.warning_once("dtype mx_fp should only support group_size of 32 in real deployment")
        if self.is_nv_fp() and scalar_gs != 16:
            logger.warning_once("dtype nv_fp should only support group_size of 16 in real deployment")

    @classmethod
    def empty(cls):
        return cls(**{field.name: None for field in fields(cls)})

    @classmethod
    def from_dict(cls, config: dict):
        field_names = {f.name for f in fields(cls)}
        filtered_config = {k: v for k, v in config.items() if k in field_names}
        return cls(**filtered_config)

    def to_dict(self) -> dict:
        return asdict(self)

    def copy(self):
        return copy.deepcopy(self)

    def update_from_dict(self, config: dict) -> None:
        for key, value in config.items():
            if key in self.get_attributes():
                setattr(self, key, value)

    @classmethod
    def get_attributes(cls: "QuantizationScheme") -> list[str]:
        return [field.name for field in fields(cls)]

    def __getitem__(self, key: str):
        if key not in self.get_attributes():
            raise KeyError(f"{key} is not a valid attribute")
        return getattr(self, key)

    def __setitem__(self, key: str, value: None | int | str):
        if key not in self.get_attributes():
            raise KeyError(f"{key} is not a valid attribute")
        setattr(self, key, value)

    def items(self):
        return ((field, getattr(self, field)) for field in self.get_attributes())

    def keys(self):
        return self.get_attributes()

    def values(self):
        return (getattr(self, field) for field in self.get_attributes())

    def get(self, key: str, default=None):
        if key not in self.get_attributes():
            return default
        res = getattr(self, key)
        # In case the attribute is explicitly set to None, return default
        if res is None:
            return default
        return getattr(self, key)

    def __eq__(self, other: "QuantizationScheme") -> bool:
        if not isinstance(other, QuantizationScheme):
            return False
        skip_act_check = False
        self_act_bits = 16 if self.act_bits is None else self.act_bits
        other_act_bits = 16 if other.act_bits is None else other.act_bits
        if self_act_bits == other_act_bits and other_act_bits >= 16:
            skip_act_check = True

        for field in self.get_attributes():
            if skip_act_check and field.startswith("act_"):
                continue
            self_val = getattr(self, field)
            other_val = getattr(other, field)
            # Treat None and empty dict as equivalent for dict fields like rotation_config
            if self_val != other_val:
                if isinstance(self_val, dict) and not self_val and other_val is None:
                    continue
                if isinstance(other_val, dict) and not other_val and self_val is None:
                    continue
                return False
        return True

    # --- classification predicates (single authority, see D1) ---

    def is_standard_fp(self) -> bool:
        return self.data_type is not None and is_standard_fp(self.data_type)

    def is_mx_fp(self) -> bool:
        return self.data_type is not None and is_mx_fp(self.data_type)

    def is_nv_fp(self) -> bool:
        return self.data_type is not None and is_nv_fp(self.data_type)

    def is_mx_int(self) -> bool:
        return self.data_type is not None and is_mx_int(self.data_type)

    def is_act_standard_fp(self) -> bool:
        return self.act_data_type is not None and is_standard_fp(self.act_data_type)

    def is_act_mx_fp(self) -> bool:
        return self.act_data_type is not None and is_mx_fp(self.act_data_type)

    def is_act_nv_fp(self) -> bool:
        return self.act_data_type is not None and is_nv_fp(self.act_data_type)

    def is_act_quantize(self) -> bool:
        return self.act_bits is not None and self.act_bits <= 8

    def is_wint_woq(self) -> bool:
        """Integer weight-only quantization with non-quantized activations (`act_bits >= 16`)."""
        return "int" in self.data_type and self.act_bits >= 16 and self.super_group_size is None

    def is_wfp8afp8(self) -> bool:
        if self.act_data_type is None or self.data_type is None:
            return False
        return (
            ("fp8" in self.act_data_type or ("fp" in self.act_data_type and self.act_bits == 8))
            and ("fp8" in self.data_type or ("fp" in self.data_type and self.bits == 8))
            and self.is_act_standard_fp()
            and self.is_standard_fp()
        )

    def is_wint8aint8(self) -> bool:
        return ("int8" in self.act_data_type or ("int" in self.act_data_type and self.act_bits == 8)) and (
            "int8" in self.data_type or ("int" in self.data_type and self.bits == 8)
        )

    def is_wint4aint4(self) -> bool:
        return ("int4" in self.act_data_type or ("int" in self.act_data_type and self.act_bits == 4)) and (
            "int4" in self.data_type or ("int" in self.data_type and self.bits == 4)
        )

    def is_dynamic_afp8(self) -> bool:
        return self.act_dynamic and self.act_data_type.startswith("fp") and self.act_bits == 8

    def is_block_wfp8(self) -> bool:
        return (
            isinstance(self.group_size, tuple)
            and len(self.group_size) == 2
            and self.data_type.startswith("fp")
            and self.bits == 8
        )

    def is_static_afp8(self) -> bool:
        return self.act_data_type is not None and BackendDataType.FP8_STATIC in self.act_data_type

    def is_act_static(self) -> bool:
        return not self.act_dynamic

    def is_dynamic_wint8aint8(self) -> bool:
        if not self.act_dynamic:
            return False
        return self.is_wint8aint8()


def preset_name_to_scheme(name: str) -> QuantizationScheme:
    """Get a QuantizationScheme instance from a preset scheme name."""
    name = name.upper()

    if name not in PRESET_SCHEMES:
        raise KeyError(f"Unknown preset scheme name {name}, " f"available names: {list(PRESET_SCHEMES.keys())}")

    scheme_args = deepcopy(PRESET_SCHEMES[name])
    return scheme_args


def scheme_to_preset_name(scheme: str | QuantizationScheme) -> str:
    """Get preset scheme name from a QuantizationScheme instance."""
    if isinstance(scheme, str):
        name = scheme.upper()
        return name if name in PRESET_SCHEMES else ""

    for key, val in PRESET_SCHEMES.items():
        if val == scheme:
            return key
    return ""


def is_preset_scheme(name: str) -> bool:
    """Check if the given name is a preset scheme name."""
    return name.upper() in PRESET_SCHEMES


def _reconcile_bits_and_dtype(config: dict, prefix: str = ""):
    """
    Harmonizes 'bits' and 'data_type' for weights or activations.
    Ensures internal consistency by prioritizing data_type inference.
    """

    dt_key = f"{prefix}data_type"
    bits_key = f"{prefix}bits"

    if config.get(dt_key) is None:
        return

    # Infer the correct bit-width based on the data_type string
    inferred_bits = infer_bits_by_data_type(config[dt_key])

    if inferred_bits is not None and inferred_bits < 16:
        # Check for conflict between user-specified bits and inferred bits
        if inferred_bits != config.get(bits_key):
            logger.warning_once(
                f"'{dt_key}' does not match '{bits_key}'. " f"Resetting '{bits_key}' to {inferred_bits}."
            )
            config[bits_key] = inferred_bits

        # Normalize data_type (e.g., 'mx_fp4' -> 'mx')
        for supported in SUPPORTED_DTYPES:
            if config[dt_key] == f"{supported}{inferred_bits}":
                config[dt_key] = supported
                break


def _override_scheme_with_user_specify(
    scheme: str | dict | QuantizationScheme, user_scheme_overrides: dict[str, Any], return_str=True
) -> str | QuantizationScheme:
    """
    Updates a base quantization scheme with user-provided overrides.
    Handles GGUF formatting and synchronizes weight/activation parameters.
    """
    # 1. GGUF special handling: map data_type suffix to GGUF scheme names
    dt_override = user_scheme_overrides.get("data_type", "")
    if (
        isinstance(scheme, QuantizationScheme) or (isinstance(scheme, str) and not scheme.startswith("gguf"))
    ) and dt_override.endswith("_dq"):
        if "bits" not in user_scheme_overrides:
            raise KeyError(f"Must specify 'bits' when using data_type={dt_override}")

        bits = user_scheme_overrides["bits"]
        suffix = "k" if bits == 6 else "k_s"
        scheme = f"gguf:q{bits}_{suffix}"

    # 2. Convert input scheme to a dictionary for processing
    if isinstance(scheme, QuantizationScheme):
        scheme_dict = asdict(scheme)
    elif isinstance(scheme, str):
        normalized_name = scheme.strip("'\" ").upper()
        if normalized_name.startswith("GGUF") and len(user_scheme_overrides) > 0:
            logger.warning_once(
                "When using GGUF scheme, user-specified overrides will be ignored to ensure format compatibility."
            )
            user_scheme_overrides = {}
        # If no overrides exist, return the normalized string immediately
        if not user_scheme_overrides and return_str:
            return normalized_name
        scheme_dict = asdict(preset_name_to_scheme(normalized_name))
    else:
        scheme_dict = scheme.copy()

    # 3. Apply overrides and define default behaviors
    scheme_dict.update(user_scheme_overrides)

    if scheme_dict.get("act_dynamic") is None:
        scheme_dict["act_dynamic"] = True

    # 4. Reconcile weight settings (bits vs data_type)
    _reconcile_bits_and_dtype(scheme_dict)

    # 5. Fallback logic: Inherit activation settings from weight settings
    scheme_dict["act_group_size"] = (
        scheme_dict.get("act_group_size")
        if scheme_dict.get("act_group_size") is not None
        else scheme_dict.get("group_size")
    )
    scheme_dict["act_bits"] = scheme_dict.get("act_bits") or 16
    scheme_dict["act_sym"] = (
        scheme_dict.get("act_sym") if scheme_dict.get("act_sym") is not None else scheme_dict.get("sym")
    )

    # 6. Activation data_type logic
    if scheme_dict.get("act_data_type") is None:
        is_supported = scheme_dict["data_type"] in SUPPORTED_DTYPES
        if is_supported and scheme_dict["act_bits"] < 16:
            scheme_dict["act_data_type"] = scheme_dict["data_type"]
            logger.info(f"Activation adopting weight data_type: {scheme_dict['data_type']}")
        else:
            scheme_dict["act_data_type"] = "float"

    # 7. Reconcile activation settings
    _reconcile_bits_and_dtype(scheme_dict, prefix="act_")

    return QuantizationScheme.from_dict(scheme_dict)


def format_allows_w8_asym(format: str | None) -> bool:
    """Whether an output format can represent and serve 8-bit asymmetric int weights.

    ``llm_compressor`` (compressed-tensors pack-quantized) stores the zero point
    as int8 with a signed-convention shift and vLLM serves it (which kernels
    pick it up depends on GPU and group size -- see docs/step_by_step.md for
    the current kernel matrix). ``fake`` is research-only by
    declaration. The remaining formats (native ``auto_round``, ``auto_gptq``,
    marlin, awq) cannot serve W8 asym today: their packed layouts have no
    room for an 8-bit zero point and vLLM serves W8 GPTQ-format weights
    symmetric-only.
    """
    if not format:
        return False
    # Multi-format requests are allowed only when EVERY requested format can
    # serve W8 asym (a mixed "auto_round,llm_compressor" request would still
    # produce a native artifact that stock vLLM cannot load - require the
    # explicit AR_ALLOW_W8_ASYM=1 opt-in for that).
    # Normalize the same way format resolution does, so "LLM_Compressor" or
    # "llm_compressor, fake" are judged as the formats they export to.
    parts = [p for p in str(format).lower().replace(" ", "").split(",") if p]
    if not parts:
        return False
    return all("llm_compressor" in p.split(":") or "fake" in p.split(":") for p in parts)


def parse_scheme(
    scheme: Union[str, dict, QuantizationScheme, "AutoScheme"],
    user_scheme_overrides: dict[str, Any],
    format: str | None = None,
) -> tuple[str | QuantizationScheme, bool, dict[str, Any]]:
    """
    Parses the final scheme.
    """
    from auto_round import envs
    from auto_round.auto_scheme.gen_auto_scheme import AutoScheme

    is_auto_scheme = isinstance(scheme, AutoScheme)
    # W8 asym is allowed for formats that can serve it, or via the explicit
    # AR_ALLOW_W8_ASYM=1 opt-in for serving stacks beyond stock vLLM.
    w8_asym_ok = envs.AR_ALLOW_W8_ASYM or format_allows_w8_asym(format)
    if is_auto_scheme:
        if not scheme.options:
            raise ValueError("AutoScheme options cannot be empty")
        else:
            for option in scheme.options:
                if isinstance(option, str):
                    if "mixed" in option:
                        raise ValueError(f"Mixed option {option} is not supported")

        # Map user overrides across all auto-scheme options
        scheme.options = [_override_scheme_with_user_specify(opt, user_scheme_overrides) for opt in scheme.options]

        # --asym must never silently reach 8-bit options in formats that cannot
        # serve W8 asym (native auto_round / auto_gptq / marlin): vLLM's
        # GPTQ-format kernels are symmetric-only and Marlin's zero-point
        # support is 4-bit only. Pin such options back to symmetric, loudly.
        # llm_compressor exports (and AR_ALLOW_W8_ASYM) keep asym.
        import dataclasses

        if not w8_asym_ok:
            for opt_i, opt in enumerate(scheme.options):
                if (
                    isinstance(opt, QuantizationScheme)
                    and opt.sym is False
                    and opt.bits == 8
                    and opt.data_type == "int"
                ):
                    scheme.options[opt_i] = dataclasses.replace(opt, sym=True)
                    logger.info(
                        "AutoScheme option %s stays symmetric: 8-bit asymmetric quantization is "
                        "not servable in this format (--asym applies to sub-8-bit options only; "
                        "use format llm_compressor or AR_ALLOW_W8_ASYM=1 to keep W8 asym)",
                        opt_i,
                    )

        # Select the primary scheme for attribute binding (skipping BF16)
        default_scheme = scheme.options[0]
        for opt in scheme.options:
            if opt == "BF16":
                continue
            if isinstance(opt, QuantizationScheme):
                if opt.bits < 16 or (opt.act_bits and opt.act_bits < 16):
                    default_scheme = opt
                    break
    else:
        default_scheme = _override_scheme_with_user_specify(scheme, user_scheme_overrides)

    # Extract attributes from the chosen default_scheme
    if isinstance(default_scheme, str):
        final_attrs = _override_scheme_with_user_specify(default_scheme, user_scheme_overrides, return_str=False)
        final_attrs = asdict(final_attrs)
    else:
        final_attrs = asdict(default_scheme)

    if not is_auto_scheme and final_attrs.get("data_type") == "int" and final_attrs.get("bits") == 8:
        if final_attrs.get("sym") is False:
            if not w8_asym_ok:
                # Formats without a servable W8-asym path fail before any quantization
                # work starts. llm_compressor exports and AR_ALLOW_W8_ASYM are exempt.
                raise ValueError(
                    "8-bit asymmetric weight quantization is not supported for this format: "
                    "vLLM serves W8 GPTQ-format weights symmetric-only and Marlin supports "
                    "zero points at 4 bits only. Use a symmetric 8-bit scheme (drop --asym), "
                    "an asymmetric width of 7 bits or fewer, format 'auto_round:llm_compressor' "
                    "(compressed-tensors serves W8 asym), or set AR_ALLOW_W8_ASYM=1 "
                    "to skip this check."
                )
            _group = final_attrs.get("group_size")
            _fmt_parts = str(format or "").replace(",", ":").split(":")
            # group_size 128 and 0/-1 (per-tensor/channelwise) are served
            # broadly across current GPUs; other groups depend on kernel
            # availability, so warn without pinning
            if "llm_compressor" in _fmt_parts and _group not in (-1, 0, 128, None):
                logger.warning_once(
                    "8-bit asym with group_size %s under llm_compressor: current vLLM "
                    "kernels serve 8-bit asym broadly only at group sizes 128/-1 "
                    "(see docs for kernel/GPU availability)",
                    _group,
                )
    return default_scheme, is_auto_scheme, final_attrs


W4A16 = QuantizationScheme.from_dict(
    {
        "bits": 4,
        "sym": True,
        "group_size": 128,
        "data_type": "int",
        "act_bits": 16,
    }
)

W5A16 = QuantizationScheme.from_dict(
    {
        "bits": 5,
        "sym": True,
        "group_size": 128,
        "data_type": "int",
        "act_bits": 16,
    }
)

W6A16 = QuantizationScheme.from_dict(
    {
        "bits": 6,
        "sym": True,
        "group_size": 128,
        "data_type": "int",
        "act_bits": 16,
    }
)

W7A16 = QuantizationScheme.from_dict(
    {
        "bits": 7,
        "sym": True,
        "group_size": 128,
        "data_type": "int",
        "act_bits": 16,
    }
)

W2A16 = QuantizationScheme.from_dict(
    {
        "bits": 2,
        "sym": True,
        "group_size": 128,
        "data_type": "int",
        "act_bits": 16,
    }
)

W3A16 = QuantizationScheme.from_dict(
    {
        "bits": 3,
        "sym": True,
        "group_size": 128,
        "data_type": "int",
        "act_bits": 16,
    }
)

W8A16 = QuantizationScheme.from_dict(
    {
        "bits": 8,
        "sym": True,
        "group_size": 128,
        "data_type": "int",
        "act_bits": 16,
    }
)

MXFP4 = QuantizationScheme.from_dict(
    {
        "bits": 4,
        "group_size": 32,
        "data_type": "mx_fp",
        "act_bits": 4,
        "act_data_type": "mx_fp",
        "act_group_size": 32,
        "act_sym": True,
        "act_dynamic": True,
    }
)

MXFP6 = QuantizationScheme.from_dict(
    {
        "bits": 6,
        "group_size": 32,
        "data_type": "mx_fp",
        "act_bits": 6,
        "act_data_type": "mx_fp",
        "act_group_size": 32,
        "act_sym": True,
        "act_dynamic": True,
    }
)

MXFP4_RCEIL = QuantizationScheme.from_dict(
    {
        "bits": 4,
        "group_size": 32,
        "data_type": "mx_fp",
        "act_bits": 4,
        "act_data_type": "mx_fp_rceil",
        "act_group_size": 32,
        "act_sym": True,
        "act_dynamic": True,
    }
)

MXFP8 = QuantizationScheme.from_dict(
    {
        "bits": 8,
        "group_size": 32,
        "data_type": "mx_fp",
        "act_bits": 8,
        "act_data_type": "mx_fp",
        "act_group_size": 32,
        "act_sym": True,
        "act_dynamic": True,
    }
)

MXFP8_RCEIL = QuantizationScheme.from_dict(
    {
        "bits": 8,
        "group_size": 32,
        "data_type": "mx_fp",
        "act_bits": 8,
        "act_data_type": "mx_fp_rceil",
        "act_group_size": 32,
        "act_sym": True,
        "act_dynamic": True,
    }
)

MXINT4 = QuantizationScheme.from_dict(
    {
        "bits": 4,
        "group_size": 32,
        "data_type": "mx_int",
        "act_bits": 4,
        "act_data_type": "mx_int",
        "act_group_size": 32,
        "act_sym": True,
        "act_dynamic": True,
    }
)

NVFP4 = QuantizationScheme.from_dict(
    {
        "bits": 4,
        "group_size": 16,
        "data_type": "nv_fp",
        "act_bits": 4,
        "act_data_type": "nv_fp4_with_static_gs",
        "act_group_size": 16,
        "act_sym": True,
        "act_dynamic": True,
    }
)

NVFP4_E5M3 = QuantizationScheme.from_dict(
    {
        "bits": 4,
        "group_size": 16,
        "data_type": "nvfp4_v2",
        "act_bits": 4,
        "act_data_type": "nvfp4_v2",
        "act_group_size": 16,
        "act_sym": True,
    }
)

NVFP4_E5M3_GS = QuantizationScheme.from_dict(
    {
        "bits": 4,
        "group_size": 16,
        "data_type": "nvfp4_v2_gs",
        "act_bits": 4,
        "act_data_type": "nvfp4_v2_with_static_gs",
        "act_group_size": 16,
        "act_sym": True,
        "act_dynamic": True,
    }
)

FPW8A16 = QuantizationScheme.from_dict(
    {
        "bits": 8,
        "group_size": 0,
        "data_type": "fp",
        "act_bits": 16,
        "act_data_type": "fp",
    }
)

FP8_BLOCK = QuantizationScheme.from_dict(
    {
        "bits": 8,
        "group_size": (128, 128),
        "data_type": "fp",
        "act_bits": 8,
        "act_group_size": 128,
        "act_data_type": "fp",
        "act_dynamic": True,
        "act_sym": True,
    }
)

# FP8 = asdict(QuantArgs.from_dict({
#     "bits": 8,
#     "group_size": 128,
#     "data_type": "fp",
#     "act_bits": 8,
#     "act_data_type": "fp",
# }))

FP8_STATIC = QuantizationScheme.from_dict(
    {
        "bits": 8,
        "group_size": -1,
        "data_type": "fp",
        "act_bits": 8,
        "act_group_size": 0,
        "act_data_type": "fp",
        "act_dynamic": False,
        "act_sym": True,
    }
)

INT8 = QuantizationScheme.from_dict(
    {
        "bits": 8,
        "group_size": -1,
        "data_type": "int",
        "sym": True,
        "act_bits": 8,
        "act_group_size": -1,
        "act_data_type": "int",
        "act_dynamic": True,
        "act_sym": True,
    }
)

INT4 = QuantizationScheme.from_dict(
    {
        "bits": 4,
        "group_size": -1,
        "data_type": "int",
        "sym": True,
        "act_bits": 4,
        "act_group_size": -1,
        "act_data_type": "int",
        "act_dynamic": True,
        "act_sym": True,
    }
)

# For AutoScheme 16 bits options
BF16 = QuantizationScheme.from_dict(
    {
        "bits": 16,
        "group_size": 128,
        "data_type": "fp",
        "act_bits": 16,
        "act_data_type": "fp",
    }
)

for _bits in (2, 3, 4, 5, 6, 7, 8):
    for _g in (64, 32):
        globals()[f"W{_bits}A16G{_g}"] = QuantizationScheme.from_dict(
            {
                "bits": _bits,
                "sym": True,
                "group_size": _g,
                "data_type": "int",
                "act_bits": 16,
            }
        )

PRESET_SCHEMES = {
    "W4A16": W4A16,
    "W2A16": W2A16,
    "W3A16": W3A16,
    "W5A16": W5A16,
    "W6A16": W6A16,
    "W7A16": W7A16,
    "W8A16": W8A16,
    "MXFP4": MXFP4,
    "MXFP6": MXFP6,
    "MXFP4_RCEIL": MXFP4_RCEIL,
    "MXFP8": MXFP8,
    "MXFP8_RCEIL": MXFP8_RCEIL,
    "NVFP4": NVFP4,
    "NVFP4_E5M3": NVFP4_E5M3,
    "NVFP4_E5M3_GS": NVFP4_E5M3_GS,
    "FPW8A16": FPW8A16,
    # Group-size variants for the 2-8 bit int presets: the bare presets default
    # to group_size 128; these finer-group variants allow per-layer group-size
    # selection via --scheme/layer_config and mixed-group AutoScheme pools, e.g.
    # options="W3A16,W4A16,W4A16G64,W4A16G32". 8-bit variants are symmetric
    # presets: formats that cannot serve W8 asym pin it back (see
    # parse_scheme), and the llm_compressor route keeps 8-bit asym through the
    # bare preset + --asym, so no asymmetric variant is needed.
    **{f"W{b}A16G{g}": globals()[f"W{b}A16G{g}"] for b in (2, 3, 4, 5, 6, 7, 8) for g in (64, 32)},
    "FP8_STATIC": FP8_STATIC,
    "BF16": BF16,
    "W4A16_MIXED": W4A16,
    "INT4": INT4,
    "INT8": INT8,
    "INT8_W8A8": INT8,
    "FP8_BLOCK": FP8_BLOCK,
    "MXINT4": MXINT4,
}

for alias_key, facts_key in GGUF_PRESET_ALIASES.items():
    PRESET_SCHEMES[alias_key.upper()] = QuantizationScheme.from_dict(GGUF_SCHEME_FACTS[facts_key])


def _handle_special_schemes(
    scheme_name: str,
    layer_config: dict,
    model: torch.nn.Module,
    supported_types=None,
    inner_supported_types=None,
    quant_lm_head=False,
    mllm=False,
    quant_nontext_module=False,
) -> dict:
    """handle special schemes, like GGUF:Q2_K_MIXED.
    Provide some special auto_round recipes.

    """
    if not isinstance(scheme_name, str):
        return layer_config
    if layer_config is None:
        layer_config = {}
    if scheme_name.lower() == "gguf:q2_k_mixed":
        for n, m in model.named_modules():
            if n in layer_config:
                continue
            if isinstance(m, torch.nn.Linear) and contain_any_mm_keys(n) and not quant_nontext_module:
                layer_config[n] = "BF16"
                continue
            if n == "lm_head" or isinstance(m, torch.nn.Embedding):
                layer_config[n] = "GGUF:Q8_0"
            elif isinstance(m, torch.nn.Linear) and ("expert" not in n or "shared_expert" in n) and n != "lm_head":
                if m.weight.ndim == 3:
                    layer_config[n] = "GGUF:Q2_K_S"
                else:
                    layer_config[n] = "GGUF:Q4_K_S"
    if scheme_name.lower() == "w4a16_mixed":
        logger.warning("W4A16_MIXED is experimental and the recipe may change in the future.")
        from auto_round.utils import get_lm_head_name

        lm_head_name = get_lm_head_name(model)
        if supported_types is None:
            from auto_round.utils import SUPPORTED_DTYPES

            supported_types = SUPPORTED_DTYPES
        if inner_supported_types is None:
            from auto_round.utils import INNER_SUPPORTED_LAYER_TYPES

            inner_supported_types = INNER_SUPPORTED_LAYER_TYPES
        for n, m in model.named_modules():
            if n in layer_config:
                continue
            if (
                (type(m) in supported_types or type(m) in inner_supported_types)
                and contain_any_mm_keys(n)
                and quant_nontext_module
            ):
                layer_config[n] = {"bits": 16}
                continue
            if type(m) in supported_types or type(m) in inner_supported_types:
                if "expert" in n and "shared" not in n:
                    layer_config[n] = {"bits": 4, "data_type": "int"}
                elif n != lm_head_name and mllm:
                    layer_config[n] = {"bits": 16}
                elif n != lm_head_name or quant_lm_head:
                    layer_config[n] = {"bits": 8, "data_type": "int"}
    return layer_config


def get_gguf_scheme(scheme: str | QuantizationScheme) -> str:
    if scheme is None:
        return ""
    if isinstance(scheme, str) and scheme.upper().startswith("GGUF"):
        return scheme
    if isinstance(scheme, str):
        return ""
    # AutoScheme is a lazy placeholder whose concrete option is resolved later
    # (after model loading).  It is never a GGUF scheme itself.
    from auto_round.auto_scheme.gen_auto_scheme import AutoScheme

    if isinstance(scheme, AutoScheme):
        # options is always a list after AutoScheme.__post_init__.
        # If the primary option is a GGUF scheme, propagate it so that
        # scale_dtype defaults to fp32 (GGUF convention).
        primary = scheme.options[0] if scheme.options else None
        if isinstance(primary, str) and primary.upper().startswith("GGUF"):
            return primary
        return ""
    for key, val in PRESET_SCHEMES.items():
        # For q40 or q4_1 we only support it with str scheme， otherwise it will be matched incorrectly with W4G32
        if not key.upper().startswith("GGUF") or ("0" in key or "1" in key):
            continue
        equal = True
        for scheme_key in val.keys():
            if val[scheme_key] is not None and val[scheme_key] != scheme.get(scheme_key, None):
                equal = False
                break
        if equal:
            return key
    return ""
