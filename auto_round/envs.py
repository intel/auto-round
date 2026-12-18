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
# Note: the design of this module is inspired by vLLM's envs.py
# For detailed usage and configuration guide, see: docs/environments.md

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    AR_LOG_LEVEL: str = "INFO"
    AR_USE_MODELSCOPE: bool = "False"
    AR_MODEL_FREE_SHARD_PARALLELISM: int | None = None
    AR_CACHE: str | None = None
    AR_GGUF_AUTO_UPDATE: bool = False
    AR_DISABLE_GGUF_MTP_EXPORT: bool = False
    LLAMA_CPP_ROOT: str | None = None
    AR_AUTO_SCHEME_NSAMPLES: int | None = None
    AR_AUTO_SCHEME_BATCH_SIZE: int | None = None
    AR_AUTO_SCHEME_CACHE: str | None = None
    AR_AUTO_SCHEME_NO_SERIAL_FALLBACK: bool = False
    AR_AUTO_SCHEME_LOSS: str = "ce"
    AR_AUTO_SCHEME_TOPK: int = 128
    AR_ENABLE_AUTO_SCHEME_PARALLEL: bool = True
    AR_NVFP4_E5M3_CACHE_HP_WEIGHT: bool = False
    AR_DISK_STREAM_MODEL: bool = False
    AR_DISABLE_META_LOAD: bool = False
    AR_RESUME_DIR: str | None = None
    AR_FORCE_MOE_ROUTING_ALL_EXPERTS: bool = False
    AR_QUANTIZE_BAGEL_MOE_GEN: bool = False
    AR_NVFP4_FUSED_LAYER_GLOBAL_SCALE: bool = True
    AR_NVFP_ACT_AMAX_ALPHA: float = 1.0
    AR_ALLOW_W8_ASYM: bool = False
    AR_DISABLE_DEFAULT_SHARED_LAYERS: bool = False
    AR_CALIB_DATA_MULTIPLIER: int = 100
    AR_DISABLE_BATCHED_SEARCH: bool = False
    AR_PERF_COUNTERS: bool = False
    AR_SEARCH_BATCH_GB: float | None = None
    AR_DISABLE_CROSS_DEVICE_SEARCH: bool = False
    AR_ENABLE_LOG_MINMAX: bool = False
    AR_TUNE_DDP_MAX_COLLECT_FORWARD_DEVICES: int = 0


def _get_optional_positive_int_env(name: str) -> int | None:
    """Read an optional env var that must be a positive integer when set."""
    raw = os.getenv(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _get_non_negative_int_env(name: str, default: int) -> int:
    """Read an env var that must be a non-negative integer; malformed values fail fast."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}")
    return value


def _get_choice_env(name: str, default: str, choices: tuple[str, ...]) -> str:
    """Read a case-insensitive env var restricted to ``choices``."""
    value = os.getenv(name, default).strip().lower()
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    return value


def _get_optional_positive_float_env(name: str) -> float | None:
    """Read an optional env var that must be a positive float when set."""
    raw = os.getenv(name)
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive float, got {raw!r}") from exc
    if not (value > 0 and value != float("inf")):
        raise ValueError(f"{name} must be a positive finite float, got {value}")
    return value


environment_variables: dict[str, Callable[[], Any]] = {
    # this is used for configuring the default logging level
    "AR_LOG_LEVEL": lambda: os.getenv("AR_LOG_LEVEL", "INFO").upper(),
    "AR_ENABLE_COMPILE_PACKING": lambda: os.getenv("AR_ENABLE_COMPILE_PACKING", "0").lower() in ("1", "true", "yes"),
    "AR_USE_MODELSCOPE": lambda: os.getenv("AR_USE_MODELSCOPE", "False").lower() in ["1", "true"],
    "AR_WORK_SPACE": lambda: os.getenv("AR_WORK_SPACE", "ar_work_space"),
    "AR_ENABLE_UNIFY_MOE_INPUT_SCALE": lambda: os.getenv("AR_ENABLE_UNIFY_MOE_INPUT_SCALE", "False").lower()
    in ["1", "true"],
    "AR_OMP_NUM_THREADS": lambda: os.getenv("AR_OMP_NUM_THREADS", None),
    "AR_DISABLE_OFFLOAD": lambda: os.getenv("AR_DISABLE_OFFLOAD", "0").lower() in ("1", "true", "yes"),
    "AR_DISABLE_DATASET_SUBPROCESS": lambda: os.getenv("AR_DISABLE_DATASET_SUBPROCESS", "0").lower() in ("1", "true"),
    # Multiplier applied to nsamples to determine the candidate pool size for
    # streaming calibration datasets. The pool is nsamples * AR_CALIB_DATA_MULTIPLIER.
    "AR_CALIB_DATA_MULTIPLIER": lambda: int(os.getenv("AR_CALIB_DATA_MULTIPLIER", "100")),
    "AR_DISABLE_COPY_MTP_WEIGHTS": lambda: os.getenv("AR_DISABLE_COPY_MTP_WEIGHTS", "0").lower()
    in ("1", "true", "yes"),
    # Device for the disk-streamed calibration forward pass in
    # LLMCalibrator.collect()'s calibrate_on_cpu branch (targeted block
    # re-quantization). Unset = upstream behavior (cpu). Set to e.g. "cuda:0"
    # to run the whole pass on GPU -- see el_requantize_blocks.py.
    "AR_CALIB_STREAM_DEVICE": lambda: os.getenv("AR_CALIB_STREAM_DEVICE", None),
    "AR_ACT_SCALE": lambda: float(os.getenv("AR_ACT_SCALE", "1.0")),
    "AR_ENABLE_ACT_MINMAX_TUNING": lambda: os.getenv("AR_ENABLE_ACT_MINMAX_TUNING", "0").lower()
    in ("1", "true", "yes"),
    # Tune the SignRound optimized-path min/max scale coefficients in log
    # (geometric) space: the stored parameter is ``theta`` with ``coeff =
    # exp(theta)``, so each symmetric SignSGD step is a multiplicative move
    # (``+lr -> x e^lr``, ``-lr -> / e^lr``). This makes shrinking and expanding
    # the quant range equidistant (e.g. reaching 0.5x and 2x costs the same
    # number of steps) instead of the linear-coefficient asymmetry. Default off.
    "AR_ENABLE_LOG_MINMAX": lambda: os.getenv("AR_ENABLE_LOG_MINMAX", "0").lower() in ("1", "true", "yes"),
    "AR_FUSE_ONLINE_ROTATION": lambda: os.getenv("AR_FUSE_ONLINE_ROTATION", "0").lower() in ("1", "true", "yes"),
    # Controls the search range ratio for symmetric int scale search in
    # `auto_round.data_type.int.search_scales`. The search bound is
    # `nmax * AR_SEARCH_SCALE_RATIO` (default None).
    "AR_SEARCH_SCALE_RATIO": lambda: (
        float(os.getenv("AR_SEARCH_SCALE_RATIO")) if os.getenv("AR_SEARCH_SCALE_RATIO") is not None else None
    ),
    # Minimum value to which torch._dynamo cache_size_limit /
    # accumulated_cache_size_limit / recompile_limit are bumped when
    # ``enable_torch_compile`` is used. The default of 16 is enough to cover
    # all distinct linear-weight shapes inside one transformer block (q/k/v/
    # o_proj, gate/up/down_proj, ...) so that per-layer static recompiles do
    # not exceed dynamo's default limit (8) and fall back to eager.
    "AR_DYNAMO_CACHE_SIZE_LIMIT": lambda: int(os.getenv("AR_DYNAMO_CACHE_SIZE_LIMIT", "16")),
    "AR_MODEL_FREE_SHARD_PARALLELISM": lambda: _get_optional_positive_int_env("AR_MODEL_FREE_SHARD_PARALLELISM"),
    "AR_CACHE": lambda: os.getenv("AR_CACHE", None),
    "AR_GGUF_AUTO_UPDATE": lambda: os.getenv("AR_GGUF_AUTO_UPDATE", "0").lower() in ("1", "true", "yes", "on"),
    "AR_DISABLE_GGUF_MTP_EXPORT": lambda: os.getenv("AR_DISABLE_GGUF_MTP_EXPORT", "0").lower()
    in ("1", "true", "yes", "on"),
    "LLAMA_CPP_ROOT": lambda: os.getenv("LLAMA_CPP_ROOT", None),
    # Controls the default number of calibration samples used by AutoScheme scoring
    # when ``AutoScheme.nsamples`` is not explicitly set.
    # When unset, AutoScheme uses 16.
    "AR_AUTO_SCHEME_NSAMPLES": lambda: _get_optional_positive_int_env("AR_AUTO_SCHEME_NSAMPLES"),
    # Controls the default batch size used by AutoScheme scoring
    # when ``AutoScheme.batch_size`` is not explicitly set.
    # When unset, AutoScheme uses its built-in heuristic (8 for low GPU memory mode, 1 for normal mode).
    "AR_AUTO_SCHEME_BATCH_SIZE": lambda: _get_optional_positive_int_env("AR_AUTO_SCHEME_BATCH_SIZE"),
    # Controls the default calibration sequence length used by AutoScheme scoring
    # when ``AutoScheme.seqlen`` is not explicitly set.
    # When unset, AutoScheme uses its built-in heuristic (128 for MoE models, 256 otherwise).
    "AR_AUTO_SCHEME_SEQLEN": lambda: _get_optional_positive_int_env("AR_AUTO_SCHEME_SEQLEN"),
    # Stores persistent AutoScheme scoring results independently from AR_WORK_SPACE,
    # whose contents are temporary working data and may be cleaned after a run.
    "AR_AUTO_SCHEME_CACHE": lambda: os.getenv("AR_AUTO_SCHEME_CACHE", None),
    # Selects the objective used for AutoScheme scoring. KL modes distill from
    # the same model's unquantized logits.
    "AR_AUTO_SCHEME_LOSS": lambda: _get_choice_env("AR_AUTO_SCHEME_LOSS", "ce", ("ce", "reverse_kl", "topk_kl")),
    "AR_AUTO_SCHEME_TOPK": lambda: _get_optional_positive_int_env("AR_AUTO_SCHEME_TOPK") or 128,
    "AR_AUTO_SCHEME_NO_SERIAL_FALLBACK": lambda: os.getenv("AR_AUTO_SCHEME_NO_SERIAL_FALLBACK", "0").lower()
    in ("1", "true", "yes"),
    # Enables AutoScheme to score schemes in parallel. Enabled by default;
    # set it to 0 when workers could exhaust host RAM or device memory.
    "AR_ENABLE_AUTO_SCHEME_PARALLEL": lambda: os.getenv("AR_ENABLE_AUTO_SCHEME_PARALLEL", "1").lower()
    in ("1", "true", "yes"),
    # Controls whether NVFP4 E5M3 quant linear caches a dequantized high-
    # precision weight after the first forward instead of dequantizing on
    # every call. When enabled, the packed weight buffers are released after
    # the cache is materialized, trading lower runtime overhead for higher
    # steady-state memory usage.
    "AR_NVFP4_E5M3_CACHE_HP_WEIGHT": lambda: os.getenv("AR_NVFP4_E5M3_CACHE_HP_WEIGHT", "0").lower()
    in ("1", "true", "yes", "on"),
    # When set, the model is built as a meta-device skeleton and streamed
    # block-by-block from disk during quantization instead of being fully
    # materialized on CPU RAM up front.
    "AR_DISK_STREAM_MODEL": lambda: os.getenv("AR_DISK_STREAM_MODEL", "0").lower() in ("1", "true", "yes"),
    # AutoRound builds a meta skeleton automatically for transformers>=5 MoE checkpoints
    # (fused 3D experts must be split into per-expert Linear to be quantizable, and doing
    # that on real tensors costs ~2x one experts module on top of a fully resident model).
    # Set this to fall back to the old behavior of loading the whole model on CPU first.
    "AR_DISABLE_META_LOAD": lambda: os.getenv("AR_DISABLE_META_LOAD", "0").lower() in ("1", "true", "yes"),
    # When set to a directory path, the per-block tuning loop checkpoints its
    # progress there after each completed block, and resumes from the first
    # not-yet-completed block on a fresh run against the same directory --
    # instead of restarting the whole tuning pass from block 0 after a
    # crash/kill. See auto_round/utils/resume.py.
    "AR_RESUME_DIR": lambda: os.getenv("AR_RESUME_DIR", None),
    "AR_DISABLE_BATCHED_SEARCH": lambda: os.getenv("AR_DISABLE_BATCHED_SEARCH", "False").strip().lower()
    in ("1", "true", "yes"),
    # Emit [perf] phase-breakdown log lines (per-block load/tune/pack/write/clean/offload
    # in the data-driven loop; the sharded collection breakdown for --data_parallel).
    "AR_PERF_COUNTERS": lambda: os.getenv("AR_PERF_COUNTERS", "False").strip().lower() in ("1", "true", "yes"),
    "AR_SEARCH_BATCH_GB": lambda: _get_optional_positive_float_env("AR_SEARCH_BATCH_GB"),
    "AR_DISABLE_CROSS_DEVICE_SEARCH": lambda: os.getenv("AR_DISABLE_CROSS_DEVICE_SEARCH", "False").strip().lower()
    in ("1", "true", "yes"),
    # When enabled, MoE routing can be overridden in selected model wrappers
    # to rotate token assignments across all experts for calibration coverage.
    "AR_FORCE_MOE_ROUTING_ALL_EXPERTS": lambda: os.getenv("AR_FORCE_MOE_ROUTING_ALL_EXPERTS", "0").lower()
    in ("1", "true", "yes"),
    # BAGEL's image-generation experts are kept in BF16 by default because
    # quantizing them can reduce image quality. Enable only for experiments
    # that explicitly trade image quality for a smaller checkpoint.
    "AR_QUANTIZE_BAGEL_MOE_GEN": lambda: os.getenv("AR_QUANTIZE_BAGEL_MOE_GEN", "0").lower() in ("1", "true", "yes"),
    # Experts forward used for AutoRound's unfused per-expert nn.Linear MoE layout:
    #   "auto"                   - (default) same as "linear_grouped"
    #   "linear_grouped"         - sort the routed (token, expert) pairs once and run one
    #                      grouped GEMM over the sorted batch, using torch's native
    #                      ``grouped_mm`` kernel (one launch for all experts -- markedly
    #                      faster for tuning fwd+bwd on many-expert MoEs, up to ~5x on a
    #                      synthetic full Qwen3.5-MoE decoder layer, batch=8, A100, with the
    #                      gain almost entirely in backward). Avoids the per-expert
    #                      nonzero()/numel() device syncs of the loop backend. Transparently
    #                      falls back to the sliced per-expert loop when the native kernel is
    #                      unavailable/ineligible (non-CUDA, pre-sm80, unsupported dtype/torch,
    #                      alignment) -- see modeling/fused_moe/grouped_experts.py.
    #   "linear_grouped_sliced"  - same grouped backend, but force the sliced per-expert
    #                      ``F.linear`` loop instead of the native ``grouped_mm`` kernel.
    #                      Both grouped paths are numerically identical (gradients included,
    #                      verified bit-exact on A100).
    #   "linear_loop"            - legacy per-expert Python loop.
    # The grouped backend validates the layer and transparently falls back to the loop
    # when the layer is not eligible (Conv1D experts, forward hooks, static/per-tensor
    # activation quantization, mixed devices, ...).
    "AR_MOE_EXPERTS_IMPL": lambda: os.getenv("AR_MOE_EXPERTS_IMPL", "auto").lower(),
    # How many experts the "linear_grouped" backend groups per fused op. This one knob
    # governs BOTH the fake-quant fusion AND the native grouped_mm tiling (when the native
    # kernel is active): the qdq of a chunk is one fused quant call, and that same chunk
    # is one native grouped_mm launch, so the ``torch.stack`` (E, out, in) operand the kernel
    # needs is bounded to ``chunk`` experts instead of all active experts.
    # Accepted values:
    #   "auto"     - (default) derive the group size from a fixed working-set budget and the
    #                weight shape (~16 on the shapes it was tuned on; more for small experts).
    #                Benchmarks (A100, W4G128 tuning fwd+bwd) show "auto" matches or beats a
    #                fixed 16 on every Qwen3-MoE preset (e.g. 35B-A3B: 108 ms vs 156 ms).
    #   <int > 0>  - fixed group size. Fusing every active expert at once builds a working set
    #                that grows with the expert count; past a point that costs peak
    #                memory on GPU and cache locality on CPU.
    #   0 or <0    - disable chunking/tiling: "fuse everything" in one group (e.g. set -1 to turn it off).
    # Results are identical for any value -- rows stay independent. A fixed count and "auto"
    # are both torch.compile-friendly (constant fused shape -> no per-count recompile).
    "AR_MOE_CHUNK": lambda: os.getenv("AR_MOE_CHUNK", "auto").lower(),
    # Where to place huge, non-quantizable per-layer ngram/PLE embeddings (e.g. Qwen4-Exp's
    # ~95 GiB table) during per-block tuning. They do not participate in tuning but must run to
    # produce correct block outputs.
    #   "auto"  - (default) keep the table pinned on CPU (memory-safe: no per-card OOM and no
    #             extra device RAM churn). A one-time hint suggests the faster on-GPU options.
    #   "across"/"shard"/"gpu" - row-shard the table across all available GPUs (fast on-device
    #             lookup, avoids card-0 OOM). Experimental.
    #   "cpu"   - keep it pinned on CPU (same as the default).
    #   "cuda:N"/"xpu:N"/"<index>" - put the whole table on that specific card.
    # NOTE: multi-GPU sharding ("across") is experimental and may have bugs; prefer "cpu"
    # (default) or a specific card if you hit issues.
    "AR_NGRAM_DEVICE": lambda: os.getenv("AR_NGRAM_DEVICE", "auto").strip().lower(),
    # vLLM fused kernels require q/k/v and gate/up projections to use one
    # weight global scale. Disable only for runtimes without that requirement.
    "AR_NVFP4_FUSED_LAYER_GLOBAL_SCALE": lambda: os.getenv("AR_NVFP4_FUSED_LAYER_GLOBAL_SCALE", "1").lower()
    not in ("0", "false", "no", "off"),
    # Multiplier applied to the collected NVFP activation amax.
    "AR_NVFP_ACT_AMAX_ALPHA": lambda: _get_optional_positive_float_env("AR_NVFP_ACT_AMAX_ALPHA") or 1.0,
    "AR_ALLOW_W8_ASYM": lambda: os.getenv("AR_ALLOW_W8_ASYM", "0").lower() in ("1", "true", "yes"),
    # AutoScheme shares one quantization scheme across vLLM-fused projections
    # (q/k/v, MLA q_a/kv_a, gate/up) by default, because a fused serving kernel
    # can only apply a single scheme. Set to opt out globally.
    "AR_DISABLE_DEFAULT_SHARED_LAYERS": lambda: os.getenv("AR_DISABLE_DEFAULT_SHARED_LAYERS", "0").lower()
    in ("1", "true", "yes"),
    # Debug helper: when set to a positive integer N, models are loaded with only
    # the first N decoder layers (config.num_hidden_layers is truncated to N before
    # the weights are instantiated). This makes it possible to isolate and debug
    # issues on very large models with a fraction of the load time and memory.
    # Exposed on the CLI as ``--num_hidden_layers``. The resulting model is a
    # partial model and must not be used for a real/production quantization run.
    "AR_DEBUG_LAYER_NUM": lambda: _get_optional_positive_int_env("AR_DEBUG_LAYER_NUM"),
    # NeUQI joint (scale, zero-point) search knobs: coarse/fine candidate
    # counts (shared by both symmetry classes), backend selection for the
    # zero-point sweep (auto|eager|compile|triton; latches down permanently
    # on failure), and the sweep/knobs are otherwise internal (layout and
    # candidate batching are device-automatic).
    # unset -> None so the search entries can apply their backend-aware
    # defaults (wide 256/64 on Triton/compile lanes, narrow 64/32 on eager)
    "AR_NEUQI_COARSE": lambda: int(v) if (v := os.getenv("AR_NEUQI_COARSE")) is not None else None,
    "AR_NEUQI_FINE": lambda: int(v) if (v := os.getenv("AR_NEUQI_FINE")) is not None else None,
    "AR_NEUQI_BACKEND": lambda: os.getenv("AR_NEUQI_BACKEND", "auto").lower(),
    # Cap the number of devices a hook-carrying sharded collection forward runs
    # on concurrently (hook passes keep compiled runners python-bound between
    # graph sections, which can convoy on the GIL). Only lower this on hosts
    # where hook-carrying passes convoy. Values above the engaged world are
    # no-ops. Default 0 = no cap.
    "AR_TUNE_DDP_MAX_COLLECT_FORWARD_DEVICES": lambda: _get_non_negative_int_env(
        "AR_TUNE_DDP_MAX_COLLECT_FORWARD_DEVICES", 0
    ),
}


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())


def is_set(name: str):
    """Check if an environment variable is explicitly set."""
    if name in environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def set_config(**kwargs):
    """
    Set configuration values for environment variables.

    Args:
        **kwargs: Keyword arguments where keys are environment variable names
                 and values are the desired values to set.

    Example:
        set_config(AR_LOG_LEVEL="DEBUG", AR_USE_MODELSCOPE=True)
    """
    for key, value in kwargs.items():
        if key in environment_variables:
            # Convert value to appropriate string format
            if key == "AR_USE_MODELSCOPE":
                # Handle boolean values for boolean env flags
                str_value = "true" if value in [True, "True", "true", "1", 1] else "false"
            else:
                # For other variables, convert to string
                str_value = str(value)

            # Set the environment variable
            os.environ[key] = str_value
        else:
            raise AttributeError(f"module {__name__!r} has no attribute {key!r}")
