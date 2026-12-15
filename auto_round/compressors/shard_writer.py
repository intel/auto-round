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
import math
import os
import re
from collections import OrderedDict
from typing import Optional

import torch

from auto_round import envs
from auto_round.compressors.utils import _get_save_folder_name
from auto_round.context.compress import CompressContext
from auto_round.context.model import ModelContext
from auto_round.experimental.attention import is_attention_calibration_tensor_name
from auto_round.logger import logger
from auto_round.utils import (
    get_lm_head_name,
    get_module,
    get_reverse_checkpoint_conversion_mapping,
    get_reverse_weight_transforms,
    revert_checkpoint_conversion_mapping,
    revert_name_with_weight_transforms,
)

DEFAULT_MAX_SHARD_SIZE = "5GB"


# Parameter names that only exist once a module has been packed for export, and
# that replace its floating-point ``weight``.
PACKED_WEIGHT_NAMES = frozenset({"qweight", "weight_packed"})


class ShardWriter:
    """
    Handles shard-saving of model parameters to disk with memory management.
    """

    _instance = None
    _initialized = False

    model = None
    lm_head_name = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._data = {}
        return cls._instance

    def __init__(
        self,
        model: torch.nn.Module,
        bits: int,
        max_shard_size: int | str | None = None,
        safe_serialization: bool = True,
    ) -> None:
        if ShardWriter._initialized:
            return
        self.model = model
        self.lm_head_name = get_lm_head_name(self.model)
        self.max_shard_size = self._parse_size(max_shard_size or DEFAULT_MAX_SHARD_SIZE)
        self.safe_serialization = safe_serialization

        # Internal State
        self.use_safetensors = self._check_safetensors()
        self.shard_suffix = "safetensors" if self.use_safetensors else "bin"
        self.current_shard_tensors = OrderedDict()
        self.current_shard_size = 0
        self.shard_meta = []  # List of {tmp_file: str, params: list}
        self.global_weight_map = {}
        self.shard_counter = 0
        # Prefer transformers' own scope-aware reverse transforms (only attached to
        # ``from_pretrained`` models). They revert a parameter name exactly the way
        # transformers would when saving, honouring each transform's scope / anchors
        # so a text-model prefix rule cannot leak onto a sibling vision tower or
        # double-apply on an already-prefixed key. Fall back to the flattened regex
        # mapping for models built from config (no ``_weight_conversions``).
        self.reverse_weight_transforms = get_reverse_weight_transforms(self.model)
        self.reverse_checkpoint_conversion_mapping = get_reverse_checkpoint_conversion_mapping(self.model)

        # Persistent set of all parameter names already flushed to a shard file.
        # Maintained incrementally in _flush_shard to avoid O(N^2) rebuilds in _add_tensor.
        self._all_saved = set()

        # Stats
        self.total_param_elems = 0
        self.total_param_size_bytes = 0
        self.skipped_meta_tensors = []

        # When resumability is active
        # (AR_RESUME_DIR set), a fresh process's ShardWriter otherwise has no
        # idea a previous, crashed process already flushed some shards to
        # output_dir -- it would restart shard_counter at 0 and overwrite
        # `model-shard-00001...`, and finalize()'s index would only cover the
        # tensors written by *this* process, producing a corrupt/incomplete
        # checkpoint. Gated on AR_RESUME_DIR so normal (non-resuming) runs
        # never change behavior even if output_dir happens to be reused.
        #
        # Deliberately NOT run here in __init__: at construction time (from
        # post_init(), inside quantize_and_save()) `self.output_dir` still
        # reflects the pre-`_get_export_dir()` path -- the final subfolder
        # (e.g. `<model>-w4g128/`) hasn't been appended yet, so discovery
        # would silently look in the wrong directory and find nothing
        # (confirmed empirically: this exact ordering bug let a resumed run's
        # blocks 0-2 through tuning correctly, then still lose their output,
        # since `_flush_shard`/`finalize` never learned about the crashed
        # run's shards). Deferred to the first real `_flush_shard()` call
        # instead, by which point `output_dir` is always the final path.
        self._existing_shards_discovered = False

        ShardWriter._initialized = True

    def _discover_existing_shards(self) -> None:
        """Recover shard-writer state from shard files a previous (crashed)
        process already flushed to ``output_dir``, so this process continues
        shard numbering instead of colliding with them, and ``finalize()``'s
        index covers tensors from both processes.

        Include both temporary and final checkpoint names: the resume manifest
        remains live until the export steps after ``finalize()`` succeed.
        """
        output_dir = self.output_dir
        if not os.path.isdir(output_dir):
            return
        pattern = re.compile(rf"^model-shard-(\d+)\.{re.escape(self.shard_suffix)}$")
        final_pattern = re.compile(rf"^model-(\d+)-of-\d+\.{re.escape(self.shard_suffix)}$")
        found = []
        for fname in os.listdir(output_dir):
            m = pattern.match(fname) or final_pattern.match(fname)
            if m:
                found.append((int(m.group(1)), fname))
            elif fname == f"model.{self.shard_suffix}":
                found.append((1, fname))
        if not found:
            return
        found.sort()
        for _, fname in found:
            path = os.path.join(output_dir, fname)
            params, numel, size_bytes = self._read_shard_metadata(path)
            self.shard_meta.append({"tmp_file": fname, "params": params, "dir": output_dir})
            self._all_saved.update(params)
            self.total_param_elems += numel
            self.total_param_size_bytes += size_bytes
        self.shard_counter = max(len(found), found[-1][0])
        logger.info(
            f"ShardWriter: discovered {len(found)} already-flushed shard(s) in {output_dir} "
            f"from a previous run; resuming shard numbering from {self.shard_counter}."
        )

    def _read_shard_metadata(self, path: str) -> tuple[list[str], int, int]:
        """Read tensor names, element count and bytes without materializing data."""
        if self.use_safetensors:
            from safetensors import safe_open

            with safe_open(path, framework="pt") as f:
                params = list(f.keys())
                numel = sum(math.prod(f.get_slice(name).get_shape()) for name in params)
            # A validated safetensors file stores all tensor bytes after its
            # eight-byte header length and JSON header, with no gaps or padding.
            with open(path, "rb") as f:
                header_size = int.from_bytes(f.read(8), "little")
            size_bytes = os.path.getsize(path) - 8 - header_size
            return params, numel, size_bytes
        else:
            sd = torch.load(path, map_location="meta")
            return list(sd.keys()), sum(t.numel() for t in sd.values()), sum(t.nbytes for t in sd.values())

    @property
    def output_dir(self) -> str:
        """Derive the output directory from the current CompressContext at access time.

        Reading from context rather than caching the path at construction time ensures
        the ShardWriter always uses the final export directory even if
        ``CompressContext.output_dir`` is updated after the ShardWriter was created
        (e.g. by ``_get_export_dir()`` in ``quantize_and_save()``).
        """
        compress_context = CompressContext.get_context()
        formats = compress_context.formats
        base_dir = _get_save_folder_name(formats[0])
        subfolder = getattr(self.model, "_autoround_pipeline_subfolder", None)
        if subfolder:
            base_dir = os.path.join(base_dir, subfolder)
        return os.path.join(base_dir, "")

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton state so the next instantiation creates a fresh ShardWriter."""
        cls._initialized = False
        cls._instance = None

    @classmethod
    def get_shard_writer(cls, *args, **kwargs) -> Optional["ShardWriter"]:
        """Return the current singleton instance, or None if not yet initialized.

        Callers that require a valid writer should guard the result with
        ``if self.compress_context.is_immediate_saving`` before use.
        """
        return cls._instance

    def _parse_size(self, size_str: str) -> int:
        if isinstance(size_str, int):
            return size_str
        s = size_str.strip().upper()
        units = {"GB": 1024**3, "MB": 1024**2, "KB": 1024, "B": 1}
        for unit, mult in units.items():
            if s.endswith(unit):
                return int(float(s[: -len(unit)]) * mult)
        return int(s)

    def _check_safetensors(self) -> bool:
        if self.safe_serialization:
            try:
                import safetensors.torch

                return True
            except ImportError:
                logger.warning("safetensors not installed; falling back to torch.save.")
        return False

    def save_module(self, m: torch.nn.Module, name: str | None = None) -> None:
        """Extracts and accumulates tensors from a module."""
        prefix = name if name is not None else getattr(m, "global_name", "model")
        sd = m.state_dict()

        for k, v in sd.items():
            if not isinstance(v, torch.Tensor):
                continue
            if is_attention_calibration_tensor_name(k):
                continue
            param_name = f"{prefix}.{k}"
            self._add_tensor(param_name, v)

    def _expand_fused_experts(self, name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]] | None:
        """Expand a fused 3D expert parameter into per-expert 2D weight tensors.

        Non-quantized MoE modules (e.g. thinker in Qwen3-Omni) are kept fused
        during quantization to prevent memory eviction under disk offloading.
        This method converts them to the per-expert checkpoint format at save time.

        Talker MoE modules stay fused during quantization, but save_pretrained
        still needs concrete per-expert 2D checkpoint keys. Saving the original
        fused tensor under a reverse-mapped wildcard key (for example
        ``experts.*.gate_proj.weight``) breaks reload.

        Returns:
            List of (key, 2D tensor) pairs, or None if not a fused expert param.
        """
        from auto_round.modeling.fused_moe.replace_modules import MOE_SKIP_PREFIXES
        from auto_round.utils.model_free_utils import split_fused_expert_tensors

        parts = name.rsplit(".", 1)
        if len(parts) != 2:
            return None
        prefix, attr_name = parts

        model_type = getattr(getattr(self.model, "config", None), "model_type", None)
        skip_prefixes = MOE_SKIP_PREFIXES.get(model_type, []) if model_type is not None else []
        if not any(
            prefix == skip_prefix.rstrip(".") or prefix.startswith(skip_prefix) for skip_prefix in skip_prefixes
        ):
            return None

        expanded = split_fused_expert_tensors({name: tensor})
        if set(expanded) == {name}:
            return None
        return list(expanded.items())

    def _split_merged_concat(self, name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]] | None:
        """Split a merged model-side concat param back into its checkpoint shards.

        Some families store a parameter as several numbered shards on disk and
        concatenate them into one model-side tensor on load (e.g. Qwen3-Next
        "Flash" PLE n-gram embeddings: ``...ngram_embedding.shard_<i>.weight`` ->
        ``...ngram_embedding.weight``). ``save_pretrained`` reverses this
        automatically; this immediate-saving path must replay the inverse so the
        checkpoint keeps its original shards instead of one unusable blob.

        Returns a list of ``(shard_name, shard_tensor)`` pairs, or ``None`` when
        *name* is not such a merged concat parameter.
        """
        from auto_round.utils.disk_stream_util import split_merged_concat_tensor

        config = getattr(self.model, "config", None)
        try:
            return split_merged_concat_tensor(config, name, tensor)
        except Exception as e:  # pragma: no cover - never break saving on a split attempt
            logger.warning("Failed to split merged concat tensor '%s' (%s); saving it as-is.", name, e)
            return None

    def _add_tensor(self, name: str, tensor: torch.Tensor):
        if is_attention_calibration_tensor_name(name):
            return

        if isinstance(tensor, torch.Tensor) and tensor.device.type == "meta":
            self.skipped_meta_tensors.append(name)
            return

        # Guard against duplicate saving of the same parameter
        if name in self._all_saved or name in self.current_shard_tensors:
            return

        # Expand fused 3D expert parameters into per-expert 2D tensors if necessary
        if tensor.dim() == 3:
            expanded = self._expand_fused_experts(name, tensor)
            if expanded is not None:
                self._all_saved.add(name)
                for sub_name, sub_tensor in expanded:
                    self._add_tensor(sub_name, sub_tensor)
                return

        # Split a merged model-side concat parameter (e.g. Qwen3-Next "Flash" PLE
        # n-gram embedding, merged from ``shard_<i>.weight`` on load) back into its
        # numbered checkpoint shards. ``save_pretrained`` does this automatically,
        # but this immediate-saving path bypasses it, so replay the inverse here --
        # otherwise a single, unusable ``[sum_rows, dim]`` blob is written.
        split = self._split_merged_concat(name, tensor)
        if split is not None:
            self._all_saved.add(name)
            for sub_name, sub_tensor in split:
                self._add_tensor(sub_name, sub_tensor)
            return

        name = self._checkpoint_name(name)
        if name in self._all_saved or name in self.current_shard_tensors:
            return

        t_size = tensor.nbytes
        self.total_param_elems += tensor.numel()
        self.total_param_size_bytes += t_size
        tensor = tensor.detach().cpu()
        # Keep an oversized tensor with any buffered tensors so it does not
        # leave a tiny shard immediately before its own shard.
        if t_size > self.max_shard_size:
            self.current_shard_tensors[name] = tensor
            self.current_shard_size += t_size
            self._flush_shard()
        # If adding exceeds limit, flush first
        elif self.current_shard_size + t_size > self.max_shard_size and self.current_shard_size > 0:
            self._flush_shard()
            self.current_shard_tensors[name] = tensor
            self.current_shard_size = t_size
        else:
            self.current_shard_tensors[name] = tensor
            self.current_shard_size += t_size

    def _checkpoint_name(self, name: str) -> str:
        """Use the serialized namespace for both saving and resume comparisons."""
        if self.reverse_weight_transforms is not None:
            return revert_name_with_weight_transforms(name, self.reverse_weight_transforms)
        return revert_checkpoint_conversion_mapping(name, self.reverse_checkpoint_conversion_mapping)

    def _handle_tied_weights(self):
        """
        Detects tied weights in the current shard and ensures they are only saved once.
        This is done by tracking storage pointers of tensors and skipping duplicates.
        """
        storage_map = set()
        filtered_tensors = {}

        for name, tensor in self.current_shard_tensors.items():
            if not isinstance(tensor, torch.Tensor):
                filtered_tensors[name] = tensor
                continue

            ptr = tensor.untyped_storage().data_ptr() + tensor.storage_offset() * tensor.element_size()
            if ptr not in storage_map:
                storage_map.add(ptr)
                filtered_tensors[name] = tensor
        self.current_shard_tensors = filtered_tensors

    def _flush_shard(self):
        if not self.current_shard_tensors:
            return

        if envs.AR_RESUME_DIR and not self._existing_shards_discovered:
            self._discover_existing_shards()
            self._existing_shards_discovered = True

        self.shard_counter += 1
        output_dir = self.output_dir
        os.makedirs(output_dir, exist_ok=True)
        tmp_name = f"model-shard-{self.shard_counter:05d}.{self.shard_suffix}"
        tmp_path = os.path.join(output_dir, tmp_name)
        self._handle_tied_weights()

        if self.use_safetensors:
            from safetensors.torch import save_file

            # Ensure tensors are contiguous in-place to avoid duplicating them in a separate dict,
            # which can increase peak RAM usage during saving.
            for k, v in list(self.current_shard_tensors.items()):
                if isinstance(v, torch.Tensor) and not v.is_contiguous():
                    self.current_shard_tensors[k] = v.contiguous()
            save_file(self.current_shard_tensors, tmp_path)
        else:
            torch.save(self.current_shard_tensors, tmp_path)

        saved_params = list(self.current_shard_tensors.keys())
        self.shard_meta.append({"tmp_file": tmp_name, "params": saved_params, "dir": output_dir})
        self._all_saved.update(saved_params)

        # Offload logic: move modules to meta device once all params are saved
        self._offload_to_meta(saved_params)

        self.current_shard_tensors = OrderedDict()
        self.current_shard_size = 0

    def _offload_to_meta(self, saved_params):
        """Attempts to move fully saved modules to the 'meta' device to free RAM."""
        for param_full_name in saved_params:
            module_path = param_full_name.rsplit(".", 1)[0]

            module = get_module(self.model, module_path)
            # Check if all parameters of this module are now in '_all_saved'
            if (
                module is not None
                and isinstance(module, torch.nn.Module)
                and all(f"{module_path}.{k}" in self._all_saved for k in module.state_dict().keys())
            ):
                module.to("meta")

    def finalize(self) -> None:
        """Saves remaining weights, renames files, and writes the index JSON."""
        # Adopt the shards of a run this one resumed from before deciding which
        # weights are still missing, otherwise their tensors look unsaved here.
        if envs.AR_RESUME_DIR and not self._existing_shards_discovered:
            self._discover_existing_shards()
            self._existing_shards_discovered = True

        # 1. Capture remaining weights not yet saved
        full_sd = self.model.state_dict()
        tie_word_embeddings = False
        if hasattr(self.model, "config") and hasattr(self.model.config, "tie_word_embeddings"):
            tie_word_embeddings = self.model.config.tie_word_embeddings

        # Modules whose packed tensors were already written, e.g. by a previous
        # run this one resumed from. Such a module is skipped by tuning, so the
        # model tree still holds its original floating-point weight under a name
        # that never matches the packed one.
        packed_layers = {
            pname.rsplit(".", 1)[0] for pname in self._all_saved if pname.rsplit(".", 1)[-1] in PACKED_WEIGHT_NAMES
        }

        finalize_skipped_meta_tensors = []
        stale_unpacked_tensors = []
        for pname, tensor in full_sd.items():
            checkpoint_name = self._checkpoint_name(pname)
            if pname in self._all_saved or checkpoint_name in self._all_saved:
                continue
            if tensor.device.type == "meta":
                continue
            layer_name = ".".join(pname.split(".")[:-1])
            if pname.rsplit(".", 1)[-1] == "weight" and checkpoint_name.rsplit(".", 1)[0] in packed_layers:
                # Writing it would put the module in the checkpoint twice: once
                # packed and once as the stale floating-point weight.
                stale_unpacked_tensors.append(pname)
                continue
            if self.lm_head_name is not None and layer_name == self.lm_head_name and tie_word_embeddings:
                lm_head_module = get_module(self.model, self.lm_head_name)
                # Some models use the embedding itself as their output head.
                # Only a separate head is redundant when weights are tied.
                if not isinstance(lm_head_module, torch.nn.Embedding):
                    lm_head_module.to("meta")  # Avoid saving the separate tied head twice.
                    continue
            self._add_tensor(pname, tensor.detach().to("cpu"))

        if stale_unpacked_tensors:
            logger.info(
                f"Skipped {len(stale_unpacked_tensors)} unpacked weight(s) of already-packed modules, "
                f"e.g. {stale_unpacked_tensors[:3]}."
            )

        self._flush_shard()
        if self._existing_shards_discovered:
            self._offload_to_meta(self._all_saved)
            for pname in stale_unpacked_tensors:
                stale_mod = get_module(self.model, pname.rsplit(".", 1)[0])
                if stale_mod is not None and isinstance(stale_mod, torch.nn.Module):
                    stale_mod.to("meta")

        total_skipped = len(self.skipped_meta_tensors) + len(finalize_skipped_meta_tensors)
        if total_skipped > 0:
            examples = (self.skipped_meta_tensors + finalize_skipped_meta_tensors)[:5]

        # 2. Rename temp files to HF standard and map weights
        if self.shard_counter == 0:
            logger.warning("No tensors saved.")
            return

        output_dir = self.output_dir
        for idx, meta in enumerate(self.shard_meta, start=1):
            shard_dir = meta.get("dir", output_dir)
            old_path = os.path.join(shard_dir, meta["tmp_file"])
            new_name = (
                f"model.{self.shard_suffix}"
                if self.shard_counter == 1
                else f"model-{idx:05d}-of-{self.shard_counter:05d}.{self.shard_suffix}"
            )
            new_path = os.path.join(shard_dir, new_name)
            # os.rename() refuses to replace an existing file on Windows
            # (FileExistsError / WinError 183) while POSIX silently overwrites
            # it, so re-saving into a directory that already holds
            # model.safetensors failed on Windows only.
            os.replace(old_path, new_path)
            for p in meta["params"]:
                self.global_weight_map[p] = new_name

        # 3. Write Index JSON
        index_ext = "safetensors.index.json" if self.use_safetensors else "bin.index.json"
        index_path = os.path.join(output_dir, f"model.{index_ext}")

        index_data = {
            "metadata": {
                "format": "safetensors" if self.use_safetensors else "pytorch",
                "total_shards": self.shard_counter,
                "total_parameters": int(self.total_param_elems),
                "total_size": int(self.total_param_size_bytes),
            },
            "weight_map": self.global_weight_map,
        }

        if self.shard_counter > 1:
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(index_data, f, indent=2)

        logger.info(f"model has been saved to {self.output_dir}")

    @torch.no_grad()
    def write(self, m: torch.nn.Module = None, name: str | None = None, is_finalize: bool = False) -> None:
        if m is None and name is None and not is_finalize and not is_finalize:
            raise ValueError("Must specify either name or m")
        if m is None and name is not None:
            m = get_module(self.model, name)
            # Perform the save
        if m is not None:
            self.save_module(m, name)

        if is_finalize:
            self.finalize()
            ShardWriter._initialized = False
            ShardWriter._instance = None
