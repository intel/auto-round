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

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass

import torch

from auto_round.modeling.fused_moe.fusion_spec import MoETensorSource, iter_moe_fusion_views
from auto_round.utils import logger


@dataclass(frozen=True)
class RestoredTensor:
    checkpoint_name: str
    tensor_fn: Callable[[], torch.Tensor]
    hf_names: tuple[str, ...]
    transform_kind: str
    moe_sources: tuple[MoETensorSource, ...] = ()


def _resolve_live_tensor(model, full_key: str, fallback: torch.Tensor) -> torch.Tensor:
    if not hasattr(model, "named_modules"):
        return fallback
    parts = full_key.split(".")
    target = model
    for part in parts[:-1]:
        target = getattr(target, part, None)
        if target is None:
            return fallback
    live = getattr(target, parts[-1], None)
    return live if isinstance(live, torch.Tensor) else fallback


class HFCheckpointRestorer:
    """Expose a Transformers model state dict as checkpoint-style tensors.

    Transformers may rename or structurally convert checkpoint tensors while loading
    a model. GGUF conversion expects the original checkpoint namespace, while
    AutoRound layer config is keyed by live HF module names. This restorer keeps
    both names available.
    """

    _SUPPORTED_OPS = {"Chunk", "Concatenate", "MergeModulelist", "SplitModulelist"}

    def __init__(self, model, completed_hf_names=None, before_realize=None):
        self.model = model
        self.completed_hf_names = completed_hf_names or set()
        self.before_realize = before_realize

    def iter_tensors(self) -> Iterator[RestoredTensor]:
        state_dict = self.model.state_dict()
        source_order = {name: index for index, name in enumerate(state_dict)}
        moe_source_names = set()
        ordered_tensors = []
        moe_views = iter_moe_fusion_views(self.model) if hasattr(self.model, "named_modules") else ()
        for view in moe_views:
            hf_names = tuple(name for source in view.sources for name in source.hf_names)
            completed = [name for name in hf_names if name in self.completed_hf_names]
            if len(completed) == len(hf_names):
                # Already packed (and freed) by a previous block; the sources are
                # expected to be gone from state_dict, so skip the presence check.
                moe_source_names.update(hf_names)
                continue
            if completed:
                incomplete = [name for name in hf_names if name not in self.completed_hf_names]
                raise ValueError(
                    f"Cannot restore {view.checkpoint_name} from partially completed sources; "
                    f"incomplete sources: {', '.join(incomplete)}"
                )
            missing = [name for name in hf_names if name not in source_order]
            if missing:
                raise ValueError(
                    f"Cannot restore {view.checkpoint_name}; missing state-dict sources: {', '.join(missing)}"
                )
            moe_source_names.update(hf_names)
            ordered_tensors.append(
                (
                    min(source_order[name] for name in hf_names),
                    RestoredTensor(
                        checkpoint_name=view.checkpoint_name,
                        tensor_fn=view.tensor_fn,
                        hf_names=hf_names,
                        transform_kind="moe_refusion",
                        moe_sources=view.sources,
                    ),
                )
            )

        weight_conversions = self._get_weight_conversions()
        if not weight_conversions:
            for index, (name, tensor) in enumerate(state_dict.items()):
                if name in moe_source_names:
                    continue
                if name in self.completed_hf_names:
                    continue
                tensor_fn = (
                    (lambda key=name, fb=tensor: _resolve_live_tensor(self.model, key, fb))
                    if self.before_realize is not None
                    else (lambda tensor=tensor: tensor)
                )
                ordered_tensors.append((index, RestoredTensor(name, tensor_fn, (name,), "passthrough")))
            for _, restored in sorted(ordered_tensors, key=lambda item: item[0]):
                if self.before_realize is not None:
                    self.before_realize(restored.hf_names)
                yield restored
            return

        inverted_transforms = self._get_inverted_transforms(weight_conversions)
        inverted_converters = [transform for transform in inverted_transforms if self._is_weight_converter(transform)]
        inverted_renamings = [
            transform for transform in inverted_transforms if not self._is_weight_converter(transform)
        ]
        pattern_to_converter = {
            pattern: converter for converter in inverted_converters for pattern in converter.source_patterns
        }

        conversion_entries = defaultdict(list)
        converter_templates = {}
        converter_lineage = defaultdict(list)
        converter_fallback_tensors = defaultdict(list)
        converter_order = {}
        for index, (original_key, tensor) in enumerate(state_dict.items()):
            if original_key in moe_source_names:
                continue
            converter_key, matched_pattern = self._rename_source_key(original_key, [], inverted_converters)
            checkpoint_key, _ = self._rename_source_key(converter_key, inverted_renamings, [])
            tensor_fn = (
                (lambda key=original_key, fb=tensor: _resolve_live_tensor(self.model, key, fb))
                if self.before_realize is not None
                else (lambda tensor=tensor: tensor)
            )

            if matched_pattern is None:
                if original_key in self.completed_hf_names:
                    continue
                transform_kind = "rename" if checkpoint_key != original_key else "passthrough"
                ordered_tensors.append(
                    (
                        index,
                        RestoredTensor(
                            checkpoint_key,
                            tensor_fn,
                            (original_key,),
                            transform_kind,
                        ),
                    )
                )
                continue

            converter_templates.setdefault(converter_key, pattern_to_converter[matched_pattern])
            conversion_entries[converter_key].append((checkpoint_key, original_key, matched_pattern, tensor))
            converter_lineage[converter_key].append(original_key)
            converter_order.setdefault(converter_key, index)
            converter_fallback_tensors[converter_key].append(
                RestoredTensor(checkpoint_key, tensor_fn, (original_key,), "passthrough")
            )

        def _realize_converter(layer_name):
            lineage = tuple(dict.fromkeys(converter_lineage[layer_name]))
            if self.before_realize is not None:
                self.before_realize(lineage)
            mapping = deepcopy(converter_templates[layer_name])
            for checkpoint_key, original_key, matched_pattern, fb_tensor in conversion_entries[layer_name]:
                live_t = (
                    _resolve_live_tensor(self.model, original_key, fb_tensor)
                    if self.before_realize is not None
                    else fb_tensor
                )
                mapping.add_tensor(checkpoint_key, original_key, matched_pattern, live_t)
            try:
                realized = mapping.convert(layer_name, model=self.model, config=getattr(self.model, "config", None))
            except Exception as exc:
                logger.debug(
                    "gguf: falling back to original tensors for failed Transformers weight conversion %s: %s",
                    layer_name,
                    exc,
                )
                return list(converter_fallback_tensors[layer_name])

            normalized_realized = []
            for target_name, tensor in sorted(realized.items()):
                if self._is_weight_converter(mapping):
                    target_name, _ = self._rename_source_key(target_name, inverted_renamings, [])
                tensor = tensor[0] if isinstance(tensor, list) else tensor
                if tensor is None or tensor.numel() == 0:
                    logger.debug(
                        "gguf: falling back to original tensors for empty Transformers weight conversion %s",
                        layer_name,
                    )
                    return list(converter_fallback_tensors[layer_name])
                normalized_realized.append((target_name, tensor))
            return [
                RestoredTensor(
                    target_name,
                    lambda tensor=tensor: tensor,
                    lineage,
                    "converter",
                )
                for target_name, tensor in normalized_realized
            ]

        for layer_name in sorted(conversion_entries):
            if all(name in self.completed_hf_names for name in converter_lineage[layer_name]):
                continue
            if self.before_realize is None:
                for restored in _realize_converter(layer_name):
                    ordered_tensors.append((converter_order[layer_name], restored))
            else:
                ordered_tensors.append((converter_order[layer_name], lambda ln=layer_name: _realize_converter(ln)))

        for _, entry in sorted(ordered_tensors, key=lambda item: item[0]):
            if callable(entry):
                for restored in entry():
                    yield restored
            else:
                if self.before_realize is not None:
                    self.before_realize(entry.hf_names)
                yield entry

    def _get_weight_conversions(self):
        weight_conversions = getattr(self.model, "_weight_conversions", None)
        if weight_conversions is not None:
            return weight_conversions

        try:
            from transformers.conversion_mapping import get_model_conversion_mapping
            from transformers.core_model_loading import PrefixChange
        except Exception:
            return None

        try:
            conversions = get_model_conversion_mapping(self.model, add_legacy=False)
        except Exception as exc:
            logger.warning("gguf: unable to get Transformers weight conversion mapping: %s", exc)
            return None

        # Match Transformers' own fallback in revert_weight_conversion: if the
        # model was not loaded through from_pretrained, do not invent prefix adds.
        conversions = [conversion for conversion in conversions if not isinstance(conversion, PrefixChange)]
        return conversions or None

    def _get_inverted_transforms(self, weight_conversions):
        inverted = []
        for transform in weight_conversions[::-1]:
            try:
                reversed_transform = transform.reverse_transform()
            except Exception as exc:
                logger.warning("gguf: skipping non-reversible Transformers weight transform %s: %s", transform, exc)
                continue
            if self._is_weight_converter(reversed_transform) and not self._is_supported_converter(reversed_transform):
                logger.warning("gguf: skipping unsupported Transformers weight converter %s", reversed_transform)
                continue
            inverted.append(reversed_transform)
        return inverted

    def _is_supported_converter(self, converter):
        return all(type(op).__name__ in self._SUPPORTED_OPS for op in getattr(converter, "operations", ()))

    @staticmethod
    def _is_weight_converter(transform):
        try:
            from transformers.core_model_loading import WeightConverter
        except Exception:
            return False
        return isinstance(transform, WeightConverter)

    @staticmethod
    def _rename_source_key(source_key, weight_renamings, weight_converters):
        from transformers.core_model_loading import rename_source_key

        return rename_source_key(source_key, weight_renamings, weight_converters)
