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

"""Per-block staging writer for GGUF immediate saving and resumable export."""

from __future__ import annotations

import errno
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import torch

from auto_round import envs
from auto_round.compressors.utils import _get_save_folder_name
from auto_round.context.compress import CompressContext
from auto_round.logger import logger
from auto_round.utils import get_module
from auto_round.utils.offload import OffloadManager

_INDEX_FILENAME = "_staging_index.json"
_RESUME_MANIFEST_FILENAME = "resume_manifest.json"

# Conservative average bytes-per-parameter estimates for target GGUF files.
_GGUF_BYTES_PER_PARAM_PREFIX: tuple[tuple[str, float], ...] = (
    ("f32", 4.0),
    ("f16", 2.0),
    ("bf16", 2.0),
    ("q8", 1.07),
    ("q6", 0.83),
    ("q5", 0.70),
    ("q4", 0.58),
    ("q3", 0.46),
    ("q2", 0.36),
)


def _estimate_gguf_bytes_per_param(format_name: str) -> float:
    qtype = format_name.split(":")[-1].lower()
    for prefix, bpp in _GGUF_BYTES_PER_PARAM_PREFIX:
        if qtype.startswith(prefix):
            return bpp
    return 0.65


def _nearest_existing_dir(path: str) -> str:
    cur = os.path.abspath(path)
    while cur and not os.path.exists(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return cur or os.getcwd()


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_gguf_stage_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


class GGUFStagingWriter:
    """Stages tuned blocks to disk during quantization for single-pass GGUF export.

    Implements the same ``write()`` / ``_flush_shard()`` lifecycle contract used by
    :class:`~auto_round.compressors.shard_writer.ShardWriter` so ``CompressionOrchestrator``
    treats GGUF identically to safetensors formats for ``low_cpu_mem_usage``,
    ``is_immediate_saving``, and ``AR_RESUME_DIR``.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self._module_to_name: dict[torch.nn.Module, str] = {mod: path for path, mod in model.named_modules() if path}
        self._tied_module_prefixes: set[str] = self._detect_tied_modules(model)
        self._offloader: OffloadManager | None = None
        self._staged_modules: set[str] = set()
        self._discovered = False
        self._resume_bound = False
        self._run_signature: str | None = None
        self._created_at: str | None = None
        self._active_module: str | None = None
        model._gguf_staging_writer = self

    @staticmethod
    def _detect_tied_modules(model: torch.nn.Module) -> set[str]:
        seen_ptrs: dict[int, str] = {}
        tied_prefixes: set[str] = set()
        for name, param in model.named_parameters(remove_duplicate=False):
            if param is None or param.device.type == "meta" or param.numel() == 0:
                continue
            ptr = param.untyped_storage().data_ptr() + param.storage_offset() * param.element_size()
            mod_name = name.rsplit(".", 1)[0] if "." in name else name
            if ptr in seen_ptrs:
                tied_prefixes.add(seen_ptrs[ptr])
                tied_prefixes.add(mod_name)
            else:
                seen_ptrs[ptr] = mod_name
        for key in getattr(model, "_tied_weights_keys", None) or ():
            mod_name = key.rsplit(".", 1)[0] if "." in key else key
            tied_prefixes.add(mod_name)
        return tied_prefixes

    @property
    def staging_dir(self) -> str:
        compress_context = CompressContext.get_context()
        formats = compress_context.formats
        base_dir = _get_save_folder_name(formats[0])
        return os.path.join(base_dir, ".gguf_staging")

    @property
    def _index_path(self) -> Path:
        return Path(self.staging_dir) / _INDEX_FILENAME

    def _ensure_offloader(self) -> OffloadManager:
        if not self._discovered:
            self._discovered = True
            if not self._resume_bound and os.path.isdir(self.staging_dir):
                shutil.rmtree(self.staging_dir, ignore_errors=True)
        if self._offloader is None or self._offloader._explicit_offload_dir != self.staging_dir:
            self._offloader = OffloadManager(
                enabled=True,
                mode="offload",
                offload_dir=self.staging_dir,
                retain_saved_entries=True,
            )
        return self._offloader

    def bind_resume_state(self, run_signature: str, completed_blocks: set[str]) -> set[str]:
        """Validate prior staged blocks against ``ResumeState``'s signature and completed block set.

        Stale staging directories from a different model/scheme/dataset or incomplete
        staged prefixes are discarded so incompatible tensors never leak into export.
        """
        self._resume_bound = True
        self._discovered = True
        self._run_signature = run_signature
        sdir = self.staging_dir
        index_path = self._index_path

        def _reset_clean() -> set[str]:
            if os.path.isdir(sdir):
                shutil.rmtree(sdir, ignore_errors=True)
            self._staged_modules.clear()
            self._created_at = None
            self._offloader = None
            self._ensure_offloader()
            return set()

        if not completed_blocks or not index_path.is_file():
            return _reset_clean()

        try:
            with open(index_path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            logger.warning("GGUFStagingWriter: failed to read %s (%s); discarding staged blocks.", index_path, exc)
            return _reset_clean()

        if data.get("run_signature") != run_signature:
            logger.info(
                "GGUFStagingWriter: staging index in %s belongs to a different run; discarding stale staged blocks.",
                sdir,
            )
            return _reset_clean()

        existing_created_at = data.get("created_at")
        if isinstance(existing_created_at, str) and existing_created_at:
            self._created_at = existing_created_at

        offloader = self._ensure_offloader()
        offloader._ensure_dir()
        valid_files: set[str] = {_INDEX_FILENAME}
        for mod_name in data.get("modules", []):
            if mod_name not in completed_blocks:
                continue
            fname = f"{mod_name.replace('.', '_')}.safetensors"
            save_path = os.path.join(sdir, fname)
            if not os.path.isfile(save_path):
                continue
            self._staged_modules.add(mod_name)
            offloader._saved[mod_name] = {"save_path": save_path}
            valid_files.add(fname)

        if not completed_blocks.issubset(self._staged_modules):
            logger.warning(
                "GGUFStagingWriter: staged files incomplete in %s (%d/%d completed blocks found); "
                "restarting staging from scratch.",
                sdir,
                len(self._staged_modules),
                len(completed_blocks),
            )
            return _reset_clean()

        for entry in os.listdir(sdir):
            if entry not in valid_files:
                entry_path = os.path.join(sdir, entry)
                try:
                    if os.path.isdir(entry_path):
                        shutil.rmtree(entry_path, ignore_errors=True)
                    else:
                        os.remove(entry_path)
                except OSError:
                    pass

        for mod_name in sorted(self._staged_modules):
            mod = get_module(self.model, mod_name)
            if mod is not None:
                offloader._clear(mod, block_name=mod_name)

        self._persist_index()
        logger.info(
            "GGUFStagingWriter: adopted %d verified staged block(s) in %s from previous run.",
            len(self._staged_modules),
            sdir,
        )
        return set(self._staged_modules)

    def _persist_index(self) -> None:
        if self._created_at is None:
            self._created_at = datetime.now(UTC).isoformat()
        _atomic_write_json(
            self._index_path,
            {
                "run_signature": self._run_signature,
                "modules": sorted(self._staged_modules),
                "created_at": self._created_at,
                "pid": os.getpid(),
                "model_id": getattr(self.model, "name_or_path", None),
                "resumable": self._resume_bound,
            },
        )

    def has_resume_manifest(self) -> bool:
        """Return True if AR_RESUME_DIR contains a resume manifest matching this run with completed blocks."""
        resume_dir = envs.AR_RESUME_DIR
        if not resume_dir or not os.path.isdir(resume_dir) or not self._run_signature:
            return False
        valid_sigs = set(self._run_signature.split("|"))
        manifest_paths: list[str] = []
        root_manifest = os.path.join(resume_dir, _RESUME_MANIFEST_FILENAME)
        if os.path.isfile(root_manifest):
            manifest_paths.append(root_manifest)
        try:
            for entry in os.scandir(resume_dir):
                if entry.is_dir():
                    candidate = os.path.join(entry.path, _RESUME_MANIFEST_FILENAME)
                    if os.path.isfile(candidate):
                        manifest_paths.append(candidate)
        except OSError:
            return False
        for mpath in manifest_paths:
            try:
                with open(mpath, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if data.get("signature") in valid_sigs and bool(data.get("completed_blocks")):
                return True
        return False

    def should_retain_on_failure(self) -> bool:
        """Retain staging on failure only when this run can actually be resumed from disk."""
        return bool(self._resume_bound and self.has_resume_manifest())

    def estimate_required_disk_bytes(self) -> tuple[int, int, int]:
        """Estimate (staging_bytes, target_gguf_bytes, total_peak_bytes) for immediate-saving GGUF export.

        Peak disk usage is roughly:
        ``staging (1x model weights) + spool (1x target GGUF) + final (1x target GGUF)``.
        """
        seen_ptrs: set[int] = set()
        total_params = 0
        staging_bytes = 0
        for param in self.model.parameters():
            if param is None or param.numel() == 0:
                continue
            if param.device.type != "meta":
                ptr = param.untyped_storage().data_ptr() + param.storage_offset() * param.element_size()
                if ptr in seen_ptrs:
                    continue
                seen_ptrs.add(ptr)
            total_params += param.numel()
            staging_bytes += param.numel() * param.element_size()

        format_name = "gguf:auto"
        try:
            compress_context = CompressContext.get_context()
            if compress_context.formats:
                format_name = str(compress_context.formats[0])
        except Exception:
            pass
        gguf_bytes = int(total_params * _estimate_gguf_bytes_per_param(format_name))
        total_peak_bytes = staging_bytes + 2 * gguf_bytes
        return staging_bytes, gguf_bytes, total_peak_bytes

    def check_disk_space_budget(self) -> None:
        """Fail fast before tuning starts if the output filesystem cannot hold staging + spool + final GGUF."""
        if not self._resume_bound and not envs.AR_RESUME_DIR and os.path.isdir(self.staging_dir):
            shutil.rmtree(self.staging_dir, ignore_errors=True)
        staging_bytes, gguf_bytes, required_bytes = self.estimate_required_disk_bytes()
        if required_bytes <= 0:
            return
        base_dir = os.path.dirname(self.staging_dir)
        check_dir = _nearest_existing_dir(base_dir)
        free_bytes = shutil.disk_usage(check_dir).free
        if free_bytes < required_bytes:
            gib = 1024**3
            raise OSError(
                errno.ENOSPC,
                f"Insufficient disk space in {base_dir} for GGUF export: "
                f"need ~{required_bytes / gib:.2f} GB "
                f"(staging ~{staging_bytes / gib:.2f} GB + spool & final GGUF ~{2 * gguf_bytes / gib:.2f} GB), "
                f"but only {free_bytes / gib:.2f} GB available.",
            )

    def _is_tied_or_nested(self, mod_name: str) -> bool:
        if any(
            mod_name == t or mod_name.startswith(f"{t}.") or t.startswith(f"{mod_name}.")
            for t in self._tied_module_prefixes
        ):
            return True
        return any(mod_name != existing and mod_name.startswith(f"{existing}.") for existing in self._staged_modules)

    def _stage_module(self, mod_name: str) -> None:
        if not mod_name or self._is_tied_or_nested(mod_name):
            return
        offloader = self._ensure_offloader()
        offloader.offload(self.model, mod_name, overwrite=True)
        if offloader.has(mod_name):
            self._staged_modules.add(mod_name)
            self._persist_index()

    @torch.no_grad()
    def write(self, m: torch.nn.Module | None = None, name: str | None = None, is_finalize: bool = False) -> None:
        if m is None and name is None and not is_finalize:
            raise ValueError("Must specify either name or m")

        pending_names: set[str] = set()
        if m is not None or name is not None:
            resolved_name = name
            if resolved_name is None and m is not None:
                resolved_name = getattr(m, "global_name", None) or self._module_to_name.get(m)
            if resolved_name is not None:
                pending_names.add(resolved_name)
            elif m is not None:
                for child in m.children():
                    child_name = getattr(child, "global_name", None) or self._module_to_name.get(child)
                    if child_name is not None:
                        pending_names.add(child_name)

        self._ensure_offloader()

        for target_name in sorted(pending_names):
            if m is not None or name is not None:
                if name == target_name or (
                    m is not None
                    and (
                        getattr(m, "global_name", None) == target_name
                        or self._module_to_name.get(m) == target_name
                        or any(
                            getattr(c, "global_name", None) == target_name or self._module_to_name.get(c) == target_name
                            for c in m.children()
                        )
                    )
                ):
                    self._stage_module(target_name)

        if is_finalize:
            # Stage any untied quantized outside-block leaf modules (e.g. embed_tokens,
            # lm_head) so an export crash preserves their quantized state on disk too.
            for mod_path, mod in self.model.named_modules():
                if not mod_path or any(mod.children()):
                    continue
                if mod_path in self._staged_modules and mod_path not in pending_names:
                    continue
                if self._is_tied_or_nested(mod_path):
                    continue
                has_real_param = any(
                    p is not None and p.device.type != "meta" and p.numel() > 0 for p in mod.parameters(recurse=False)
                )
                has_quant_attr = any(
                    isinstance(getattr(mod, attr, None), torch.Tensor)
                    for attr in ("scale", "zp", "w_d_scale", "w_d_wmin", "w_wmin", "imatrix")
                )
                if has_real_param and has_quant_attr:
                    self._stage_module(mod_path)

    def _flush_shard(self) -> None:
        # Each _stage_module() call atomically writes and replaces both the
        # module safetensors file and _staging_index.json.
        return

    def owner_for_key(self, hf_key: str) -> str | None:
        for mod_name in self._staged_modules:
            if hf_key == mod_name or hf_key.startswith(f"{mod_name}."):
                return mod_name
        return None

    def _reload_owner(self, owner: str) -> None:
        offloader = self._ensure_offloader()
        meta = offloader._saved.get(owner)
        if not meta or not os.path.isfile(meta.get("save_path", "")):
            raise RuntimeError(f"GGUFStagingWriter: staged weights for '{owner}' are missing on disk.")
        offloader.reload(self.model, owner)
        mod = get_module(self.model, owner)
        if mod is not None:
            params = [p for p in mod.parameters() if p is not None]
            if params and (any(p.device.type == "meta" for p in params) or all(p.numel() == 0 for p in params)):
                raise RuntimeError(f"GGUFStagingWriter: failed to materialize staged weights for '{owner}'.")

    def ensure_active_for_hf_names(self, hf_names: tuple[str, ...] | list[str]) -> None:
        owners = {owner for name in hf_names if (owner := self.owner_for_key(name)) is not None}
        target_owner = next(iter(owners), None) if len(owners) == 1 else None
        if len(owners) > 1:
            # Rare cross-module view: materialize all needed owners after evicting stale active
            self.deactivate()
            for owner in sorted(owners):
                self._reload_owner(owner)
            self._active_module = ",".join(sorted(owners))
            return

        if target_owner == self._active_module:
            return
        self.deactivate()
        if target_owner is not None:
            self._reload_owner(target_owner)
            self._active_module = target_owner

    def deactivate(self) -> None:
        if self._active_module is None:
            return
        offloader = self._ensure_offloader()
        for owner in self._active_module.split(","):
            mod = get_module(self.model, owner)
            if mod is not None:
                offloader._clear(mod, block_name=owner)
        self._active_module = None

    def cleanup(self) -> None:
        sdir = None
        try:
            sdir = self.staging_dir
        except Exception:
            sdir = None
        self.deactivate()
        if self._offloader is not None:
            self._offloader.cleanup(_skip_reload=True)
            self._offloader = None
        if sdir and os.path.isdir(sdir):
            shutil.rmtree(sdir, ignore_errors=True)
        self._staged_modules.clear()
        self._created_at = None
        if getattr(self.model, "_gguf_staging_writer", None) is self:
            delattr(self.model, "_gguf_staging_writer")
