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
"""Subprocess runner and log parsers. Every quantize/eval/probe step is an isolated process."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PY = os.environ.get("E2E_PYTHON", sys.executable)
EVAL_TASK = os.environ.get("E2E_EVAL_TASK", "lambada_openai")
EVAL_LIMIT = int(os.environ.get("E2E_EVAL_LIMIT", "1000"))
SMOKE_LIMIT = int(os.environ.get("E2E_SMOKE_LIMIT", "32"))
EVAL_BS = int(os.environ.get("E2E_EVAL_BS", "16"))
CALIB_ARGS = ("--nsamples", "32", "--seqlen", "512")
# ``load`` checks: quantized perplexity may be at most this multiple of the BF16 perplexity (same task/limit).
SMOKE_PPL_RATIO = float(os.environ.get("E2E_SMOKE_PPL_RATIO", "3.0"))
PROBES = str(Path(__file__).with_name("probes.py"))
RESULT_TAG = "E2E_RESULT "


@dataclass
class RunResult:
    rc: int
    secs: float
    timed_out: bool
    log: Path

    @property
    def text(self) -> str:
        return self.log.read_text(errors="ignore") if self.log.is_file() else ""

    @property
    def ok(self) -> bool:
        return self.rc == 0 and not self.timed_out


def run(cmd: list[str], log: Path, timeout: int, env: dict[str, str] | None = None) -> RunResult:
    """Run ``cmd`` in its own process group; on timeout the whole group is killed."""
    log.parent.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
    t0 = time.monotonic()
    timed_out = False
    with open(log, "w", encoding="utf-8") as f:
        f.write(f"$ {shlex.join(cmd)}\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=full_env, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
            rc = proc.wait()
    return RunResult(rc, time.monotonic() - t0, timed_out, log)


def quant_cmd(
    model: str,
    extra: tuple[str, ...],
    args: tuple[str, ...],
    device: str,
    out_dir: Path,
    calib: bool,
    device_map: str | None = None,
):
    dm = device_map or device
    cmd = [PY, "-m", "auto_round", "--model", model, *extra, "--device_map", dm, "--output_dir", str(out_dir)]
    if calib and "--nsamples" not in args:
        cmd += list(CALIB_ARGS)
    return cmd + list(args)


def eval_cmd(model: str, device: str, limit: int) -> list[str]:
    return [
        PY,
        "-m",
        "auto_round",
        "eval",
        "--model",
        model,
        "--device_map",
        device,
        "--tasks",
        EVAL_TASK,
        "--limit",
        str(limit),
        "--eval_bs",
        str(EVAL_BS),
    ]


def probe_cmd(kind: str, **kwargs) -> list[str]:
    cmd = [PY, PROBES, kind]
    for key, value in kwargs.items():
        if value is not None:
            cmd += [f"--{key}", str(value)]
    return cmd


# ---------------------------------------------------------------- log parsers

_COMPILE_RE = re.compile(r"`torch\.compile` is (enabled|disabled)")
_NAN_RE = re.compile(r"loss[^,\n]*\bnan\b|nan loss", re.IGNORECASE)
_ACC_RE = re.compile(r"\|\s*acc\s*\|[^|]*\|\s*([0-9.]+|nan|NaN)")
_PPL_RE = re.compile(r"\|\s*perplexity\s*\|[^|]*\|\s*([0-9.eE+]+|nan|NaN|inf)")
_ERR_RE = re.compile(r"(Error|error|Traceback|Killed)")


def compile_state(text: str) -> str | None:
    found = _COMPILE_RE.findall(text)
    if not found:
        return None
    return "on" if found[-1] == "enabled" else "off"


def has_nan_loss(text: str) -> bool:
    return bool(_NAN_RE.search(text))


def _last_finite(regex: re.Pattern, text: str) -> float | None:
    vals = regex.findall(text)
    if not vals:
        return None
    try:
        val = float(vals[-1])
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_acc(text: str) -> float | None:
    """Last ``acc`` value of the lm-eval table; ``None`` if absent or NaN."""
    return _last_finite(_ACC_RE, text)


def parse_ppl(text: str) -> float | None:
    """Last ``perplexity`` value of the lm-eval table (lambada reports one); ``None`` if absent or non-finite."""
    return _last_finite(_PPL_RE, text)


def parse_probe(text: str) -> dict | None:
    for line in reversed(text.splitlines()):
        if line.startswith(RESULT_TAG):
            return json.loads(line[len(RESULT_TAG) :])
    return None


def error_hint(text: str, width: int = 200) -> str:
    lines = [ln for ln in text.splitlines() if _ERR_RE.search(ln)]
    return (lines[-1] if lines else (text.strip().splitlines() or [""])[-1])[:width]


# Frames that only run while the quantized artifact is being loaded (lm-eval HFLM init, probe loaders).
_LOAD_FRAMES = frozenset(
    {
        "from_pretrained",
        "create_from_arg_string",
        "convert_hf_model",
        "post_init",
        "load_state_dict",
        "_load_pipeline",
        "_load_quantized_denoiser",
    }
)
_FRAME_RE = re.compile(r'^\s*File "[^"]+", line \d+, in (\S+)', re.MULTILINE)


def failure_stage(text: str) -> str:
    """``FAIL-load`` if the last traceback died while loading the artifact, else ``FAIL-infer``."""
    tracebacks = text.split("Traceback (most recent call last):")
    frames = set(_FRAME_RE.findall(tracebacks[-1])) if len(tracebacks) > 1 else set()
    return "FAIL-load" if frames & _LOAD_FRAMES else "FAIL-infer"


def find_artifact(out_dir: Path) -> Path | None:
    """GGUF file, diffusion pipeline dir, or the HF checkpoint dir produced under ``out_dir``."""
    if not out_dir.is_dir():
        return None
    for pattern in ("*.gguf", "model_index.json", "config.json"):
        hits = sorted(out_dir.rglob(pattern), key=lambda p: len(p.parts))
        if hits:
            return hits[0] if pattern == "*.gguf" else hits[0].parent
    return None
