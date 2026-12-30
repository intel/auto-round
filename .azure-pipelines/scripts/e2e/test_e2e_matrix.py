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
"""Single entry point of the e2e matrix: one parametrized test per case, then the per-group ordering checks.

pytest test_e2e_matrix.py --e2e-device=cpu --e2e-group=smoke_dense
pytest test_e2e_matrix.py --e2e-group=acc_dense --e2e-case='q-(ar|rtn)$'
pytest test_e2e_matrix.py --e2e-dry-run          # list commands only
"""

import importlib.util
import os
import shlex
import shutil
import time
from pathlib import Path

import pytest

from .framework import runner
from .framework.cases import COMPILE_ASSERT_DEVICES, Case, OrderCheck
from .framework.models import CACHE_ROOT, MODELS, reference_path, resolve

NEEDS = {
    "load": ("lm_eval",),
    "acc": ("lm_eval",),
    "gguf": ("llama_cpp",),
    "vllm": ("vllm",),
    "diffusion": ("diffusers",),
    "vlm": ("PIL",),
}
MIN_PROBE_TIMEOUT = 20 * 60


class CaseFailure(Exception):
    def __init__(self, status: str, note: str, log: Path | None = None):
        super().__init__(f"{status}: {note}")
        self.status, self.note, self.log = status, note, log


def _tail(log: Path | None, n: int = 40) -> str:
    if log is None or not log.is_file():
        return ""
    return "\n".join(log.read_text(errors="ignore").splitlines()[-n:])


def _probe(case: Case, e2e, art: Path, log: Path, timeout: int, cmds: list[str], **extra) -> dict:
    kwargs = {"model": art, "device": e2e.device, **dict(case.probe), **extra}
    cmd = runner.probe_cmd(case.check, **kwargs)
    cmds.append(shlex.join(cmd))
    res = runner.run(cmd, log, timeout)
    if res.timed_out:
        raise CaseFailure("FAIL-timeout", f"{case.check} probe exceeded {timeout}s", log)
    result = runner.parse_probe(res.text) if res.rc == 0 else None
    if result is None:
        raise CaseFailure(runner.failure_stage(res.text), runner.error_hint(res.text), log)
    return result


def _check_text(case: Case, result: dict, log: Path) -> str:
    text = (result.get("text") or "").strip()
    if not result.get("finite", True):
        raise CaseFailure("FAIL-nan", "non-finite logits", log)
    if not text:
        raise CaseFailure("FAIL-infer", "empty generation", log)
    if case.expect and case.expect.lower() not in text.lower():
        raise CaseFailure("FAIL-keyword", f"expected {case.expect!r} in {text[:80]!r}", log)
    return text[:60].replace("\n", " ")


def _baseline_log(e2e, case: Case, limit: int) -> Path:
    return e2e.out / "logs" / f"baseline-{case.model}-limit{limit}.log"


def _check_ppl(case: Case, e2e, text: str, limit: int, log: Path) -> tuple[float, float | None, str]:
    """Smoke-level numerics: finite perplexity within ``max_ppl_ratio`` of BF16 on the same samples.

    Accuracy alone is not usable here: tiny/truncated models (e.g. 2-layer Qwen3) score 0 on lambada.
    """
    ppl = runner.parse_ppl(text)
    if ppl is None:
        raise CaseFailure("FAIL-nan", "perplexity missing or non-finite", log)
    base = e2e.baseline(case.model, case.group, limit)
    if base is None or base.get("ppl") is None:
        raise CaseFailure("FAIL-baseline", "BF16 perplexity baseline unavailable", _baseline_log(e2e, case, limit))
    ceiling = base["ppl"] * (case.max_ppl_ratio or runner.SMOKE_PPL_RATIO)
    if ppl > ceiling:
        raise CaseFailure("FAIL-acc", f"ppl={ppl:.4g} > {ceiling:.4g} (bf16={base['ppl']:.4g})", log)
    return ppl, base["ppl"], f"ppl<={ceiling:.4g} limit={limit}"


def _run_case(case: Case, e2e, cmds: list[str]) -> tuple[float | None, float | None, str, str | None]:
    """Quantize + verify. Returns (metric, baseline, note, compile_state); raises CaseFailure.

    Every command actually executed is appended to ``cmds`` (shell-quoted) for the report.
    """
    logs = e2e.out / "logs"
    out = e2e.out / "cases" / e2e.device / case.id
    shutil.rmtree(out, ignore_errors=True)
    model, extra = resolve(case.model)
    env = {"AR_WORK_SPACE": str(e2e.out / "work" / e2e.device / case.id), **case.env}
    quant_log = logs / f"{case.id}.quant.log"
    cmd = runner.quant_cmd(model, extra, case.args, e2e.device, out, case.calib, case.device_map)
    cmds.append(shlex.join(cmd))
    q = runner.run(cmd, quant_log, case.budget, env)
    text = q.text
    got = runner.compile_state(text)
    if q.timed_out:
        raise CaseFailure("FAIL-timeout", f"quantization exceeded {case.budget}s", quant_log)
    if q.rc != 0:
        raise CaseFailure("FAIL-quant", runner.error_hint(text), quant_log)
    if runner.has_nan_loss(text):
        raise CaseFailure("FAIL-nan", "NaN loss in quantization log", quant_log)
    if case.compile and e2e.device in COMPILE_ASSERT_DEVICES and got != case.compile:
        raise CaseFailure("FAIL-compile", f"torch.compile expected {case.compile}, got {got}", quant_log)
    art = runner.find_artifact(out)
    if art is None:
        raise CaseFailure("FAIL-export", f"no artifact under {out}", quant_log)

    remaining = max(int(case.budget - q.secs), MIN_PROBE_TIMEOUT)
    check_log = logs / f"{case.id}.{case.check}.log"
    if case.check == "none":
        return None, None, f"artifact {art.name}", got

    if case.check in ("load", "acc"):
        limit = runner.SMOKE_LIMIT if case.check == "load" else runner.EVAL_LIMIT
        cmd = runner.eval_cmd(str(art), e2e.device, limit)
        cmds.append(shlex.join(cmd))
        res = runner.run(cmd, check_log, remaining)
        acc = runner.parse_acc(res.text) if res.ok else None
        if res.timed_out:
            raise CaseFailure("FAIL-timeout", f"lm-eval exceeded {remaining}s", check_log)
        if acc is None:
            raise CaseFailure(runner.failure_stage(res.text), runner.error_hint(res.text), check_log)
        if case.check == "load":
            return (*_check_ppl(case, e2e, res.text, limit, check_log), got)
        e2e.acc[case.id] = acc
        base = e2e.baseline(case.model, case.group)
        if base is None:
            raise CaseFailure("FAIL-baseline", "BF16 baseline unavailable", _baseline_log(e2e, case, runner.EVAL_LIMIT))
        base = base["acc"]
        floor = base * case.min_ratio
        if acc < floor:
            raise CaseFailure(
                "FAIL-acc", f"acc={acc:.4f} < {floor:.4f} (bf16={base:.4f} x {case.min_ratio})", check_log
            )
        return acc, base, f"min={floor:.4f}", got

    if case.check == "diffusion":
        stamp = "-".join([case.model, e2e.device, *(f"{k}{v}" for k, v in case.probe)])
        ref_cache = Path(CACHE_ROOT) / "diffusion_refs" / f"{stamp}.npy"
        result = _probe(
            case, e2e, art, check_log, remaining, cmds, reference=reference_path(case.model), ref_cache=ref_cache
        )
        if not result["finite"]:
            raise CaseFailure("FAIL-nan", "non-finite image", check_log)
        cos = result["cosine"]
        if cos < case.min_ratio:
            raise CaseFailure("FAIL-acc", f"cosine={cos:.4f} < {case.min_ratio}", check_log)
        return cos, None, f"mae={result['mae']:.4f}", got

    result = _probe(case, e2e, art, check_log, remaining, cmds)
    note = _check_text(case, result, check_log)
    if case.check == "omni" and not result.get("quantized_prefixes", {}).get("thinker"):
        raise CaseFailure("FAIL-layout", f"thinker not quantized: {result.get('quantized_prefixes')}", check_log)
    return None, None, note, got


def _card_count(device: str) -> int:
    import torch

    mod = getattr(torch, device, None)
    return mod.device_count() if mod is not None and mod.is_available() else 0


def test_case(case: Case, e2e):
    row = dict(device=e2e.device, group=case.group, tier=case.tier, case=case.id)
    needed = (*NEEDS.get(case.check, ()), *case.requires)
    missing = [m for m in needed if importlib.util.find_spec(m) is None]
    if not e2e.dry_run and case.min_cards > 1 and _card_count(e2e.device) < case.min_cards:
        missing.append(f"{case.min_cards} {e2e.device} cards")
    if missing or e2e.dry_run:
        spec = MODELS[case.model]
        model = spec.source if spec.builder is None else f"<{case.model} built from {spec.source}>"
        planned = shlex.join(
            runner.quant_cmd(model, spec.extra_args, case.args, e2e.device, Path("<out>"), case.calib, case.device_map)
        )
    if missing:
        e2e.recorder.record(**row, status="SKIP-deps", note=f"missing {','.join(missing)}", cmd=planned)
        pytest.skip(f"missing modules: {missing}")
    if e2e.dry_run:
        e2e.recorder.record(**row, status="DRY", cmd=planned)
        return
    t0, b0 = time.monotonic(), e2e.baseline_secs

    def elapsed() -> float:  # BF16 baselines triggered by this case carry their own time
        return round(time.monotonic() - t0 - (e2e.baseline_secs - b0), 1)

    cmds: list[str] = []
    try:
        metric, base, note, got = _run_case(case, e2e, cmds)
    except CaseFailure as err:
        e2e.recorder.record(
            **row, status=err.status, secs=elapsed(), note=err.note, compile=f"{case.compile}/-", cmd=" && ".join(cmds)
        )
        pytest.fail(f"[{case.id}] {err}\nlog: {err.log}\n{_tail(err.log)}", pytrace=False)
    finally:
        # Quantized checkpoints are large and are not uploaded; logs and results stay.
        if not os.environ.get("E2E_KEEP_ARTIFACTS"):
            for sub in ("cases", "work"):
                shutil.rmtree(e2e.out / sub / e2e.device / case.id, ignore_errors=True)
    e2e.recorder.record(
        **row,
        status="PASS",
        secs=elapsed(),
        metric=metric,
        baseline=base,
        note=note,
        compile=f"{case.compile}/{got}",
        cmd=" && ".join(cmds),
    )


def test_order(order_check: OrderCheck, e2e):
    row = dict(device=e2e.device, group=order_check.group, tier="accuracy", case=order_check.id)
    better, worse = e2e.acc.get(order_check.better), e2e.acc.get(order_check.worse)
    if better is None or worse is None:
        if not e2e.dry_run:
            e2e.recorder.record(**row, status="SKIP-missing", note="one side did not produce accuracy")
        pytest.skip("ordering inputs missing (case filtered out or failed)")
    status = "PASS" if better >= worse - order_check.tol else "FAIL-order"
    e2e.recorder.record(**row, status=status, metric=better, baseline=worse, note=f"tol={order_check.tol}")
    assert status == "PASS", f"{order_check.better}={better:.4f} < {order_check.worse}={worse:.4f} - {order_check.tol}"
