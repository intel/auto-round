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
"""Options and session context for the e2e matrix (``test_e2e_matrix.py``)."""

import json
import os
import shlex
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

from .framework import runner
from .framework.cases import DEVICES, all_cases, all_order_checks, select
from .framework.models import CACHE_ROOT, reference_path
from .framework.report import Recorder


def pytest_addoption(parser):
    group = parser.getgroup("e2e")
    group.addoption("--e2e-device", default="auto", choices=("auto", *DEVICES), help="Device to run cases on.")
    group.addoption("--e2e-group", default="all", help="Comma-separated case groups (default: all).")
    group.addoption("--e2e-tier", default="all", help="Comma-separated tiers: smoke,accuracy,coverage.")
    group.addoption("--e2e-case", default=None, help="Regex on case ids.")
    group.addoption("--e2e-out", default=os.path.join(CACHE_ROOT, "out"), help="Output root (logs, summaries).")
    group.addoption("--e2e-dry-run", action="store_true", help="Print commands without running them.")


def _device(config) -> str:
    dev = config.getoption("--e2e-device")
    if dev != "auto":
        return dev
    try:
        import torch

        return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
    except ImportError:
        return "cpu"


def pytest_configure(config):
    config._e2e_device = _device(config)


def pytest_generate_tests(metafunc):
    cfg = metafunc.config
    dev = cfg._e2e_device
    groups, tiers, pattern = (cfg.getoption(o) for o in ("--e2e-group", "--e2e-tier", "--e2e-case"))
    if "case" in metafunc.fixturenames:
        params = []
        for case in select(all_cases(), dev, groups, tiers, pattern):
            marks = [pytest.mark.xfail(reason=case.xfail, strict=True)] if case.xfail else []
            params.append(pytest.param(case, id=f"{case.group}/{case.id}", marks=marks))
        metafunc.parametrize("case", params)
    if "order_check" in metafunc.fixturenames:
        checks = select(all_order_checks(), dev, groups, None, pattern)
        metafunc.parametrize("order_check", [pytest.param(c, id=f"{c.group}/{c.id}") for c in checks])


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "na"


@dataclass
class E2EContext:
    device: str
    out: Path
    dry_run: bool
    recorder: Recorder
    acc: dict = field(default_factory=dict)
    _baselines: dict = field(default_factory=dict)
    baseline_secs: float = 0.0  # recorded on the baseline row, excluded from the case that triggered it

    def baseline(self, model_key: str, group: str, limit: int = runner.EVAL_LIMIT) -> dict | None:
        """BF16 lm-eval ``{"acc", "ppl"}`` of the original model on this device, cached across runs."""
        key = (model_key, limit)
        if key in self._baselines:
            return self._baselines[key]
        stamp = "-".join(
            [model_key, self.device, runner.EVAL_TASK, str(limit)]
            + [f"{p}{_pkg_version(p)}" for p in ("torch", "transformers", "lm_eval")]
        )
        cache = Path(CACHE_ROOT) / "baselines" / f"{stamp}.json"
        metrics = None
        secs = None
        cmd = None
        if cache.is_file():
            metrics = json.loads(cache.read_text())
            note = f"cached {cache.name}"
        else:
            cmd = runner.eval_cmd(reference_path(model_key), self.device, limit)
            res = runner.run(
                cmd,
                self.out / "logs" / f"baseline-{model_key}-limit{limit}.log",
                timeout=3 * 3600,
            )
            secs = round(res.secs, 1)
            self.baseline_secs += res.secs
            acc = runner.parse_acc(res.text) if res.ok else None
            if acc is not None:
                metrics = {"acc": acc, "ppl": runner.parse_ppl(res.text)}
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(metrics))
            note = f"bf16 limit={limit}" if metrics is not None else runner.error_hint(res.text)
        self.recorder.record(
            device=self.device, group=group, tier="baseline", case=f"bf16:{model_key}@{limit}",
            status="PASS" if metrics is not None else "FAIL-infer", secs=secs,
            metric=None if metrics is None else metrics["acc"], note=note, cmd=cmd and shlex.join(cmd),
        )  # fmt: skip
        self._baselines[key] = metrics
        return metrics


@pytest.fixture(scope="session")
def e2e(request) -> E2EContext:
    cfg = request.config
    dev = cfg._e2e_device
    out = Path(cfg.getoption("--e2e-out"))
    tag = f"{dev}_{cfg.getoption('--e2e-group').replace(',', '+')}"
    return E2EContext(dev, out, cfg.getoption("--e2e-dry-run"), Recorder(out, tag))
