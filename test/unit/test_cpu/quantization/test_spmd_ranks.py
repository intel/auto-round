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
"""Thread ranks (auto_round.parallel.dp.spmd): collectives, turnstile,
samplers, failure handling, and the unchanged SignRound loop run per rank
on CPU against the serial run."""

import logging
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from auto_round.parallel.dp import spmd

CPU2 = [torch.device("cpu"), torch.device("cpu", 1)]


def _run(fns, devices=None):
    devices = devices or CPU2[: len(fns)]
    return spmd.run_ranks(fns, devices, spmd.RankGroup(devices))


@pytest.mark.parametrize(
    "store, reuse, mode, collect, tune",
    [
        (False, False, "split", True, True),
        (True, False, "split", False, True),
        (False, True, "split", False, False),
        (False, True, "per_replica", False, True),
    ],
)
def test_gemma4_shared_kv_parallelism(monkeypatch, store, reuse, mode, collect, tune):
    from auto_round.parallel.dp import tune_parallel
    from auto_round.parallel.dp.engine import DDPPlan, ParallelPolicy, parallel_state

    policy = ParallelPolicy(world=2, batch_mode=mode)
    quantizer = SimpleNamespace(
        iters=2,
        calibration_context=SimpleNamespace(batch_size=2),
        compress_context=SimpleNamespace(parallel_policy=policy),
    )
    block = torch.nn.Linear(4, 4)
    block._shared_kv_states_global_ref = {}
    block.self_attn = SimpleNamespace(store_full_length_kv=store, is_kv_shared_layer=reuse)
    # Six samples split into shards of three. Sharded collection would end
    # with a one-row query while the stored KV batch has two rows.
    inputs = [torch.zeros(1) for _ in range(6)]
    plan = DDPPlan(2, CPU2, 3)
    monkeypatch.setattr(tune_parallel, "resolve_tune_ddp_plan_", lambda *a, **k: plan)
    composer = SimpleNamespace(active_quantizer=quantizer, block_forward=None)
    ctx = tune_parallel.TuneParallelContext.for_collection(composer, block, inputs)
    assert bool(ctx.devices) is collect

    state = parallel_state(quantizer, create=True)
    state.plan = plan
    monkeypatch.setattr(spmd, "rank_quantizer", lambda *a: quantizer)
    monkeypatch.setattr(spmd, "run_ranks", lambda *a: [None, None])
    monkeypatch.setattr(spmd, "_WARM_SIGNATURES", set())
    engaged, _ = spmd.quantize_block_on_ranks(quantizer, block, inputs, {}, inputs, None, None)
    assert engaged is tune
    assert state.plan is None


def test_engagement_logs_once_per_quantizer_run(monkeypatch):
    from auto_round.parallel.dp.engine import DDPPlan, parallel_state

    class Pool:
        def __init__(self, block, devices):
            self.reps = [block] * len(devices)

        def release(self):
            pass

    info = Mock()
    monkeypatch.setattr(spmd.logger, "info", info)
    monkeypatch.setattr(spmd, "MirrorPool", Pool)
    monkeypatch.setattr(spmd, "distribute_pool", lambda *a: None)
    monkeypatch.setattr(spmd, "_sync_pool_devices", lambda *a: None)
    monkeypatch.setattr(spmd, "resolve_tune_ddp_plan_", lambda *a: DDPPlan(2, CPU2, 2))
    monkeypatch.setattr(
        spmd, "rank_quantizer", lambda *a: SimpleNamespace(calibration_context=SimpleNamespace(batch_size=1))
    )
    monkeypatch.setattr(spmd, "run_ranks", lambda *a: ["rank zero result", None])
    monkeypatch.setattr(spmd, "_WARM_SIGNATURES", set())
    inputs = [torch.zeros(1)] * 4
    for run in range(2):
        quantizer = SimpleNamespace(iters=0, calibration_context=SimpleNamespace(batch_size=2))
        assert spmd.quantize_block_on_ranks(quantizer, None, inputs, {}, inputs, None, None) == (False, None)
        assert info.call_count == run
        quantizer.iters = 2
        for width in (4, 4, 8):
            result = spmd.quantize_block_on_ranks(quantizer, torch.nn.Linear(4, width), inputs, {}, inputs, None, None)
            assert result == (True, "rank zero result")
            assert info.call_count == run + 1
        assert parallel_state(quantizer).engagement_logged
    assert all(call.args[0].startswith("[tune-ranks] engaged:") for call in info.call_args_list)


class TestCollectives:
    @pytest.mark.parametrize("serial_first_phase", [True, False])
    def test_lora_initialization_matches_without_releasing_turn(self, serial_first_phase):
        group = spmd.RankGroup(CPU2, serial_first_phase=serial_first_phase)
        replicas = []
        for rank in range(2):
            module = torch.nn.Module()
            generator = torch.Generator().manual_seed(123 + rank)
            module.lora_A = torch.nn.Parameter(torch.randn(2, 4, generator=generator))
            module.lora_B = torch.nn.Parameter(torch.randn(4, 2, generator=generator))
            module.lora_scaling = module.qad_lora_scaling = 1.0 + rank
            replicas.append(module)

        def tune(rank):
            ctx = spmd.current_rank()
            module = replicas[rank]
            ctx.synchronize_lora(module)
            assert not group._released[rank]
            assert module.lora_scaling == module.qad_lora_scaling == 1.0
            (module.lora_scaling * module.lora_B @ module.lora_A).sum().backward()
            ctx.sync_gradients(module)
            with torch.no_grad():
                for parameter in module.parameters():
                    parameter.add_(parameter.grad, alpha=-0.1)

        spmd.run_ranks([lambda: tune(0), lambda: tune(1)], CPU2, group)
        for p0, p1 in zip(replicas[0].parameters(), replicas[1].parameters()):
            torch.testing.assert_close(p0, p1)

    def test_weighted_mean_reproduces_the_union(self):
        # rank 0: 2 tokens with loss 1.0, rank 1: 6 tokens with loss 3.0
        out = _run(
            [
                lambda: spmd.current_rank().all_reduce_weighted_mean(1.0, 2),
                lambda: spmd.current_rank().all_reduce_weighted_mean(3.0, 6),
            ]
        )
        assert out == [2.5, 2.5]

    def test_mean_is_identical_on_every_rank(self):
        vals = [1.0, 2.0, 4.0, 8.0]
        devs = [torch.device("cpu")] + [torch.device("cpu", i) for i in range(1, 4)]
        out = _run([lambda v=v: spmd.current_rank().all_reduce_mean(v) for v in vals], devs)
        assert out == [3.75] * 4

    def test_grads_average_across_ranks_like_one_batch(self):
        torch.manual_seed(0)
        base = torch.nn.Linear(4, 2)
        xs = [torch.randn(3, 4), torch.randn(3, 4)]
        reps = [base, torch.nn.Linear(4, 2)]
        reps[1].load_state_dict(base.state_dict())

        def _fn(r):
            def _go():
                reps[r](xs[r]).pow(2).mean().backward()
                spmd.current_rank().sync_gradients(reps[r])

            return _go

        _run([_fn(0), _fn(1)])
        ref = torch.nn.Linear(4, 2)
        ref.load_state_dict(base.state_dict())
        ref(torch.cat(xs)).pow(2).mean().backward()
        for p_ref, p0, p1 in zip(ref.parameters(), reps[0].parameters(), reps[1].parameters()):
            assert torch.equal(p0.grad, p1.grad)
            assert torch.allclose(p0.grad, p_ref.grad, atol=1e-6)

    def test_rank0_runs_in_the_calling_thread(self):
        main = threading.current_thread()
        out = _run([lambda: threading.current_thread() is main, lambda: threading.current_thread() is main])
        assert out == [True, False]


class TestTurnstileAndFailures:
    def test_first_phases_run_in_rank_order(self):
        events = []
        lock = threading.Lock()

        def _fn(r):
            def _go():
                with lock:
                    events.append(("start", r))
                spmd.current_rank().all_reduce_mean(r)
                with lock:
                    events.append(("after", r))

            return _go

        devs = [torch.device("cpu")] + [torch.device("cpu", i) for i in range(1, 4)]
        _run([_fn(r) for r in range(4)], devs)
        starts = [r for kind, r in events if kind == "start"]
        assert starts == [0, 1, 2, 3]
        # nobody passes the collective before the last rank started
        assert events.index(("start", 3)) < min(events.index(("after", r)) for r in range(4))

    def test_warm_blocks_start_every_rank_at_once(self):
        started = threading.Event()

        def _rank0():
            # rank 1 must start before rank 0 reaches its first collective
            assert started.wait(timeout=5)
            spmd.current_rank().all_reduce_mean(0.0)

        def _rank1():
            started.set()
            spmd.current_rank().all_reduce_mean(1.0)

        spmd.run_ranks([_rank0, _rank1], CPU2, spmd.RankGroup(CPU2, serial_first_phase=False))

    def test_block_signature_tracks_shapes_and_devices(self):
        a, b = torch.nn.Linear(4, 4), torch.nn.Linear(4, 8)
        assert spmd.block_signature(a, CPU2) == spmd.block_signature(torch.nn.Linear(4, 4), CPU2)
        assert spmd.block_signature(a, CPU2) != spmd.block_signature(b, CPU2)
        assert spmd.block_signature(a, CPU2) != spmd.block_signature(a, CPU2[:1])

    def test_peer_failure_raises_the_real_error_without_hanging(self):
        def _ok():
            spmd.current_rank().all_reduce_mean(1.0)
            spmd.current_rank().all_reduce_mean(2.0)

        def _boom():
            spmd.current_rank().all_reduce_mean(1.0)
            raise ValueError("rank 1 failed")

        with pytest.raises(ValueError, match="rank 1 failed"):
            _run([_ok, _boom])

    def test_failure_before_first_collective_releases_the_next_rank(self):
        def _boom():
            raise KeyError("early")

        with pytest.raises(KeyError):
            _run([_boom, lambda: spmd.current_rank().all_reduce_mean(1.0)])


class TestRankScope:
    def test_device_manager_sees_the_rank_device_only_inside_the_rank(self):
        from auto_round.utils.device_manager import device_manager

        outside = device_manager.device
        seen = _run([lambda: device_manager.device, lambda: (device_manager.device, device_manager.device_list)])
        assert seen[0] == "cpu"
        assert seen[1] == ("cpu:1", ["cpu:1"])
        assert device_manager.device == outside

    def test_index_sampler_draws_from_the_rank_shard(self):
        from auto_round.parallel.distributed import make_index_sampler

        def _draws():
            s = make_index_sampler(8, 2)
            return sorted(i for _ in range(2) for i in s.next_batch())

        out = _run([_draws, _draws])
        assert out == [[0, 1, 2, 3], [4, 5, 6, 7]]
        assert make_index_sampler(8, 2).nsamples == 8  # outside ranks: the whole pool

    def test_non_zero_ranks_log_warnings_only(self, caplog):
        from auto_round.logger import logger

        logger.propagate = True
        try:
            with caplog.at_level(logging.INFO, logger="autoround"):

                def _log(r):
                    def _go():
                        logger.info("info from rank %d", r)
                        logger.warning("warning from rank %d", r)

                    return _go

                _run([_log(0), _log(1)])
        finally:
            logger.propagate = False
        msgs = [r.getMessage() for r in caplog.records]
        assert "info from rank 0" in msgs and "warning from rank 0" in msgs
        assert "info from rank 1" not in msgs and "warning from rank 1" in msgs


_DS = [
    "CPU-tier rank parity sample with enough tokens for quantization",
    "Another parity sample with a different length padding the batch",
    "Third sample keeps the calibration pool at four entries",
    "Fourth sample completes the pinned draw schedule",
]


class _Fixed:
    def __init__(self, draws):
        self._draws, self._i = list(draws), 0

    def next_batch(self):
        out = self._draws[self._i % len(self._draws)]
        self._i += 1
        return out


def _pinned_sampler(nsamples, batch_size):
    # serial: batches [0, 1] then [2, 3]; rank r draws the r-th sample of the
    # same batch, so both runs see the same samples per iteration
    rank = spmd.current_rank()
    if rank is None:
        return _Fixed([[0, 1], [2, 3]])
    return _Fixed([[0], [2]]) if rank.rank == 0 else _Fixed([[1], [3]])


def _quantize(model_path, monkeypatch, world, **extra):
    import auto_round.parallel.distributed as distributed
    import auto_round.parallel.dp.tune_parallel as tp
    from auto_round import AutoRound
    from auto_round.parallel.dp.engine import DDPPlan, ParallelPolicy

    monkeypatch.setattr(distributed, "make_index_sampler", _pinned_sampler)
    engaged = []
    if world > 1:
        # CPU ranks: the resolvers decline non-accelerator homes, so pin the
        # tune plan to (cpu, cpu:1) and keep the collection serial
        monkeypatch.setattr(spmd, "resolve_tune_ddp_plan_", lambda *a, **k: DDPPlan(2, CPU2, 2))
        monkeypatch.setattr(tp, "resolve_tune_ddp_plan_", lambda *a, **k: DDPPlan(1, CPU2[:1], 0))
        orig = spmd.quantize_block_on_ranks

        def _counted(*a, **k):
            res = orig(*a, **k)
            engaged.append((res[0], type(a[0]).__name__))
            return res

        monkeypatch.setattr(spmd, "quantize_block_on_ranks", _counted)
    ar = AutoRound(
        model_path,
        bits=4,
        group_size=32,
        sym=extra.pop("sym", False),
        iters=2,
        nsamples=4,
        seqlen=8,
        batch_size=2,
        dataset=list(_DS),
        device_map="cpu",
        enable_torch_compile=False,
        disable_model_free=True,
        **extra,
    )
    if world > 1:
        ar.compress_context.parallel_policy = ParallelPolicy(world=world)
    from auto_round.logger import logger

    losses = []

    class _LossLines(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if "loss iter" in msg:
                losses.append(msg[msg.index("loss iter") :])

    handler = _LossLines(level=logging.INFO)
    logger.addHandler(handler)
    try:
        model, _ = ar.quantize()
    finally:
        logger.removeHandler(handler)
    weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return weights, engaged, losses


def test_signround_on_two_cpu_ranks_matches_serial(tiny_opt_model_path, monkeypatch):
    """The unchanged SignRound loop, run once per rank with averaged
    gradients, lands on the serial run's quantized weights bit-exactly."""
    serial, _, serial_losses = _quantize(tiny_opt_model_path, monkeypatch, world=1)
    ranks, engaged, rank_losses = _quantize(tiny_opt_model_path, monkeypatch, world=2)
    assert engaged and all(e for e, _ in engaged)
    assert set(serial) == set(ranks)
    diff = [k for k in serial if not torch.equal(serial[k], ranks[k])]
    assert not diff, f"rank run diverged from serial: {diff[:8]}"
    # the padded samples carry a valid-token mask: the global loss (masked
    # sums over valid tokens, weighted by each rank's token count) reports
    # the serial value
    assert serial_losses and rank_losses == serial_losses


def test_signroundv2_on_two_cpu_ranks_matches_serial(tiny_opt_model_path, monkeypatch):
    """SignRoundV2 defers its wrap-time init-scale searches; warm ranks shard
    them (each rank searches its share, the scales are exchanged), and the
    result still matches the serial run bit-exactly."""
    sharded = []
    orig = spmd.run_rank_sharded_wrap_searches

    def _counted(rank, wrappers):
        res = orig(rank, wrappers)
        sharded.append(res)
        return res

    monkeypatch.setattr(spmd, "run_rank_sharded_wrap_searches", _counted)
    serial, _, _ = _quantize(tiny_opt_model_path, monkeypatch, world=1, sym=True, enable_alg_ext=True)
    ranks, engaged, _ = _quantize(tiny_opt_model_path, monkeypatch, world=2, sym=True, enable_alg_ext=True)
    assert engaged and all(e and name == "SignRoundV2Quantizer" for e, name in engaged), engaged
    assert any(sharded), "no block sharded its wrap searches"
    diff = [k for k in serial if not torch.equal(serial[k], ranks[k])]
    assert not diff, f"rank run diverged from serial: {diff[:8]}"


def test_pull_tuning_pool_keeps_the_rank_shards_in_place():
    """A rank must not bulk-pull the shared, device-distributed pool onto its
    own device (every other rank's shard would be copied there)."""
    from auto_round.algorithms.quantization.base import BaseQuantizer

    q = BaseQuantizer.__new__(BaseQuantizer)
    pool = [torch.zeros(1), torch.zeros(1)]
    out = _run([lambda: q.pull_tuning_pool(pool, "cpu", None, 1, "pool"), lambda: None])
    assert out[0] is pool


class _FakeWrapper:
    def __init__(self, idx, searched):
        self.idx, self._searched, self.init_scale, self.final = idx, searched, None, None

    def _run_deferred_search_now(self):
        self._searched.append((spmd.current_rank().rank, self.idx))
        self.init_scale = self.final = torch.tensor(float(self.idx))

    def finalize_batched_search(self, init_scale):
        self.init_scale = self.final = init_scale


def test_wrap_searches_shard_across_warm_ranks(monkeypatch):
    from auto_round.algorithms.quantization import search_dispatch
    from auto_round.logger import logger

    monkeypatch.setattr(search_dispatch, "run_batched_wrap_search", lambda ws, **kw: False)
    monkeypatch.setattr(search_dispatch, "perf_counters_enabled", lambda: True)
    searched = []
    per_rank = [[_FakeWrapper(i, searched) for i in range(5)] for _ in range(2)]

    def _fn(r):
        return lambda: spmd.run_rank_sharded_wrap_searches(spmd.current_rank(), per_rank[r])

    lines = []

    class _Lines(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler = _Lines(level=logging.INFO)
    logger.addHandler(handler)
    try:
        out = spmd.run_ranks([_fn(0), _fn(1)], CPU2, spmd.RankGroup(CPU2, serial_first_phase=False))
    finally:
        logger.removeHandler(handler)
    assert out == [True, True]
    # every wrapper searched exactly once, by its owner rank (index % world)
    assert sorted(searched, key=lambda t: t[1]) == [(i % 2, i) for i in range(5)]
    for ws in per_rank:
        assert [float(w.final) for w in ws] == [0.0, 1.0, 2.0, 3.0, 4.0]
    # one summary line for the block, covering every rank's share and device
    summary = [m for m in lines if m.startswith("[batched-search] wrap search:")]
    assert len(summary) == 1, lines
    assert "5 modules, 0 batch + 5 singleton search calls" in summary[0], summary
    assert "'cpu': " in summary[0] and "'cpu:1': " in summary[0], summary


def test_wrap_searches_stay_local_in_the_serial_first_phase():
    out = _run([lambda: spmd.run_rank_sharded_wrap_searches(spmd.current_rank(), []), lambda: None])
    assert out[0] is False


def test_adamround_on_two_cpu_ranks_matches_serial(tiny_opt_model_path, monkeypatch):
    """AdamRound runs the same unchanged loop per rank; its update uses
    gradient magnitudes, so the averaged rank gradients must reproduce the
    serial update."""
    serial, _, _ = _quantize(tiny_opt_model_path, monkeypatch, world=1, enable_adam=True)
    ranks, engaged, _ = _quantize(tiny_opt_model_path, monkeypatch, world=2, enable_adam=True)
    assert engaged and all(e and name == "AdamRoundQuantizer" for e, name in engaged), engaged
    diff = [k for k in serial if not torch.equal(serial[k], ranks[k])]
    assert not diff, f"rank run diverged from serial: {diff[:8]}"


@pytest.mark.enable_torch_compile
class TestConcurrentTraces:
    """A rank that (re)compiles must not break its peers' compiled calls.

    torch<2.14 keeps "symbolic tracing in progress" in a process-wide flag;
    the flag is simulated here (setting it is what a peer's dynamo/AOT trace
    does) and compiled functions are called from engine threads. torch>=2.14
    keeps the flag per thread: there is no race, and the guard is a no-op.
    """

    @staticmethod
    def _compiled():
        def f(x):
            return x * 2 + 1

        return torch.compile(f, backend="eager")

    @staticmethod
    def _tracing(monkeypatch):
        import torch.fx._symbolic_trace as st

        from auto_round.parallel.dp.engine import fx_tracing_flag_is_process_wide

        if not fx_tracing_flag_is_process_wide():
            pytest.skip("torch.fx keeps its tracing flag per thread here (torch>=2.14): no cross-thread race")
        monkeypatch.setattr(st, "_is_fx_tracing_flag", True)

    def test_compiled_call_raises_while_a_peer_traces(self, monkeypatch):
        fn = self._compiled()
        self._tracing(monkeypatch)
        out = {}

        def _peer():
            try:
                fn(torch.ones(2))
            except RuntimeError as e:
                out["err"] = str(e)

        t = threading.Thread(target=_peer)
        t.start()
        t.join()
        assert "symbolically trace" in out.get("err", "")

    def test_guard_runs_the_call_eagerly_and_restores(self, monkeypatch):
        import torch._dynamo.config as dynamo_config

        from auto_round.parallel.dp.engine import tolerate_concurrent_traces

        fn = self._compiled()
        before = dynamo_config.error_on_nested_fx_trace
        self._tracing(monkeypatch)
        with tolerate_concurrent_traces():
            with tolerate_concurrent_traces():  # re-entrant
                assert torch.equal(fn(torch.ones(2)), torch.full((2,), 3.0))
            assert dynamo_config.error_on_nested_fx_trace is False
        assert dynamo_config.error_on_nested_fx_trace == before

    def test_ranks_tolerate_a_tracing_peer(self, monkeypatch):
        import torch._dynamo.config as dynamo_config

        fn = self._compiled()
        before = dynamo_config.error_on_nested_fx_trace
        self._tracing(monkeypatch)
        out = _run([lambda: fn(torch.ones(1)).item(), lambda: fn(torch.zeros(1)).item()])
        assert out == [3.0, 1.0]
        assert dynamo_config.error_on_nested_fx_trace == before  # rank 0 runs in this thread

    def test_threaded_spawn_tolerates_a_tracing_peer(self, monkeypatch):
        from auto_round.parallel.dp.engine import run_threaded_spawn

        fn = self._compiled()
        self._tracing(monkeypatch)
        out = [None, None]

        def _go(i):
            out[i] = fn(torch.full((1,), float(i))).item()

        run_threaded_spawn([lambda: _go(0), lambda: _go(1)])
        assert out == [1.0, 3.0]

    @pytest.mark.parametrize("entry", ["threaded_spawn", "run_ranks", "search_seam"])
    def test_process_wide_config_is_held_until_all_threads_joined(self, monkeypatch, entry):
        """torch<2.12 shares dynamo's config between threads: only the coordinator may save/restore it."""
        import torch._dynamo

        from auto_round.parallel.dp import engine
        from auto_round.parallel.dp.search_shard import _run_on_devices

        baseline = set(threading.enumerate())
        racy_saves = []

        class _SharedConfig:
            value = True

            @property
            def error_on_nested_fx_trace(self):
                # saving the original value once engine threads run means restoring it under a peer
                if self.value and set(threading.enumerate()) - baseline:
                    racy_saves.append(threading.current_thread().name)
                return self.value

            @error_on_nested_fx_trace.setter
            def error_on_nested_fx_trace(self, value):
                self.value = value

        config = _SharedConfig()
        monkeypatch.setattr(torch._dynamo, "config", config)
        monkeypatch.setattr(engine, "fx_tracing_flag_is_process_wide", lambda: True)
        barrier = threading.Barrier(2, timeout=30)
        seen = []

        def _fn():
            barrier.wait()  # both threads are inside their scopes
            seen.append(config.value)

        if entry == "threaded_spawn":
            engine.run_threaded_spawn([_fn, _fn])
        elif entry == "run_ranks":
            spmd.run_ranks([_fn, _fn], CPU2, spmd.RankGroup(CPU2, serial_first_phase=False))
        else:
            _run_on_devices([_fn, _fn], CPU2)
        assert seen == [False, False]
        assert racy_saves == []
        assert config.value is True

    def test_guard_is_a_noop_with_a_per_thread_flag(self, monkeypatch):
        import torch._dynamo.config as dynamo_config
        import torch.fx._symbolic_trace as st

        from auto_round.parallel.dp.engine import tolerate_concurrent_traces

        monkeypatch.setattr(st, "_is_fx_tracing_tls", threading.local(), raising=False)
        before = dynamo_config.error_on_nested_fx_trace
        with tolerate_concurrent_traces():
            assert dynamo_config.error_on_nested_fx_trace == before

    def test_a_per_thread_flag_hides_a_peer_trace(self):
        import torch.fx._symbolic_trace as st

        from auto_round.parallel.dp.engine import fx_tracing_flag_is_process_wide

        if fx_tracing_flag_is_process_wide():
            pytest.skip("torch.fx keeps its tracing flag process-wide here (torch<2.14)")
        fn = self._compiled()
        out = {}

        def _peer():
            try:
                out["y"] = fn(torch.ones(2))
            except RuntimeError as e:  # pragma: no cover - the race this test rules out
                out["err"] = str(e)

        with st._is_fx_tracing_context(True):  # this thread "traces"
            t = threading.Thread(target=_peer)
            t.start()
            t.join()
        assert "err" not in out
        assert torch.equal(out["y"], torch.full((2,), 3.0))


class TestTritonAutotuneSerialization:
    """Engine threads launching the same Triton autotuned kernel at once.

    ``triton.runtime.autotuner.Autotuner.run`` keeps a launch's arguments in
    ``self.nargs`` and clears them when it returns; on a cold autotune cache it
    benchmarks every config from that attribute in the meantime. A stand-in
    autotuner with the same shared-attribute pattern (and a pause where the
    benchmark would run) checks that every launch sees its own arguments.
    """

    @staticmethod
    def _fake_triton(monkeypatch):
        import sys
        import time
        import types

        class Autotuner:
            def run(self, *args, **kwargs):
                self.nargs = args
                time.sleep(0.005)  # a cold-key benchmark: peers get the GIL meanwhile
                seen = self.nargs
                self.nargs = None
                return seen

        triton = types.ModuleType("triton")
        runtime = types.ModuleType("triton.runtime")
        autotuner = types.ModuleType("triton.runtime.autotuner")
        autotuner.Autotuner = Autotuner
        triton.runtime = runtime
        runtime.autotuner = autotuner
        monkeypatch.setitem(sys.modules, "triton", triton)
        monkeypatch.setitem(sys.modules, "triton.runtime", runtime)
        monkeypatch.setitem(sys.modules, "triton.runtime.autotuner", autotuner)
        return Autotuner

    def test_concurrent_launches_keep_their_own_arguments(self, monkeypatch):
        from auto_round.parallel.dp.engine import run_threaded_spawn

        tuner = self._fake_triton(monkeypatch)()
        seen = {}
        run_threaded_spawn([lambda i=i: seen.__setitem__(i, tuner.run(i)) for i in range(4)])
        assert seen == {i: (i,) for i in range(4)}

    def test_installs_once(self, monkeypatch):
        from auto_round.parallel.dp.engine import serialize_triton_autotuning

        autotuner = self._fake_triton(monkeypatch)
        original = autotuner.run
        serialize_triton_autotuning()
        wrapped = autotuner.run
        serialize_triton_autotuning()
        assert autotuner.run is wrapped and wrapped is not original
        assert wrapped.__wrapped__ is original

    @pytest.mark.parametrize("entry", ["threaded_spawn", "run_ranks", "search_seam"])
    def test_every_engine_entry_point_installs_it(self, monkeypatch, entry):
        from auto_round.parallel.dp.engine import run_threaded_spawn
        from auto_round.parallel.dp.search_shard import SearchShardSeam

        autotuner = self._fake_triton(monkeypatch)
        if entry == "threaded_spawn":
            run_threaded_spawn([lambda: None])
        elif entry == "run_ranks":
            _run([lambda: None, lambda: None])
        else:
            SearchShardSeam(CPU2).map(lambda dev, xs: xs, [0, 1])
        assert getattr(autotuner.run, "_ar_serialized", False)
