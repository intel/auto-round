import inspect
import logging
from unittest.mock import MagicMock

import pytest

from auto_round import AutoRound, SignRoundConfig
from auto_round.auto_scheme import AutoScheme
from auto_round.cli.main import _to_autoround_kwargs
from auto_round.cli.parser import build_quantize_parser
from auto_round.compressors.base import MIN_ITERS_FOR_TORCH_COMPILE, BaseOrchestrator
from auto_round.logger import logger
from auto_round.recipes.recipe import UNSET
from auto_round.utils.device_manager import default_enable_torch_compile


def test_torch_compile_platform_default_is_deferred():
    assert inspect.signature(AutoRound.__new__).parameters["enable_torch_compile"].default is None
    assert inspect.signature(BaseOrchestrator.__init__).parameters["enable_torch_compile"].default is None


def test_dataset_default_is_deferred():
    assert inspect.signature(AutoRound.__new__).parameters["dataset"].default is UNSET
    assert inspect.signature(BaseOrchestrator.__init__).parameters["dataset"].default is None


def test_cli_torch_compile_flags():
    parser = build_quantize_parser()
    assert parser.parse_args(["--model", "test-model"]).enable_torch_compile is None
    assert parser.parse_args(["--model", "test-model", "--enable_torch_compile"]).enable_torch_compile is True
    assert parser.parse_args(["--model", "test-model", "--disable_torch_compile"]).enable_torch_compile is False


def test_cli_trust_remote_code_is_opt_in():
    def _kwargs(argv):
        args = build_quantize_parser().parse_args(["--model", "test-model", *argv])
        return _to_autoround_kwargs(args, low_cpu_mem_usage=True, enable_torch_compile=None, layer_config={})

    assert _kwargs([])["trust_remote_code"] is False
    assert _kwargs(["--trust_remote_code"])["trust_remote_code"] is True
    assert _kwargs(["--disable_trust_remote_code"])["trust_remote_code"] is False


def test_cli_deterministic_algorithms_flags_are_forwarded():
    for flag, expected in (
        (None, None),
        ("--enable_deterministic_algorithms", True),
    ):
        argv = ["--model", "test-model"]
        if flag is not None:
            argv.append(flag)
        args = build_quantize_parser().parse_args(argv)
        kwargs = _to_autoround_kwargs(
            args,
            low_cpu_mem_usage=True,
            enable_torch_compile=None,
            layer_config={},
        )

        assert kwargs["enable_deterministic_algorithms"] is expected


def test_deterministic_algorithms_rejects_legacy_flag():
    parser = build_quantize_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--model", "test-model", "--disable_deterministic_algorithms"])


def test_deterministic_algorithms_runtime_logging(monkeypatch, caplog, tiny_opt_model_path):
    calls = []
    monkeypatch.setattr("torch.use_deterministic_algorithms", lambda mode, warn_only: calls.append((mode, warn_only)))
    monkeypatch.setattr(logger, "propagate", True)

    with caplog.at_level(logging.INFO):
        AutoRound(model=tiny_opt_model_path, scheme="W4A16", iters=0, nsamples=1)
    assert calls == []
    assert "Deterministic algorithms are enabled." not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO):
        AutoRound(
            model=tiny_opt_model_path,
            scheme="W4A16",
            iters=0,
            nsamples=1,
            enable_deterministic_algorithms=True,
        )
    assert calls[-1] == (True, False)
    assert "Deterministic algorithms are enabled." in caplog.text


def test_cli_dataset_tracks_explicit_value():
    parser = build_quantize_parser()
    assert parser.parse_args(["--model", "test-model"]).dataset is None
    assert (
        parser.parse_args(["--model", "test-model", "--dataset", "NeelNanda/pile-10k"]).dataset == "NeelNanda/pile-10k"
    )


@pytest.mark.parametrize(
    "kind,overrides,code_model,template_state,expected",
    [
        pytest.param("llm", {}, False, "valid", "mix", id="llm-w4"),
        pytest.param("mllm", {}, False, "valid", "mix", id="text-only-mllm-w4"),
        pytest.param("llm", {"scheme": "W8A16"}, False, "valid", "mix", id="llm-w8"),
        pytest.param("llm", {"scheme": "W2A16"}, False, "valid", "pile", id="llm-w2"),
        pytest.param("llm", {"scheme": "W3A16"}, False, "valid", "pile", id="llm-w3"),
        pytest.param("mllm", {"scheme": "W3A16"}, False, "valid", "pile", id="text-only-mllm-w3"),
        pytest.param("llm", {}, True, "valid", "code", id="code-model"),
        pytest.param("llm", {"scheme": "W2A16"}, True, "valid", "code", id="code-model-w2"),
        pytest.param("llm", {}, False, "raises", "pile", id="missing-template"),
        pytest.param("mllm", {}, False, "raises", "pile", id="text-only-mllm-missing-template"),
        pytest.param("llm", {}, False, "empty", "pile", id="empty-template"),
        pytest.param("llm", {}, False, "non-string", "pile", id="non-string-template"),
        pytest.param("mllm", {"quant_nontext_module": True}, False, "valid", "pile", id="full-multimodal"),
        pytest.param(
            "llm", {"dataset": "custom/calibration"}, False, "valid", "custom/calibration", id="explicit-dataset"
        ),
        pytest.param("llm", {"dataset": "NeelNanda/pile-10k"}, False, "valid", "pile", id="explicit-pile"),
        pytest.param("llm", {"scheme_overrides": {"bits": 3}}, False, "valid", "pile", id="w4-overridden-to-w3"),
        pytest.param(
            "llm", {"scheme": "W3A16", "scheme_overrides": {"bits": 4}}, False, "valid", "mix", id="w3-overridden-to-w4"
        ),
    ],
)
def test_default_calibration_dataset_selection(monkeypatch, kind, overrides, code_model, template_state, expected):
    from transformers import OPTConfig, OPTForCausalLM

    import auto_round.calib_dataset as calib_dataset

    model = OPTForCausalLM(
        OPTConfig(
            vocab_size=32,
            hidden_size=8,
            ffn_dim=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=32,
            word_embed_proj_dim=8,
        )
    )
    tokenizer = MagicMock()
    if template_state == "raises":
        tokenizer.apply_chat_template.side_effect = ValueError("No chat template")
    else:
        tokenizer.apply_chat_template.return_value = {
            "valid": "user: Hi assistant: Hello",
            "empty": "   ",
            "non-string": None,
        }[template_state]
    code_recipe = MagicMock(return_value="code-calibration")
    monkeypatch.setattr(calib_dataset, "get_code_calibration_dataset", code_recipe)
    monkeypatch.setattr("auto_round.utils.model.is_code_model", lambda *args: code_model)
    monkeypatch.setattr(BaseOrchestrator, "_get_calibrator_kind", lambda self: kind, raising=False)
    kwargs = {"scheme": "W4A16", **overrides}

    compressor = BaseOrchestrator(
        config=SignRoundConfig(iters=1),
        model=model,
        tokenizer=tokenizer,
        nsamples=8,
        seqlen=8,
        device_map="cpu",
        low_cpu_mem_usage=False,
        enable_torch_compile=False,
        **kwargs,
    )

    expected_dataset = {
        "mix": "HuggingFaceH4/ultrachat_200k:apply_chat_template=true:ratio=0.75,nvidia/OpenCodeInstruct:ratio=0.25",
        "pile": "NeelNanda/pile-10k",
        "code": "code-calibration",
    }.get(expected, expected)
    assert compressor.dataset == expected_dataset
    assert compressor.calibration_context.dataset == expected_dataset
    if expected == "code":
        code_recipe.assert_called_once_with(8)
    else:
        code_recipe.assert_not_called()
    if expected == "mix" or template_state != "valid":
        tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
            tokenize=False,
            add_generation_prompt=False,
        )
    else:
        tokenizer.apply_chat_template.assert_not_called()


def test_auto_scheme_inherits_torch_compile_setting():
    auto_scheme = AutoScheme(avg_bits=4.0, options=["W4A16"])
    assert auto_scheme.enable_torch_compile is None


def test_xpu_torch_compile_is_enabled_by_default():
    assert default_enable_torch_compile("xpu", platform_name="linux")
    assert default_enable_torch_compile("cuda", platform_name="linux")


def test_torch_compile_runtime_defaults(tiny_opt_model_path):
    ar = AutoRound(model=tiny_opt_model_path, scheme="W4A16", iters=200, nsamples=1)
    assert ar.enable_torch_compile == default_enable_torch_compile(ar.device)

    ar = AutoRound(
        model=tiny_opt_model_path,
        scheme="W4A16",
        iters=200,
        nsamples=1,
        enable_torch_compile=False,
    )
    assert not ar.enable_torch_compile

    ar = AutoRound(model=tiny_opt_model_path, scheme="NVFP4", iters=200, nsamples=1)
    # NVFP4 keeps per-layer quant kernels compilable; calibration hooks run eagerly.
    assert ar.enable_torch_compile == default_enable_torch_compile(ar.device)


def test_static_kv_keeps_block_forward_eager():
    compressor = object.__new__(BaseOrchestrator)
    compressor.enable_torch_compile = True
    compressor.static_kv_dtype = "fp8_e4m3"
    compressor.static_attention_dtype = None
    assert not compressor.enable_block_forward_compile

    compressor.static_kv_dtype = None
    assert compressor.enable_block_forward_compile


def test_hf_model_id_sets_resolved_checkpoint_on_compressor_offloader(tiny_opt_model_path, monkeypatch):
    """Zero-shot block reloads use the resolved snapshot rather than the model ID."""
    from transformers import AutoConfig, AutoModelForCausalLM

    commit = "a" * 40
    resolve_calls = []
    config = AutoConfig.from_pretrained(tiny_opt_model_path)
    config._commit_hash = commit

    def load_model(*_args, **_kwargs):
        model = AutoModelForCausalLM.from_pretrained(tiny_opt_model_path)
        model.config._commit_hash = commit
        return model, None

    def resolve_model_dir(model_id, revision):
        resolve_calls.append((model_id, revision))
        return tiny_opt_model_path

    monkeypatch.setattr("auto_round.utils.model.detect_model_type", lambda _model: "llm")
    monkeypatch.setattr("auto_round.compressors.base.BaseOrchestrator._preload_model_config", lambda *_: config)
    monkeypatch.setattr("auto_round.context.model.is_diffusion_model", lambda *_args, **_kwargs: False)
    monkeypatch.setattr("auto_round.context.model.is_mllm_model", lambda *_args, **_kwargs: False)
    monkeypatch.setattr("auto_round.context.model.llm_load_model", load_model)
    monkeypatch.setattr("auto_round.compressors.base._resolve_model_dir", resolve_model_dir)

    ar = AutoRound(model="org/model", scheme="W4A16", iters=0, nsamples=1)

    assert resolve_calls == [("org/model", commit)]
    assert ar.model_context.disk_stream_model_dir == tiny_opt_model_path
    assert ar._offloader.model_dir == tiny_opt_model_path


def _assert_compile(ar, expected: bool):
    """Assert the effective torch.compile flag, tolerating the model-free path.

    ``ModelFreeCompressor`` has no ``compress_context``; the regular compressor
    mirrors ``enable_torch_compile`` onto it, so check both when present.
    """
    assert ar.enable_torch_compile is expected
    compress_context = getattr(ar, "compress_context", None)
    if compress_context is not None:
        assert compress_context.enable_torch_compile is expected


def test_explicit_torch_compile_overrides_algorithm_heuristic(tiny_opt_model_path, monkeypatch):
    """An explicit `enable_torch_compile` is always honored, even for RTN / tiny iters."""
    monkeypatch.setattr("auto_round.compressors.base.default_enable_torch_compile", lambda *a, **k: False)

    for kwargs in ({"iters": 0}, {"iters": 1}, {"iters": 0, "disable_opt_rtn": True}):
        ar = AutoRound(
            model=tiny_opt_model_path,
            scheme="W4A16",
            nsamples=1,
            enable_torch_compile=True,
            **kwargs,
        )
        _assert_compile(ar, True)


def test_torch_compile_state_is_always_logged(tiny_opt_model_path, monkeypatch, caplog):
    """`post_init` reports the final torch.compile decision on every run."""
    monkeypatch.setattr("auto_round.compressors.base.default_enable_torch_compile", lambda *a, **k: True)
    # AutoRound's logger uses a private handler with propagation disabled.
    monkeypatch.setattr(logger, "propagate", True)

    # RTN turns compilation off, and says why.
    with caplog.at_level(logging.INFO):
        ar = AutoRound(model=tiny_opt_model_path, scheme="W4A16", iters=0, nsamples=1)
        ar.post_init()
    assert "`torch.compile` is disabled" in caplog.text
    assert "single pass" in caplog.text

    # An explicit opt-in is honored and reported as enabled.
    caplog.clear()
    with caplog.at_level(logging.INFO):
        ar = AutoRound(
            model=tiny_opt_model_path,
            scheme="W4A16",
            iters=0,
            nsamples=1,
            enable_torch_compile=True,
        )
        ar.post_init()
    assert "`torch.compile` is enabled" in caplog.text


def test_torch_compile_kept_for_auto_scheme_with_rtn(tiny_opt_model_path, monkeypatch):
    """AutoScheme's delta-loss pass still relies on torch.compile to save VRAM."""
    monkeypatch.setattr("auto_round.compressors.base.default_enable_torch_compile", lambda *a, **k: True)

    auto_scheme = AutoScheme(avg_bits=4.0, options=["W4A16"])
    ar = AutoRound(model=tiny_opt_model_path, scheme=auto_scheme, iters=0, nsamples=1)
    assert ar.enable_torch_compile


def test_torch_compile_windows_defaults(monkeypatch, caplog, tiny_opt_model_path):
    monkeypatch.setattr("auto_round.compressors.base.sys.platform", "win32")
    # AutoRound's logger normally uses a private handler with propagation
    # disabled; enable propagation so pytest's caplog fixture can observe it.
    monkeypatch.setattr(logger, "propagate", True)
    # The production warning uses warning_once and may have been emitted by an
    # earlier test in the same pytest process. Reset its cache so this test is
    # independent of collection order and can assert the warning content.
    logger.warning_once.cache_clear()

    with caplog.at_level(logging.WARNING):
        ar = AutoRound(model=tiny_opt_model_path, scheme="W4A16", iters=0, nsamples=1)
    assert not ar.enable_torch_compile
    if str(ar.device).split(":", 1)[0] == "xpu":
        assert "disabled by default on XPU" not in caplog.text
    else:
        assert "disabled by default on Windows" in caplog.text
        assert "cl.exe" in caplog.text

    caplog.clear()
    logger.warning_once.cache_clear()
    with caplog.at_level(logging.WARNING):
        ar = AutoRound(
            model=tiny_opt_model_path,
            scheme="W4A16",
            iters=0,
            nsamples=1,
            enable_torch_compile=True,
        )
    assert ar.enable_torch_compile
    assert "Forcing `torch.compile` on Windows" in caplog.text

    ar = AutoRound(
        model=tiny_opt_model_path,
        scheme="W4A16",
        iters=0,
        nsamples=1,
        enable_torch_compile=False,
    )
    assert not ar.enable_torch_compile


@pytest.mark.parametrize("scheme,static", [("W4A16", False), ("NVFP4", False), ("FP8_STATIC", True)])
def test_torch_compile_static_activation_guard_before_scheme_resolution(scheme, static):
    compressor = BaseOrchestrator.__new__(BaseOrchestrator)
    compressor.scheme = scheme
    compressor.scheme_context = None
    compressor._user_scheme_overrides = {}
    compressor._torch_compile_user_specified = True
    compressor._apply_torch_compile_constraints(True)
    assert compressor.enable_torch_compile is (not static)
    if static:
        assert compressor._torch_compile_off_reason == "activation is static"
