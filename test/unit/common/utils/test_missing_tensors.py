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

import json
import logging
import os
import tempfile
from types import SimpleNamespace

import pytest
import torch

from auto_round.utils.missing_tensors import (
    _ct_mxfp_quantize_missing_tensors,
    _get_woq_config_from_dir,
    _normalize_tensor_name_for_warning,
    _register_missing_modules_in_ct_ignore,
    _woq_quantize_missing_tensors,
    copy_missing_tensors_from_source,
    quantize_weight_rtn,
    restore_fp32_tensors_from_source,
    split_fused_expert_tensors,
)

# ---------------------------------------------------------------------------
#  Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def _autoround_log_propagate():
    """Temporarily enable propagation on the ``autoround`` logger so that pytest's
    ``caplog`` fixture (which attaches its handler to the root logger) can capture
    warnings emitted via ``logger.warning(...)``. The logger is configured with
    ``propagate=False`` in ``auto_round/logger.py`` to avoid duplicate output in
    production, so we must opt in for the duration of the test."""
    logger = logging.getLogger("autoround")
    original = logger.propagate
    logger.propagate = True
    try:
        yield
    finally:
        logger.propagate = original


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------


def _save_safetensors(tensors: dict, path: str) -> None:
    from safetensors.torch import save_file

    save_file(tensors, path)


def _load_safetensors(path: str) -> dict:
    from safetensors import safe_open

    result = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            result[key] = f.get_tensor(key)
    return result


def _write_config(target_dir: str, qcfg: dict | None = None) -> None:
    config = {}
    if qcfg is not None:
        config["quantization_config"] = qcfg
    with open(os.path.join(target_dir, "config.json"), "w") as f:
        json.dump(config, f)


def _make_auto_round_config(bits=4, group_size=128, sym=True, block_name_to_quantize=None) -> dict:
    qcfg: dict = {
        "quantization_config": {
            "quant_method": "auto-round",
            "packing_format": "auto_round:auto_gptq",
            "bits": bits,
            "group_size": group_size,
            "sym": sym,
        }
    }
    if block_name_to_quantize is not None:
        qcfg["quantization_config"]["block_name_to_quantize"] = block_name_to_quantize
    return qcfg


def _make_compressed_tensors_config(ignore: list | None = None) -> dict:
    """Minimal compressed-tensors ``quantization_config`` with a ``"Linear"`` catch-all group."""
    return {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "provider": "auto-round",
        "config_groups": {
            "group_0": {
                "format": "mxfp8-quantized",
                "targets": ["Linear"],
                "weights": {"num_bits": 8, "type": "float", "group_size": 32},
            }
        },
        "ignore": list(ignore) if ignore is not None else [],
    }


# ===========================================================================
#  split_fused_expert_tensors
# ===========================================================================


@pytest.mark.parametrize("nested", [False, True])
def test_glm_nextn_missing_weights_remain_full_precision(tmp_path, nested):
    """Draft-layer weights absent from the model must survive checkpoint copying."""
    src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
    os.makedirs(src)
    os.makedirs(tgt)
    name = "model.language_model.layers.45.mlp.experts.0.down_proj.weight"
    weight = torch.randn(32, 128, dtype=torch.bfloat16)
    _save_safetensors({name: weight}, os.path.join(src, "model.safetensors"))
    _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
    config = _make_auto_round_config()
    config["model_type"] = "glm5_next"
    text_config = {"num_hidden_layers": 45, "num_nextn_predict_layers": 1}
    if nested:
        config["text_config"] = text_config
    else:
        config.update(text_config)
    from auto_round.compressors.config_resolution import ResolvedScheme
    from auto_round.compressors.layer_config_resolver import extract_regex_config
    from auto_round.schemes import QuantizationScheme
    from auto_round.special_model_handler import get_predefined_ignore_layers
    from auto_round.utils.common import to_standard_regex

    # Exercise the normal ignore-layer/export path with no draft module loaded.
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type="glm5_next", name_or_path=src, architectures=[])
    if nested:
        model.config.text_config = SimpleNamespace(**text_config)
    else:
        for key, value in text_config.items():
            setattr(model.config, key, value)
    ignored = get_predefined_ignore_layers(model)
    assert "layers.45." in ignored
    regex_config = extract_regex_config(
        model=model,
        scheme=ResolvedScheme.from_scheme(QuantizationScheme()),
        layer_config={},
        ignore_layers=",".join(ignored),
    )
    config["quantization_config"]["extra_config"] = {
        to_standard_regex(key): {"bits": value["bits"], "data_type": value["data_type"]}
        for key, value in regex_config.items()
    }
    with open(os.path.join(tgt, "config.json"), "w") as f:
        json.dump(config, f)
    copy_missing_tensors_from_source(src, tgt)
    restored = _load_safetensors(os.path.join(tgt, "model_extra_tensors.safetensors"))
    assert name in restored
    assert restored[name].dtype == weight.dtype
    assert torch.equal(restored[name], weight)
    with open(os.path.join(tgt, "config.json")) as f:
        updated = json.load(f)
    assert updated["quantization_config"]["extra_config"][name.removesuffix(".weight")]["bits"] == 16


class TestSplitFusedExpertTensors:

    def test_normalize_tensor_name_for_warning(self):
        name = "model.layers.12.mlp.experts.3.down_proj.weight"
        assert _normalize_tensor_name_for_warning(name) == "model.layers.<idx>.mlp.experts.<idx>.down_proj.weight"

        bracket_name = "model.layers[12].mlp.experts[3].down_proj.weight"
        assert (
            _normalize_tensor_name_for_warning(bracket_name)
            == "model.layers[<idx>].mlp.experts[<idx>].down_proj.weight"
        )

    def test_stacked_expert_warning_is_logged_once_across_layer_indices(self, caplog, _autoround_log_propagate):
        logging.Logger.warning_once.cache_clear()
        tensors = {
            "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(4, 8, 16),
            "model.language_model.layers.1.mlp.experts.down_proj": torch.randn(4, 8, 16),
        }

        with caplog.at_level("WARNING"):
            split_fused_expert_tensors(tensors)

        messages = [rec.message for rec in caplog.records if "Splitting stacked expert tensor" in rec.message]
        assert len(messages) == 1
        assert ".<idx>." in messages[0]

    def test_2d_and_non_expert_pass_through(self):
        """2-D tensors and 3-D non-expert tensors are returned unchanged."""
        tensors = {
            "mlp.fc1.weight": torch.randn(64, 128),
            "mlp.fc1.bias": torch.randn(64),
            "model.layers.0.something.weight": torch.randn(4, 8, 16),
        }
        result = split_fused_expert_tensors(tensors)
        assert set(result.keys()) == set(tensors.keys())
        for k, v in tensors.items():
            assert torch.equal(result[k], v)

    def test_warns_on_3d_tensor_with_unsupported_parent(self, caplog, _autoround_log_propagate):
        tensors = {
            "model.layers.0.mlp.branch.down_proj.weight": torch.randn(4, 8, 16),
        }

        with caplog.at_level("WARNING"):
            result = split_fused_expert_tensors(tensors)

        assert set(result.keys()) == set(tensors.keys())
        assert any(
            "while splitting expert tensors" in rec.message and "open an issue" in rec.message for rec in caplog.records
        )

    def test_empty_dict_returns_empty(self):
        assert split_fused_expert_tensors({}) == {}

    def test_gate_up_proj_split(self):
        """experts.gate_up_proj [N,2I,H] → N*(gate_proj + up_proj)."""
        N, I, H = 4, 64, 32
        fused = torch.randn(N, 2 * I, H)
        result = split_fused_expert_tensors({"model.layers.0.mlp.experts.gate_up_proj": fused})

        assert "model.layers.0.mlp.experts.gate_up_proj" not in result
        assert len(result) == N * 2
        for i in range(N):
            gk = f"model.layers.0.mlp.experts.{i}.gate_proj.weight"
            uk = f"model.layers.0.mlp.experts.{i}.up_proj.weight"
            assert result[gk].shape == (I, H)
            assert result[uk].shape == (I, H)
            assert torch.equal(result[gk], fused[i, :I, :])
            assert torch.equal(result[uk], fused[i, I:, :])

    def test_gate_up_proj_with_weight_suffix(self):
        N, I, H = 2, 16, 8
        fused = torch.randn(N, 2 * I, H)
        result = split_fused_expert_tensors({"model.experts.gate_up_proj.weight": fused})
        assert "model.experts.gate_up_proj.weight" not in result
        for i in range(N):
            assert f"model.experts.{i}.gate_proj.weight" in result
            assert f"model.experts.{i}.up_proj.weight" in result

    def test_stacked_down_proj(self):
        """experts.down_proj [N,O,I] → N * down_proj.weight."""
        N, O, I = 3, 32, 16
        stacked = torch.randn(N, O, I)
        result = split_fused_expert_tensors({"model.layers.0.mlp.experts.down_proj": stacked})
        assert len(result) == N
        for i in range(N):
            key = f"model.layers.0.mlp.experts.{i}.down_proj.weight"
            assert result[key].shape == (O, I)
            assert torch.equal(result[key], stacked[i])

    def test_moe_container_stacked_proj(self):
        """moe.down_proj [N,O,I] → moe.experts.{i}.down_proj.weight."""
        N, O, I = 3, 32, 16
        stacked = torch.randn(N, O, I)
        result = split_fused_expert_tensors({"model.layers.3.moe.down_proj.weight": stacked})
        assert "model.layers.3.moe.down_proj.weight" not in result
        assert len(result) == N
        for i in range(N):
            key = f"model.layers.3.moe.experts.{i}.down_proj.weight"
            assert result[key].shape == (O, I)
            assert torch.equal(result[key], stacked[i])

    def test_keep_fused_expert_model_type_passthrough(self):
        fused = torch.randn(2, 32, 16)
        tensors = {"model.layers.0.mlp.experts.w13_weight": fused}

        result = split_fused_expert_tensors(tensors, model_type="inkling_mm_model")

        assert set(result.keys()) == set(tensors.keys())
        assert torch.equal(result["model.layers.0.mlp.experts.w13_weight"], fused)

    def test_mixed_fused_and_normal(self):
        N, I, H = 2, 32, 16
        tensors = {
            "mlp.experts.gate_up_proj": torch.randn(N, 2 * I, H),
            "mlp.experts.down_proj": torch.randn(N, H, I),
            "attn.q_proj.weight": torch.randn(H, H),
        }
        result = split_fused_expert_tensors(tensors)
        assert "mlp.experts.gate_up_proj" not in result
        assert "mlp.experts.down_proj" not in result
        assert "attn.q_proj.weight" in result
        for i in range(N):
            assert f"mlp.experts.{i}.gate_proj.weight" in result
            assert f"mlp.experts.{i}.down_proj.weight" in result

    def test_output_tensors_are_contiguous(self):
        N, I, H = 2, 32, 16
        result = split_fused_expert_tensors(
            {
                "mlp.experts.gate_up_proj": torch.randn(N, 2 * I, H),
                "mlp.experts.down_proj": torch.randn(N, H, I),
            }
        )
        for k, v in result.items():
            assert v.is_contiguous(), f"{k} is not contiguous"

    @pytest.mark.parametrize("scale_suffix", ["_scale_inv", "_weight_scale_inv"])
    def test_block_fp8_fused_scale_inv_split(self, scale_suffix):
        """Hy4-flash style: experts.gate_up_proj + experts.gate_up_proj_scale_inv (128x128 blocks)."""
        N, I, H, B = 2, 256, 128, 128
        weight = torch.randn(N, 2 * I, H).to(torch.float8_e4m3fn)
        scale = torch.rand(N, 2 * I // B, H // B)
        down_scale = torch.rand(N, H // B, I // B)
        result = split_fused_expert_tensors(
            {
                "mlp.experts.gate_up_proj": weight,
                f"mlp.experts.gate_up_proj{scale_suffix}": scale,
                f"mlp.experts.down_proj{scale_suffix}": down_scale,
            }
        )
        assert not any("proj_scale_inv" in k or "_weight_scale_inv" in k for k in result)
        for i in range(N):
            gs = result[f"mlp.experts.{i}.gate_proj.weight_scale_inv"]
            us = result[f"mlp.experts.{i}.up_proj.weight_scale_inv"]
            assert torch.equal(gs, scale[i, : I // B])
            assert torch.equal(us, scale[i, I // B :])
            assert result[f"mlp.experts.{i}.gate_proj.weight"].shape == (I, H)
            assert torch.equal(result[f"mlp.experts.{i}.down_proj.weight_scale_inv"], down_scale[i])


# ===========================================================================
#  quantize_weight_rtn
# ===========================================================================


class TestQuantizeWeightRtn:

    def test_output_shapes_4bit_sym(self):
        out_f, in_f, bits, gs = 32, 64, 4, 32
        qw, qz, sc = quantize_weight_rtn(
            torch.randn(out_f, in_f), bits=bits, group_size=gs, sym=True, packing="auto_round:auto_gptq"
        )
        pf = 32 // bits
        ng = in_f // gs
        assert qw.shape == (in_f // pf, out_f)
        assert qz.shape == (ng, out_f // pf)
        assert sc.shape == (ng, out_f)
        assert qw.dtype == torch.int32
        assert sc.dtype == torch.float16

    def test_output_shapes_4bit_asym(self):
        out_f, in_f, bits, gs = 32, 64, 4, 32
        qw, qz, sc = quantize_weight_rtn(
            torch.randn(out_f, in_f), bits=bits, group_size=gs, sym=False, packing="auto_round:auto_gptq"
        )
        assert qw.shape == (in_f // (32 // bits), out_f)

    @staticmethod
    def _unpack_4bit(qw, qz, sc):
        """Unpack [q, z, s] with nibbles along the packed dims."""
        shifts = torch.arange(8, dtype=torch.int32) * 4
        q = (qw[:, None, :].to(torch.int64) >> shifts[None, :, None]) & 0xF
        q = q.reshape(-1, qw.shape[1]).t().contiguous()  # [out, in]
        z = (qz[:, :, None].to(torch.int64) >> shifts[None, None, :]) & 0xF
        z = z.reshape(qz.shape[0], -1).t().contiguous()  # [out, groups]
        s = sc.t().contiguous()  # [out, groups]
        return q, z, s

    @pytest.mark.parametrize("group_size", [-1, 48])
    def test_tensors_fit_the_loader(self, group_size):
        """One group per row, and a last group that is not full."""
        from auto_round_extension.torch.qlinear_torch import QuantLinear

        torch.manual_seed(42)
        w = torch.randn(32, 64) * 0.05
        qw, qz, sc = quantize_weight_rtn(w, bits=4, group_size=group_size, sym=False, packing="auto_round")
        layer = QuantLinear(4, group_size, 64, 32, bias=False)
        layer.load_state_dict({"qweight": qw, "qzeros": qz, "scales": sc})

        q, z, s = self._unpack_4bit(qw, qz, sc)
        groups = torch.arange(64) // layer.group_size
        w_rec = (q - z[:, groups]) * s[:, groups]
        assert (w_rec - w).abs().max() <= 0.51 * s.max()

    def test_asym_auto_round_packing_stores_zp_directly(self):
        """Asym packing for the declared "auto_round" format must store zp directly.

        The model-free config labels asym int artifacts packing_format
        "auto_round" (see _declared_int_packing), which consumers read
        with the qlinear_torch convention: the qzeros nibble IS the zero point.
        Storing zp - 1 there shifts every weight by +scale per group."""
        torch.manual_seed(42)
        w = torch.randn(8, 128) * 0.05
        qw, qz, sc = quantize_weight_rtn(w, bits=4, group_size=128, sym=False, packing="auto_round")
        q, z, s = self._unpack_4bit(qw, qz, sc)  # single group: [8,128], [8,1], [8,1]
        w_rec = (q - z) * s
        assert (w_rec - w).abs().max() <= 0.5 * s.max().float() + 1e-6
        # decoding the same bytes with the +1 (gptq) bias must be measurably wrong
        w_wrong = (q - (z + 1)) * s
        assert (w_wrong - w).abs().mean() > 0.9 * s.float().mean()

    def test_unknown_packing_format_raises(self):
        """A packing string with no registered zero-point convention must fail
        loudly before any quantization work, never silently pick a convention
        (note "auto_round:gptqmodel" is a direct-zp family member, so substring
        matching on "gptq" would be wrong)."""
        with pytest.raises(ValueError, match="unsupported packing format"):
            quantize_weight_rtn(torch.randn(8, 128), bits=4, group_size=128, sym=False, packing="made_up")
        # direct-zp family member containing "gptq" as a substring
        w = torch.randn(8, 128) * 0.05
        torch.manual_seed(3)
        w = torch.randn(8, 128) * 0.05
        qw, qz, sc = quantize_weight_rtn(w, bits=4, group_size=128, sym=False, packing="auto_round:gptqmodel")
        q, z, s = self._unpack_4bit(qw, qz, sc)
        w_rec = (q - z) * s
        assert (w_rec - w).abs().max() <= 0.5 * s.max().float() + 1e-6  # direct-zp convention round-trips

    def test_asym_gptq_packing_stores_zp_minus_one(self):
        """Gptq-family asym packing keeps the qlinear_torch_zp convention.

        packing_format "auto_round:auto_gptq" consumers unpack zeros with +1,
        so the nibble must store zp - 1 (existing behavior, back-compat)."""
        torch.manual_seed(7)
        w = torch.randn(8, 128) * 0.05
        qw, qz, sc = quantize_weight_rtn(w, bits=4, group_size=128, sym=False, packing="auto_round:auto_gptq")
        q, z, s = self._unpack_4bit(qw, qz, sc)
        w_rec = (q - (z + 1)) * s
        assert (w_rec - w).abs().max() <= 0.5 * s.max().float() + 1e-6

    def test_sym_packing_stores_offset_binary_minus_one(self):
        """Sym packing (declared auto_round:auto_gptq) stores the constant 8 as 7."""
        qw, qz, sc = quantize_weight_rtn(
            torch.randn(8, 128), bits=4, group_size=128, sym=True, packing="auto_round:auto_gptq"
        )
        z = (qz[:, :, None].to(torch.int64) >> (torch.arange(8, dtype=torch.int32) * 4)[None, None, :]) & 0xF
        assert (z == 7).all()

    @pytest.mark.parametrize("packing,stored_zp", [("auto_round:auto_gptq", 7), ("auto_round", 8)])
    def test_sym_opt_rtn_matches_qdq_scale(self, packing, stored_zp):
        from auto_round.data_type.int import quant_tensor_opt_rtn_sym

        torch.manual_seed(5)
        w = torch.randn(16, 64)
        qw, qz, sc = quantize_weight_rtn(w, bits=4, group_size=32, sym=True, disable_opt_rtn=False, packing=packing)
        _, ref_scale, _ = quant_tensor_opt_rtn_sym(w, bits=4, group_size=32)
        assert torch.equal(sc, ref_scale.reshape(16, 2).t().to(torch.float16))
        _, z, _ = self._unpack_4bit(qw, qz, sc)
        assert (z == stored_zp).all()

    def test_output_shapes_8bit(self):
        out_f, in_f, bits, gs = 16, 128, 8, 128
        qw, qz, sc = quantize_weight_rtn(
            torch.randn(out_f, in_f), bits=bits, group_size=gs, sym=True, packing="auto_round:auto_gptq"
        )
        pf = 32 // bits
        assert qw.shape == (in_f // pf, out_f)

    def test_outputs_on_cpu(self):
        qw, qz, sc = quantize_weight_rtn(torch.randn(16, 64), bits=4, group_size=32, packing="auto_round:auto_gptq")
        assert qw.device.type == "cpu"
        assert qz.device.type == "cpu"
        assert sc.device.type == "cpu"

    def test_raises_on_1d(self):
        with pytest.raises(AssertionError):
            quantize_weight_rtn(torch.randn(64), bits=4, group_size=32, packing="auto_round:auto_gptq")

    def test_in_features_padding(self):
        qw, _, _ = quantize_weight_rtn(torch.randn(16, 70), bits=4, group_size=32, packing="auto_round:auto_gptq")
        assert qw.shape == (96 // (32 // 4), 16)  # padded to 96


# ===========================================================================
#  _get_woq_config_from_dir
# ===========================================================================


class TestGetWoqConfigFromDir:

    def test_returns_none_when_no_config(self, tmp_path):
        assert _get_woq_config_from_dir(str(tmp_path)) is None

    def test_returns_none_for_wrong_quant_method(self, tmp_path):
        _write_config(
            str(tmp_path),
            {
                "quant_method": "gptq",
                "packing_format": "auto_round:auto_gptq",
                "bits": 4,
                "group_size": 128,
                "sym": True,
            },
        )
        assert _get_woq_config_from_dir(str(tmp_path)) is None

    def test_returns_none_for_wrong_packing_format(self, tmp_path):
        _write_config(
            str(tmp_path),
            {"quant_method": "auto-round", "packing_format": "other", "bits": 4, "group_size": 128, "sym": True},
        )
        assert _get_woq_config_from_dir(str(tmp_path)) is None

    def test_returns_none_for_missing_bits_or_high_bits(self, tmp_path):
        _write_config(
            str(tmp_path),
            {"quant_method": "auto-round", "packing_format": "auto_round:auto_gptq", "group_size": 128, "sym": True},
        )
        assert _get_woq_config_from_dir(str(tmp_path)) is None

    def test_valid_config(self, tmp_path):
        _write_config(
            str(tmp_path),
            {
                "quant_method": "auto-round",
                "packing_format": "auto_round:auto_gptq",
                "bits": 4,
                "group_size": 128,
                "sym": True,
            },
        )
        cfg = _get_woq_config_from_dir(str(tmp_path))
        assert cfg is not None
        assert cfg["bits"] == 4
        assert "block_name_to_quantize" in cfg
        assert "extra_config" in cfg

    @pytest.mark.parametrize("bits", [4, 8])
    def test_mxfp_quantizes_missing_linear_weights(self, tmp_path, bits):
        target_dir = str(tmp_path)
        _write_config(
            target_dir,
            {
                "quant_method": "auto-round",
                "packing_format": "auto_round:llm_compressor",
                "bits": bits,
                "group_size": 32,
                "sym": True,
                "data_type": "mx_fp",
            },
        )
        weight_name = "mtp.layers.0.self_attn.q_proj.weight"
        full_precision_name = "mtp.fc.weight"
        tensors = {
            weight_name: torch.randn(32, 64, dtype=torch.bfloat16),
            full_precision_name: torch.randn(32, 64, dtype=torch.bfloat16),
        }

        result = _woq_quantize_missing_tensors(target_dir, tensors)

        assert "mtp.layers.0.self_attn.q_proj.weight_scale" in result
        if bits == 4:
            assert weight_name not in result
            assert "mtp.layers.0.self_attn.q_proj.weight_packed" in result
        else:
            assert result[weight_name].dtype == torch.float8_e4m3fn
        assert torch.equal(result[full_precision_name], tensors[full_precision_name])
        with open(os.path.join(target_dir, "config.json")) as f:
            qcfg = json.load(f)["quantization_config"]
        assert qcfg["extra_config"]["mtp.fc"]["bits"] == 16
        assert qcfg["extra_config"]["mtp.fc"]["act_data_type"] == "float"


# ===========================================================================
#  copy_missing_tensors_from_source
# ===========================================================================


class TestCopyMissingTensorsFromSource:

    # ----- Detection -----

    def test_plain_copy_of_missing_tensor(self, tmp_path):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        mtp_norm = torch.randn(64)
        _save_safetensors({"mtp.0.norm.weight": mtp_norm}, os.path.join(src, "model.safetensors"))
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
        _write_config(tgt)
        copy_missing_tensors_from_source(src, tgt)
        result = _load_safetensors(os.path.join(tgt, "model_extra_tensors.safetensors"))
        assert "mtp.0.norm.weight" in result
        torch.testing.assert_close(result["mtp.0.norm.weight"], mtp_norm)

    def test_known_parent_layer_not_copied(self, tmp_path):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors(
            {"model.layers.0.self_attn.q_proj.weight": torch.randn(32, 64)}, os.path.join(src, "model.safetensors")
        )
        _save_safetensors(
            {"model.layers.0.self_attn.q_proj.qweight": torch.randint(0, 2**31, (8, 32), dtype=torch.int32)},
            os.path.join(tgt, "model.safetensors"),
        )
        _write_config(tgt)
        copy_missing_tensors_from_source(src, tgt)
        assert not os.path.exists(os.path.join(tgt, "model_extra_tensors.safetensors"))

    def test_nested_nemotron_omni_lm_not_recopied(self, tmp_path):
        """Nemotron-H Omni: ``language_model.backbone.*`` on disk is saved as ``language_model.model.*``."""
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors(
            {"language_model.backbone.layers.0.mixer.experts.0.up_proj.weight": torch.randn(4, 4).bfloat16()},
            os.path.join(src, "model.safetensors"),
        )
        packed = torch.randint(0, 16, (2, 4), dtype=torch.int32)
        saved_name = "language_model.model.layers.0.mixer.experts.0.up_proj.qweight"
        _save_safetensors({saved_name: packed}, os.path.join(tgt, "model.safetensors"))
        _write_config(tgt)
        copy_missing_tensors_from_source(src, tgt)
        assert not os.path.exists(os.path.join(tgt, "model_extra_tensors.safetensors"))
        result = _load_safetensors(os.path.join(tgt, "model.safetensors"))
        assert set(result) == {saved_name}
        torch.testing.assert_close(result[saved_name], packed)

    def test_known_block_prefix_not_copied(self, tmp_path):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors(
            {"model.layers.0.mlp.extra_gate.weight": torch.randn(32, 64)}, os.path.join(src, "model.safetensors")
        )
        _save_safetensors(
            {"model.layers.0.mlp.gate_proj.qweight": torch.randint(0, 2**31, (8, 32), dtype=torch.int32)},
            os.path.join(tgt, "model.safetensors"),
        )
        _write_config(tgt)
        copy_missing_tensors_from_source(src, tgt)
        assert not os.path.exists(os.path.join(tgt, "model_extra_tensors.safetensors"))

    def test_lm_head_never_copied(self, tmp_path):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors({"lm_head.weight": torch.randn(32, 64)}, os.path.join(src, "model.safetensors"))
        _save_safetensors({"model.embed_tokens.weight": torch.randn(32, 64)}, os.path.join(tgt, "model.safetensors"))
        _write_config(tgt)
        copy_missing_tensors_from_source(src, tgt)
        assert not os.path.exists(os.path.join(tgt, "model_extra_tensors.safetensors"))

    def test_already_present_not_duplicated(self, tmp_path):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        t = torch.randn(64, dtype=torch.bfloat16)
        _save_safetensors({"mtp.0.norm.weight": t}, os.path.join(src, "model.safetensors"))
        _save_safetensors({"mtp.0.norm.weight": t}, os.path.join(tgt, "model.safetensors"))
        _write_config(tgt)
        copy_missing_tensors_from_source(src, tgt)
        assert not os.path.exists(os.path.join(tgt, "model_extra_tensors.safetensors"))

    def test_restores_fp32_tensor_saved_as_fp16(self, tmp_path, caplog, _autoround_log_propagate):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        original = torch.tensor([1.0001, -2.0002], dtype=torch.float32)
        unchanged = torch.tensor([3.0], dtype=torch.bfloat16)
        _save_safetensors(
            {"model.special.weight": original, "model.unchanged.weight": unchanged},
            os.path.join(src, "model.safetensors"),
        )
        _save_safetensors(
            {
                "model.special.weight": original.to(torch.float16),
                "model.unchanged.weight": torch.tensor([9.0], dtype=torch.float32),
            },
            os.path.join(tgt, "model.safetensors"),
        )
        _write_config(tgt)

        copy_missing_tensors_from_source(src, tgt)

        result = _load_safetensors(os.path.join(tgt, "model.safetensors"))
        assert "model.special.weight" in caplog.text
        assert result["model.special.weight"].dtype == torch.float32
        assert torch.equal(result["model.special.weight"], original)
        assert torch.equal(result["model.unchanged.weight"], torch.tensor([9.0], dtype=torch.float32))
        assert not os.path.exists(os.path.join(tgt, "model_extra_tensors.safetensors"))

    def test_restores_fp32_tensor_in_indexed_shards(self, tmp_path):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        original = torch.tensor([1.0001, -2.0002], dtype=torch.float32)
        source_shard = "model-00002-of-00002.safetensors"
        target_shard = "model-00001-of-00002.safetensors"
        _save_safetensors(
            {"model.special.weight": original, "model.other.weight": torch.ones(2, dtype=torch.bfloat16)},
            os.path.join(src, source_shard),
        )
        _save_safetensors(
            {"model.special.weight": original.to(torch.bfloat16), "model.other.weight": torch.ones(2)},
            os.path.join(tgt, target_shard),
        )
        with open(os.path.join(src, "model.safetensors.index.json"), "w") as f:
            json.dump(
                {
                    "metadata": {},
                    "weight_map": {"model.special.weight": source_shard, "model.other.weight": source_shard},
                },
                f,
            )
        with open(os.path.join(tgt, "model.safetensors.index.json"), "w") as f:
            json.dump(
                {
                    "metadata": {},
                    "weight_map": {
                        "model.special.weight": target_shard,
                        "model.other.weight": target_shard,
                    },
                },
                f,
            )
        _write_config(tgt)

        copy_missing_tensors_from_source(src, tgt)

        result = _load_safetensors(os.path.join(tgt, target_shard))
        assert result["model.special.weight"].dtype == torch.float32
        assert torch.equal(result["model.special.weight"], original)
        assert torch.equal(result["model.other.weight"], torch.ones(2))
        with open(os.path.join(tgt, "model.safetensors.index.json")) as f:
            assert json.load(f)["weight_map"]["model.special.weight"] == target_shard

    def test_detects_multiple_missing_tensors_from_different_blocks(self, tmp_path):
        """All source tensors from blocks absent in the saved output are copied."""
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors(
            {
                "custom_block.0.norm.weight": torch.randn(64),
                "mtp.0.norm.weight": torch.randn(64),
                "model.embed_tokens.weight": torch.randn(8, 64),
            },
            os.path.join(src, "model.safetensors"),
        )
        _save_safetensors(
            {"model.embed_tokens.weight": torch.randn(8, 64)},
            os.path.join(tgt, "model.safetensors"),
        )
        _write_config(tgt)
        copy_missing_tensors_from_source(src, tgt)
        extra_shard = os.path.join(tgt, "model_extra_tensors.safetensors")
        assert os.path.exists(extra_shard)
        result = _load_safetensors(extra_shard)
        assert "custom_block.0.norm.weight" in result
        assert "mtp.0.norm.weight" in result
        assert "model.embed_tokens.weight" not in result

    # ----- Fused expert splitting -----

    def test_fused_experts_split_and_copied(self, tmp_path):
        N, I, H = 2, 32, 16
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors(
            {
                "model.mtp.0.mlp.experts.gate_up_proj": torch.randn(N, 2 * I, H),
                "model.mtp.0.mlp.experts.down_proj": torch.randn(N, H, I),
            },
            os.path.join(src, "model.safetensors"),
        )
        _save_safetensors({"model.embed_tokens.weight": torch.randn(10, H)}, os.path.join(tgt, "model.safetensors"))
        _write_config(tgt)
        copy_missing_tensors_from_source(src, tgt)
        result = _load_safetensors(os.path.join(tgt, "model_extra_tensors.safetensors"))
        assert "model.mtp.0.mlp.experts.gate_up_proj" not in result
        for i in range(N):
            assert f"model.mtp.0.mlp.experts.{i}.gate_proj.weight" in result
            assert f"model.mtp.0.mlp.experts.{i}.up_proj.weight" in result
            assert f"model.mtp.0.mlp.experts.{i}.down_proj.weight" in result

    def test_fused_experts_woq_quantized(self, tmp_path):
        N, I, H = 2, 32, 16
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors(
            {
                "model.mtp.0.mlp.experts.gate_up_proj": torch.randn(N, 2 * I, H),
                "model.mtp.0.mlp.experts.down_proj": torch.randn(N, H, I),
            },
            os.path.join(src, "model.safetensors"),
        )
        _save_safetensors(
            {"model.layers.0.mlp.fc1.qweight": torch.zeros(H // 8, H, dtype=torch.int32)},
            os.path.join(tgt, "model.safetensors"),
        )
        _write_config(
            tgt,
            {
                "quant_method": "auto-round",
                "packing_format": "auto_round:auto_gptq",
                "bits": 4,
                "group_size": H,
                "sym": True,
            },
        )
        copy_missing_tensors_from_source(src, tgt)
        result = _load_safetensors(os.path.join(tgt, "model_extra_tensors.safetensors"))
        for i in range(N):
            assert f"model.mtp.0.mlp.experts.{i}.gate_proj.qweight" in result
            assert f"model.mtp.0.mlp.experts.{i}.down_proj.qweight" in result
        assert "model.mtp.0.mlp.experts.0.gate_proj.weight" not in result

    # ----- FP8 dequantization -----

    def test_fp8_dequantized_to_bf16(self, tmp_path):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors(
            {
                "mtp.0.ffn.weight": torch.randn(64, 128).to(torch.float8_e4m3fn),
                "mtp.0.ffn.weight_scale_inv": torch.tensor(0.5),
            },
            os.path.join(src, "model.safetensors"),
        )
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
        _write_config(tgt)
        copy_missing_tensors_from_source(src, tgt)
        result = _load_safetensors(os.path.join(tgt, "model_extra_tensors.safetensors"))
        assert "mtp.0.ffn.weight" in result
        assert "mtp.0.ffn.weight_scale_inv" not in result
        assert result["mtp.0.ffn.weight"].dtype == torch.bfloat16

    # ----- WOQ quantization -----

    def test_woq_quantizes_missing_weights(self, tmp_path):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors({"mtp.0.ffn.weight": torch.randn(32, 128)}, os.path.join(src, "model.safetensors"))
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump(_make_auto_round_config(), f)
        copy_missing_tensors_from_source(src, tgt)
        result = _load_safetensors(os.path.join(tgt, "model_extra_tensors.safetensors"))
        assert "mtp.0.ffn.weight" not in result
        assert "mtp.0.ffn.qweight" in result

    def test_block_name_to_ignore_not_quantized(self, tmp_path):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors({"mtp.0.mlp.gate.weight": torch.randn(32, 128)}, os.path.join(src, "model.safetensors"))
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump(_make_auto_round_config(), f)
        copy_missing_tensors_from_source(src, tgt)
        result = _load_safetensors(os.path.join(tgt, "model_extra_tensors.safetensors"))
        assert "mtp.0.mlp.gate.weight" in result
        assert "mtp.0.mlp.gate.qweight" not in result

    # ----- Config / index file updates -----

    def test_config_updated_after_woq(self, tmp_path):
        """block_name_to_quantize is extended with the new mtp block when one already exists."""
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors({"mtp.0.ffn.weight": torch.randn(32, 128)}, os.path.join(src, "model.safetensors"))
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump(_make_auto_round_config(block_name_to_quantize=["model.layers"]), f)
        copy_missing_tensors_from_source(src, tgt)
        with open(os.path.join(tgt, "config.json")) as f:
            cfg = json.load(f)
        block_names = cfg.get("quantization_config", {}).get("block_name_to_quantize", [])
        assert any("mtp" in b for b in block_names)

    def test_config_updated_without_block_name_to_quantize_after_woq(self, tmp_path):
        """When no block_name_to_quantize is set initially, it stays empty after WOQ."""
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors({"mtp.0.ffn.weight": torch.randn(32, 128)}, os.path.join(src, "model.safetensors"))
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump(_make_auto_round_config(), f)
        copy_missing_tensors_from_source(src, tgt)
        with open(os.path.join(tgt, "config.json")) as f:
            cfg = json.load(f)
        block_names = cfg.get("quantization_config", {}).get("block_name_to_quantize", [])
        assert block_names == [], f"Expected no block_name_to_quantize, got: {block_names}"

    def test_config_updated_with_block_name_to_quantize_after_woq(self, tmp_path):
        """When block_name_to_quantize is set, the new mtp block is appended."""
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors({"mtp.0.ffn.weight": torch.randn(32, 128)}, os.path.join(src, "model.safetensors"))
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump(_make_auto_round_config(block_name_to_quantize=["model.layers"]), f)
        copy_missing_tensors_from_source(src, tgt)
        with open(os.path.join(tgt, "config.json")) as f:
            cfg = json.load(f)
        block_names = cfg.get("quantization_config", {}).get("block_name_to_quantize", [])
        assert any("mtp" in b for b in block_names), f"Expected an 'mtp' block, got: {block_names}"

    def test_config_updated_with_extra_config_for_unquantized_2d_weight(self, tmp_path):
        """When a 2-D weight is skipped by BLOCK_NAME_TO_IGNORE, extra_config is updated
        to mark it as full-precision so the inference stack knows not to dequantize it."""
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors({"mtp.0.mlp.gate.weight": torch.randn(32, 128)}, os.path.join(src, "model.safetensors"))
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump(_make_auto_round_config(), f)
        copy_missing_tensors_from_source(src, tgt)
        with open(os.path.join(tgt, "config.json")) as f:
            cfg = json.load(f)
        extra_config = cfg.get("quantization_config", {}).get("extra_config", {})
        assert "mtp.0.mlp.gate" in extra_config
        layer_cfg = extra_config["mtp.0.mlp.gate"]
        assert layer_cfg.get("bits") == 16
        assert layer_cfg.get("data_type") == "fp"

    def test_index_json_updated_for_sharded_target(self, tmp_path):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors({"mtp.0.norm.weight": torch.randn(64)}, os.path.join(src, "model.safetensors"))
        saved_shard = "model-00001-of-00001.safetensors"
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, saved_shard))
        with open(os.path.join(tgt, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": 0}, "weight_map": {"model.embed_tokens.weight": saved_shard}}, f)
        _write_config(tgt)
        copy_missing_tensors_from_source(src, tgt)
        with open(os.path.join(tgt, "model.safetensors.index.json")) as f:
            idx = json.load(f)
        assert idx["weight_map"]["mtp.0.norm.weight"] == "model_extra_tensors.safetensors"

    def test_index_json_is_created_for_single_file_target(self, tmp_path):
        """When the target uses a single safetensors file and tensors are copied, a new
        model.safetensors.index.json is created mapping all tensors to their shards."""
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors({"mtp.0.norm.weight": torch.randn(64)}, os.path.join(src, "model.safetensors"))
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
        _write_config(tgt)
        copy_missing_tensors_from_source(src, tgt)
        index_path = os.path.join(tgt, "model.safetensors.index.json")
        assert os.path.exists(index_path), "An index.json should be created for single-file targets"
        with open(index_path) as f:
            index = json.load(f)
        weight_map = index["weight_map"]
        assert "mtp.0.norm.weight" in weight_map
        assert "model.embed_tokens.weight" in weight_map
        assert weight_map["mtp.0.norm.weight"] == "model_extra_tensors.safetensors"
        assert weight_map["model.embed_tokens.weight"] == "model.safetensors"

    def test_talker_missing_weight_is_never_woq_quantized(self):
        """Talker weights must stay BF16/full precision even in WOQ exports."""
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as target_dir:
            talker_weight = torch.randn(32, 64, dtype=torch.bfloat16)
            _save_safetensors(
                {"talker.model.layers.0.mlp.experts.0.up_proj.weight": talker_weight},
                os.path.join(source_dir, "model.safetensors"),
            )
            _save_safetensors(
                {
                    "thinker.model.layers.0.mlp.experts.0.up_proj.qweight": torch.randint(
                        0, 16, (8, 32), dtype=torch.int32
                    )
                },
                os.path.join(target_dir, "model.safetensors"),
            )
            with open(os.path.join(target_dir, "config.json"), "w") as f:
                json.dump(
                    _make_auto_round_config(bits=4, group_size=64, sym=True)
                    | {
                        "quantization_config": _make_auto_round_config(bits=4, group_size=64, sym=True)[
                            "quantization_config"
                        ]
                        | {"block_name_to_quantize": "thinker.model.layers"}
                    },
                    f,
                )

            copy_missing_tensors_from_source(source_dir, target_dir)

            result = _load_safetensors(os.path.join(target_dir, "model_extra_tensors.safetensors"))
            assert "talker.model.layers.0.mlp.experts.0.up_proj.weight" in result
            assert "talker.model.layers.0.mlp.experts.0.up_proj.qweight" not in result

    def test_talker_fused_projection_not_treated_as_missing_when_expanded_components_exist(self):
        """Talker fused projection keys must not be marked missing if their per-expert 2D
        components are already saved (via _expand_fused_experts during export).

        This is the inverse of the previous test: the target already has the per-expert
        2D weights that _expand_fused_experts produced from the fused 3D source key.
        copy_missing_tensors_from_source should NOT re-split the source fused 3D key
        and add duplicate per-expert weights.
        """
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as target_dir:
            # Source has fused 3D expert params (what the original checkpoint looks like)
            _save_safetensors(
                {
                    # These are the original fused 3D keys that appear in the source checkpoint.
                    # In practice num_experts=4 in the tiny test config.
                    "talker.model.layers.0.mlp.experts.gate_up_proj": torch.randn(4, 16, 32),
                    "talker.model.layers.0.mlp.experts.down_proj": torch.randn(4, 32, 16),
                },
                os.path.join(source_dir, "model.safetensors"),
            )
            # Target already has the per-expert 2D weights that _expand_fused_experts
            # produced during export. These are the correct shape expected by transformers.
            _save_safetensors(
                {
                    # gate_up_proj split into gate_proj + up_proj
                    "talker.model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(8, 32),
                    "talker.model.layers.0.mlp.experts.0.up_proj.weight": torch.randn(8, 32),
                    "talker.model.layers.0.mlp.experts.1.gate_proj.weight": torch.randn(8, 32),
                    "talker.model.layers.0.mlp.experts.1.up_proj.weight": torch.randn(8, 32),
                    # down_proj as per-expert 2D
                    "talker.model.layers.0.mlp.experts.0.down_proj.weight": torch.randn(32, 8),
                    "talker.model.layers.0.mlp.experts.1.down_proj.weight": torch.randn(32, 8),
                    # Also have some thinker quantized weights
                    "thinker.model.layers.0.mlp.experts.0.gate_proj.qweight": torch.randint(
                        0, 16, (8, 32), dtype=torch.int32
                    ),
                },
                os.path.join(target_dir, "model.safetensors"),
            )
            _write_config(target_dir)

            copy_missing_tensors_from_source(source_dir, target_dir)

            # The fused keys must NOT be treated as missing — their expanded
            # per-expert 2D components are already in the target.
            extra_shard = os.path.join(target_dir, "model_extra_tensors.safetensors")
            assert not os.path.exists(extra_shard), (
                "Fused talker expert keys should not be treated as missing when "
                "their per-expert 2D components are already saved"
            )


# ===========================================================================
#  _register_missing_modules_in_ct_ignore: compressed-tensors ``ignore`` fix
#
#  Copied-through (unquantized) Linear modules — most notably MTP layers that
#  ``transformers`` does not instantiate — must be added to the compressed-tensors
#  ``ignore`` list so a ``"Linear"`` catch-all target does not make an inference
#  engine (e.g. vLLM) treat them as quantized and fail to load their scale-less
#  weights.
# ===========================================================================


class TestRegisterMissingModulesInCtIgnore:

    def test_mtp_linear_added_to_ignore_in_both_config_files(self, tmp_path):
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors(
            {
                "mtp.fc.weight": torch.randn(32, 64),
                "mtp.layers.0.self_attn.q_proj.weight": torch.randn(32, 64),
                "mtp.norm.weight": torch.randn(64),  # 1-D: not a Linear, must NOT be ignored
            },
            os.path.join(src, "model.safetensors"),
        )
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
        qcfg = _make_compressed_tensors_config()
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump({"quantization_config": qcfg}, f)
        with open(os.path.join(tgt, "quantization_config.json"), "w") as f:
            json.dump(qcfg, f)

        copy_missing_tensors_from_source(src, tgt)

        with open(os.path.join(tgt, "config.json")) as f:
            embedded_ignore = json.load(f)["quantization_config"]["ignore"]
        assert "mtp.fc" in embedded_ignore
        assert "mtp.layers.0.self_attn.q_proj" not in embedded_ignore
        assert "mtp.norm" not in embedded_ignore  # 1-D norm is not matched by a "Linear" catch-all

        extra_tensors = _load_safetensors(os.path.join(tgt, "model_extra_tensors.safetensors"))
        assert extra_tensors["mtp.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
        assert "mtp.layers.0.self_attn.q_proj.weight_packed" not in extra_tensors
        assert "mtp.layers.0.self_attn.q_proj.weight_scale" in extra_tensors

        with open(os.path.join(tgt, "quantization_config.json")) as f:
            standalone_ignore = json.load(f)["ignore"]
        assert "mtp.fc" in standalone_ignore
        assert "mtp.layers.0.self_attn.q_proj" not in standalone_ignore

    def test_explicit_mxfp_targets_include_quantized_missing_module(self, tmp_path):
        tgt = str(tmp_path)
        qcfg = _make_compressed_tensors_config()
        qcfg["config_groups"]["group_0"]["targets"] = ["model.layers.0.self_attn.q_proj"]
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump({"quantization_config": qcfg}, f)
        with open(os.path.join(tgt, "quantization_config.json"), "w") as f:
            json.dump(qcfg, f)
        tensors = {"mtp.layers.0.self_attn.q_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16)}

        result, quantized = _ct_mxfp_quantize_missing_tensors(tgt, tensors)

        assert quantized == {"mtp.layers.0.self_attn.q_proj"}
        assert result["mtp.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
        for cfg_file in ("config.json", "quantization_config.json"):
            with open(os.path.join(tgt, cfg_file)) as f:
                cfg = json.load(f)
            target_qcfg = cfg.get("quantization_config", cfg)
            assert "mtp.layers.0.self_attn.q_proj" in target_qcfg["config_groups"]["group_0"]["targets"]

    def test_mxfp4_group_packs_missing_module(self, tmp_path):
        tgt = str(tmp_path)
        qcfg = _make_compressed_tensors_config()
        qcfg["config_groups"]["group_0"]["format"] = "mxfp4-pack-quantized"
        qcfg["config_groups"]["group_0"]["weights"]["num_bits"] = 4
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump({"quantization_config": qcfg}, f)
        tensors = {"mtp.layers.0.self_attn.q_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16)}

        result, quantized = _ct_mxfp_quantize_missing_tensors(tgt, tensors)

        assert quantized == {"mtp.layers.0.self_attn.q_proj"}
        assert "mtp.layers.0.self_attn.q_proj.weight_packed" in result
        assert "mtp.layers.0.self_attn.q_proj.weight" not in result

    def test_exact_mxfp_group_overrides_linear_fallback(self, tmp_path):
        tgt = str(tmp_path)
        qcfg = _make_compressed_tensors_config()
        exact_module = "mtp.layers.0.self_attn.q_proj"
        qcfg["config_groups"]["group_1"] = {
            "format": "mxfp4-pack-quantized",
            "targets": [exact_module],
            "weights": {"num_bits": 4, "type": "float", "group_size": 32},
        }
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump({"quantization_config": qcfg}, f)
        tensors = {
            f"{exact_module}.weight": torch.randn(32, 64, dtype=torch.bfloat16),
            "mtp.layers.1.self_attn.q_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16),
        }

        result, quantized = _ct_mxfp_quantize_missing_tensors(tgt, tensors)

        assert quantized == {exact_module, "mtp.layers.1.self_attn.q_proj"}
        assert f"{exact_module}.weight_packed" in result
        assert f"{exact_module}.weight" not in result
        fallback_weight = "mtp.layers.1.self_attn.q_proj.weight"
        assert result[fallback_weight].dtype == torch.float8_e4m3fn
        with open(os.path.join(tgt, "config.json")) as f:
            groups = json.load(f)["quantization_config"]["config_groups"]
        assert exact_module in groups["group_1"]["targets"]
        assert "mtp.layers.1.self_attn.q_proj" not in groups["group_1"]["targets"]

    def test_explicit_non_mxfp_group_is_not_overridden_by_mxfp_fallback(self, tmp_path):
        tgt = str(tmp_path)
        qcfg = _make_compressed_tensors_config()
        exact_module = "mtp.layers.0.self_attn.q_proj"
        qcfg["config_groups"]["group_1"] = {
            "format": "float-quantized",
            "targets": [exact_module],
            "weights": {"num_bits": 8, "type": "float", "group_size": 32},
        }
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump({"quantization_config": qcfg}, f)
        weight_name = f"{exact_module}.weight"
        tensors = {weight_name: torch.randn(32, 64, dtype=torch.bfloat16)}

        result, quantized = _ct_mxfp_quantize_missing_tensors(tgt, tensors)

        assert quantized == set()
        assert result is tensors

    def test_fp8_static_group_does_not_mxfp_quantize_missing_module(self, tmp_path):
        tgt = str(tmp_path)
        qcfg = _make_compressed_tensors_config()
        qcfg["config_groups"]["group_0"]["format"] = "float-quantized"
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump({"quantization_config": qcfg}, f)
        weight_name = "mtp.layers.0.self_attn.q_proj.weight"
        tensors = {weight_name: torch.randn(32, 64, dtype=torch.bfloat16)}

        result, quantized = _ct_mxfp_quantize_missing_tensors(tgt, tensors)

        assert quantized == set()
        assert result is tensors

    def test_non_mxfp_catch_all_skips_mxfp_override_group(self, tmp_path):
        tgt = str(tmp_path)
        qcfg = _make_compressed_tensors_config()
        qcfg["config_groups"]["group_0"]["targets"] = ["model.layers.0.self_attn.q_proj"]
        qcfg["config_groups"]["group_1"] = {
            "format": "pack-quantized",
            "targets": ["Linear"],
            "weights": {"num_bits": 4, "type": "int", "group_size": 128},
        }
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump({"quantization_config": qcfg}, f)
        tensors = {"mtp.layers.0.self_attn.q_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16)}

        result, quantized = _ct_mxfp_quantize_missing_tensors(tgt, tensors)

        assert quantized == set()
        assert result is tensors

    def test_existing_regex_ignore_not_duplicated(self, tmp_path):
        tgt = str(tmp_path / "tgt")
        os.makedirs(tgt)
        qcfg = _make_compressed_tensors_config(ignore=["re:.*mtp.*"])
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump({"quantization_config": qcfg}, f)

        _register_missing_modules_in_ct_ignore(tgt, {"mtp.fc.weight": torch.randn(32, 64)})

        with open(os.path.join(tgt, "config.json")) as f:
            ignore = json.load(f)["quantization_config"]["ignore"]
        assert ignore == ["re:.*mtp.*"], "a covering regex should suppress redundant exact-name entries"

    def test_non_prefix_regex_does_not_suppress_exact_name(self, tmp_path):
        tgt = str(tmp_path / "tgt")
        os.makedirs(tgt)
        qcfg = _make_compressed_tensors_config(ignore=["re:mtp"])
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump({"quantization_config": qcfg}, f)

        _register_missing_modules_in_ct_ignore(tgt, {"model.mtp.fc.weight": torch.randn(32, 64)})

        with open(os.path.join(tgt, "config.json")) as f:
            ignore = json.load(f)["quantization_config"]["ignore"]
        assert ignore == ["re:mtp", "model.mtp.fc"]

    def test_save_model_preserves_ignore_in_both_config_files(self, tmp_path):
        from types import SimpleNamespace

        from auto_round.export.common.serialization import save_model

        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        _save_safetensors({"mtp.fc.weight": torch.randn(32, 64)}, os.path.join(src, "model.safetensors"))
        _save_safetensors({"model.embed_tokens.weight": torch.randn(8, 64)}, os.path.join(tgt, "model.safetensors"))
        with open(os.path.join(src, "config.json"), "w") as f:
            json.dump({}, f)
        qcfg = _make_compressed_tensors_config()
        model = SimpleNamespace(name_or_path=src, config=SimpleNamespace(quantization_config=qcfg))

        save_model(model, tgt, immediate_saving=True)

        with open(os.path.join(tgt, "config.json")) as f:
            embedded_ignore = json.load(f)["quantization_config"]["ignore"]
        with open(os.path.join(tgt, "quantization_config.json")) as f:
            standalone_ignore = json.load(f)["ignore"]
        assert "mtp.fc" in embedded_ignore
        assert "mtp.fc" in standalone_ignore

    def test_config_groups_with_other_quant_method_untouched(self, tmp_path):
        tgt = str(tmp_path / "tgt")
        os.makedirs(tgt)
        qcfg = _make_compressed_tensors_config()
        qcfg["quant_method"] = "other"
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump({"quantization_config": qcfg}, f)

        _register_missing_modules_in_ct_ignore(tgt, {"mtp.fc.weight": torch.randn(32, 64)})

        with open(os.path.join(tgt, "config.json")) as f:
            ignore = json.load(f)["quantization_config"]["ignore"]
        assert ignore == []

    def test_idempotent_no_duplicate_exact_names(self, tmp_path):
        tgt = str(tmp_path / "tgt")
        os.makedirs(tgt)
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump({"quantization_config": _make_compressed_tensors_config()}, f)
        missing = {"mtp.fc.weight": torch.randn(32, 64)}

        _register_missing_modules_in_ct_ignore(tgt, missing)
        _register_missing_modules_in_ct_ignore(tgt, missing)

        with open(os.path.join(tgt, "config.json")) as f:
            ignore = json.load(f)["quantization_config"]["ignore"]
        assert ignore.count("mtp.fc") == 1

    def test_non_compressed_tensors_config_untouched(self, tmp_path):
        """The WOQ / auto_round:auto_gptq config has no ``config_groups`` and must be left alone."""
        tgt = str(tmp_path / "tgt")
        os.makedirs(tgt)
        with open(os.path.join(tgt, "config.json"), "w") as f:
            json.dump(_make_auto_round_config(), f)

        _register_missing_modules_in_ct_ignore(tgt, {"mtp.fc.weight": torch.randn(32, 64)})

        with open(os.path.join(tgt, "config.json")) as f:
            qcfg = json.load(f)["quantization_config"]
        assert "ignore" not in qcfg


# ===========================================================================
#  restore_fp32_tensors_from_source: decoupled from MTP handling
#
#  Regression coverage for Qwen/Qwen3.5-0.8B-style checkpoints, which keep
#  ``linear_attn.norm.weight`` in FP32 and additional ``mtp.*`` tensors that are
#  absent from the saved output. Both must be handled by default, independent
#  of each other and of ``AR_DISABLE_COPY_MTP_WEIGHTS``.
# ===========================================================================


class TestRestoreFp32DecoupledFromMtp:

    def _write_qwen35_checkpoints(self, src: str, tgt: str) -> tuple[torch.Tensor, torch.Tensor]:
        os.makedirs(src, exist_ok=True)
        os.makedirs(tgt, exist_ok=True)
        norm_weight = torch.tensor([1.0001, -2.0002, 3.0003], dtype=torch.float32)
        mtp_weight = torch.randn(32, 64, dtype=torch.bfloat16)
        _save_safetensors(
            {
                "model.language_model.layers.0.linear_attn.norm.weight": norm_weight,
                "model.language_model.mtp.0.fc.weight": mtp_weight,
            },
            os.path.join(src, "model.safetensors"),
        )
        _save_safetensors(
            {
                # Downcast during save, as `model.save_pretrained` does under bf16 dtype.
                "model.language_model.layers.0.linear_attn.norm.weight": norm_weight.to(torch.bfloat16),
                "model.language_model.embed_tokens.weight": torch.randn(8, 64),
            },
            os.path.join(tgt, "model.safetensors"),
        )
        _write_config(tgt)
        return norm_weight, mtp_weight

    def test_restore_fp32_tensors_from_source_runs_standalone(self, tmp_path):
        """restore_fp32_tensors_from_source must fix FP32 precision loss on its own,
        with no dependency on the missing-tensor (MTP) copy logic."""
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        norm_weight, _ = self._write_qwen35_checkpoints(src, tgt)

        restore_fp32_tensors_from_source(src, tgt)

        result = _load_safetensors(os.path.join(tgt, "model.safetensors"))
        restored = result["model.language_model.layers.0.linear_attn.norm.weight"]
        assert restored.dtype == torch.float32
        assert torch.equal(restored, norm_weight)
        # The MTP-only tensor must remain untouched by the fp32-only restore.
        assert not os.path.exists(os.path.join(tgt, "model_extra_tensors.safetensors"))

    def test_fp32_restore_not_gated_by_mtp_disable_flag(self, tmp_path, monkeypatch):
        """FP32 restoration must run by default even when AR_DISABLE_COPY_MTP_WEIGHTS
        disables the (separate) missing-tensor copy, mirroring how `save_model` now
        calls the two features independently."""
        import auto_round.envs as envs
        from auto_round.export.common.serialization import save_model

        src = str(tmp_path / "src")
        os.makedirs(src)
        norm_weight = torch.tensor([1.0001, -2.0002, 3.0003], dtype=torch.float32)
        _save_safetensors(
            {
                "model.language_model.layers.0.linear_attn.norm.weight": norm_weight,
                "model.language_model.mtp.0.fc.weight": torch.randn(32, 64, dtype=torch.bfloat16),
            },
            os.path.join(src, "model.safetensors"),
        )

        monkeypatch.setattr(envs, "AR_DISABLE_COPY_MTP_WEIGHTS", True)

        class _FakeModel:
            name_or_path = src

            def save_pretrained(self, save_dir, max_shard_size=None, safe_serialization=None):
                pass

        with tempfile.TemporaryDirectory() as tmp_save_dir:
            _save_safetensors(
                {
                    "model.language_model.layers.0.linear_attn.norm.weight": norm_weight.to(torch.bfloat16),
                    "model.language_model.embed_tokens.weight": torch.randn(8, 64),
                },
                os.path.join(tmp_save_dir, "model.safetensors"),
            )
            _write_config(tmp_save_dir)

            save_model(_FakeModel(), tmp_save_dir, immediate_saving=True)

            result = _load_safetensors(os.path.join(tmp_save_dir, "model.safetensors"))
            restored = result["model.language_model.layers.0.linear_attn.norm.weight"]
            assert restored.dtype == torch.float32
            assert torch.equal(restored, norm_weight)
            # MTP copy is disabled, so the mtp tensor must NOT be copied.
            assert not os.path.exists(os.path.join(tmp_save_dir, "model_extra_tensors.safetensors"))

    def test_mtp_and_fp32_both_restored_when_enabled(self, tmp_path, monkeypatch):
        """With the MTP-disable flag off (default), both fp32 restore and MTP tensor
        copy must be applied together via save_model."""
        import auto_round.envs as envs
        from auto_round.export.common.serialization import save_model

        src = str(tmp_path / "src")
        os.makedirs(src)
        norm_weight = torch.tensor([1.0001, -2.0002, 3.0003], dtype=torch.float32)
        mtp_weight = torch.randn(32, 64, dtype=torch.bfloat16)
        _save_safetensors(
            {
                "model.language_model.layers.0.linear_attn.norm.weight": norm_weight,
                "model.language_model.mtp.0.fc.weight": mtp_weight,
            },
            os.path.join(src, "model.safetensors"),
        )

        monkeypatch.setattr(envs, "AR_DISABLE_COPY_MTP_WEIGHTS", False)

        class _FakeModel:
            name_or_path = src

            def save_pretrained(self, save_dir, max_shard_size=None, safe_serialization=None):
                pass

        with tempfile.TemporaryDirectory() as tmp_save_dir:
            _save_safetensors(
                {
                    "model.language_model.layers.0.linear_attn.norm.weight": norm_weight.to(torch.bfloat16),
                    "model.language_model.embed_tokens.weight": torch.randn(8, 64),
                },
                os.path.join(tmp_save_dir, "model.safetensors"),
            )
            _write_config(tmp_save_dir)

            save_model(_FakeModel(), tmp_save_dir, immediate_saving=True)

            result = _load_safetensors(os.path.join(tmp_save_dir, "model.safetensors"))
            restored = result["model.language_model.layers.0.linear_attn.norm.weight"]
            assert restored.dtype == torch.float32
            assert torch.equal(restored, norm_weight)

            extra = _load_safetensors(os.path.join(tmp_save_dir, "model_extra_tensors.safetensors"))
            assert "model.language_model.mtp.0.fc.weight" in extra
            torch.testing.assert_close(extra["model.language_model.mtp.0.fc.weight"], mtp_weight)

    def test_all_fp32_source_is_not_restored(self, tmp_path):
        """An all-FP32 source (e.g. fake format export to bf16) must keep the saved tensors."""
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        weight = torch.randn(32, 64)
        _save_safetensors({"model.layers.0.mlp.up_proj.weight": weight}, os.path.join(src, "model.safetensors"))
        _save_safetensors(
            {"model.layers.0.mlp.up_proj.weight": weight.to(torch.bfloat16)}, os.path.join(tgt, "model.safetensors")
        )
        _write_config(tgt)

        restore_fp32_tensors_from_source(src, tgt)

        result = _load_safetensors(os.path.join(tgt, "model.safetensors"))
        assert result["model.layers.0.mlp.up_proj.weight"].dtype == torch.bfloat16

    def test_modified_fp32_tensor_is_not_restored(self, tmp_path):
        """FP32 source tensors altered by quantization (fake format) must not be overwritten."""
        src, tgt = str(tmp_path / "src"), str(tmp_path / "tgt")
        os.makedirs(src)
        os.makedirs(tgt)
        norm_weight = torch.tensor([1.0001, -2.0002, 3.0003], dtype=torch.float32)
        weight = torch.randn(32, 64)
        fake_quantized = (weight * 4).round().div(4).to(torch.bfloat16) + 1
        _save_safetensors(
            {
                "model.layers.0.norm.weight": norm_weight,
                "model.layers.0.mlp.up_proj.weight": weight,
                "model.embed_tokens.weight": torch.randn(8, 64, dtype=torch.bfloat16),
            },
            os.path.join(src, "model.safetensors"),
        )
        _save_safetensors(
            {
                "model.layers.0.norm.weight": norm_weight.to(torch.bfloat16),
                "model.layers.0.mlp.up_proj.weight": fake_quantized,
            },
            os.path.join(tgt, "model.safetensors"),
        )
        _write_config(tgt)

        restore_fp32_tensors_from_source(src, tgt)

        result = _load_safetensors(os.path.join(tgt, "model.safetensors"))
        assert torch.equal(result["model.layers.0.norm.weight"], norm_weight)
        assert torch.equal(result["model.layers.0.mlp.up_proj.weight"], fake_quantized)


class TestKeepSpecialFp32Params:

    def test_meta_loader_marks_fp32_params_and_buffers(self, tmp_path):
        from types import SimpleNamespace
        from unittest.mock import patch

        from auto_round.context.model import ModelContext
        from auto_round.utils.disk_stream_util import SafetensorsIndex, materialize_module

        norm_weight = torch.tensor([1.0001, -2.0002, 3.0003, 4.0004])
        _save_safetensors(
            {
                "block.norm.weight": norm_weight,
                "block.norm.bias": torch.zeros(4, dtype=torch.bfloat16),
                "block.proj.weight": torch.randn(4, 4, dtype=torch.bfloat16),
                "block.scale": norm_weight.clone(),
            },
            str(tmp_path / "model.safetensors"),
        )
        with torch.device("meta"):
            model = torch.nn.Module()
            model.block = self._make_model().to(torch.bfloat16)
            model.block.register_buffer("scale", torch.empty(4))
        index = SafetensorsIndex(str(tmp_path))
        context = SimpleNamespace(trust_remote_code=False)
        with patch("auto_round.utils.disk_stream_util.build_meta_model", return_value=(model, None, index)):
            loaded, _, loaded_index = ModelContext._build_disk_stream_model(context, str(tmp_path))

        assert loaded is model
        assert loaded_index is index
        assert set(model._keep_in_fp32_modules) == {"block.norm.weight", "block.scale"}
        assert all(tensor.is_meta for tensor in model.parameters())
        assert model.block.scale.is_meta
        materialize_module(model.block, "block", index, device="cpu")
        assert torch.equal(model.block.norm.weight, norm_weight)
        assert model.block.norm.weight.dtype == torch.float32
        assert torch.equal(model.block.scale, norm_weight)
        assert model.block.scale.dtype == torch.float32

    def test_all_fp32_meta_checkpoint_is_untouched(self, tmp_path):
        from auto_round.utils.missing_tensors import keep_special_fp32_params

        _save_safetensors(self._make_model().state_dict(), str(tmp_path / "model.safetensors"))
        with torch.device("meta"):
            model = self._make_model().to(torch.bfloat16)

        assert keep_special_fp32_params(model, str(tmp_path)) == []
        assert model.norm.weight.is_meta
        assert model.norm.weight.dtype == torch.bfloat16

    def test_meta_checkpoint_keeps_fp32_through_materialization(self, tmp_path):
        from auto_round.utils.disk_stream_util import SafetensorsIndex, free_module, materialize_module
        from auto_round.utils.missing_tensors import keep_special_fp32_params
        from auto_round.utils.model import cast_model_dtype

        norm_weight = torch.tensor([1.0001, -2.0002, 3.0003, 4.0004])
        _save_safetensors(
            {
                "block.norm.weight": norm_weight,
                "block.norm.bias": torch.zeros(4, dtype=torch.bfloat16),
                "block.proj.weight": torch.randn(4, 4, dtype=torch.bfloat16),
            },
            str(tmp_path / "model.safetensors"),
        )
        model = torch.nn.Module()
        with torch.device("meta"):
            model.block = self._make_model().to(torch.bfloat16)

        assert keep_special_fp32_params(model, str(tmp_path)) == ["block.norm.weight"]
        assert all(tensor.is_meta for tensor in model.parameters())
        cast_model_dtype(model, torch.bfloat16)
        assert model.block.norm.weight.dtype == torch.float32

        index = SafetensorsIndex(str(tmp_path))
        for _ in range(2):
            materialize_module(model.block, "block", index, device="cpu")
            assert model.block.norm.weight.dtype == torch.float32
            assert torch.equal(model.block.norm.weight, norm_weight)
            assert model.block.proj.weight.dtype == torch.bfloat16
            free_module(model.block)

    @staticmethod
    def _make_model():
        model = torch.nn.Module()
        model.norm = torch.nn.LayerNorm(4)
        model.proj = torch.nn.Linear(4, 4, bias=False)
        return model

    def test_mixed_checkpoint_keeps_fp32_after_cast(self, tmp_path):
        from auto_round.utils.missing_tensors import keep_special_fp32_params
        from auto_round.utils.model import cast_model_dtype

        norm_weight = torch.tensor([1.0001, -2.0002, 3.0003, 4.0004])
        _save_safetensors(
            {
                "norm.weight": norm_weight,
                "norm.bias": torch.zeros(4, dtype=torch.bfloat16),
                "proj.weight": torch.randn(4, 4, dtype=torch.bfloat16),
            },
            str(tmp_path / "model.safetensors"),
        )
        model = self._make_model().to(torch.bfloat16)

        assert keep_special_fp32_params(model, str(tmp_path)) == ["norm.weight"]
        model = cast_model_dtype(model, torch.bfloat16)

        assert model.norm.weight.dtype == torch.float32
        assert torch.equal(model.norm.weight, norm_weight)
        assert model.proj.weight.dtype == torch.bfloat16

    def test_mixed_checkpoint_keeps_fp32_loaded_model_param_after_cast(self, tmp_path):
        from auto_round.utils.missing_tensors import keep_special_fp32_params
        from auto_round.utils.model import cast_model_dtype

        norm_weight = torch.tensor([1.0001, -2.0002, 3.0003, 4.0004])
        _save_safetensors(
            {
                "norm.weight": norm_weight,
                "norm.bias": torch.zeros(4, dtype=torch.bfloat16),
                "proj.weight": torch.randn(4, 4, dtype=torch.bfloat16),
            },
            str(tmp_path / "model.safetensors"),
        )
        model = self._make_model()

        assert keep_special_fp32_params(model, str(tmp_path)) == ["norm.weight"]
        model = cast_model_dtype(model, torch.bfloat16)

        assert model.norm.weight.dtype == torch.float32
        assert torch.equal(model.norm.weight, norm_weight)
        assert model.proj.weight.dtype == torch.bfloat16

    def test_checkpoint_fp32_restore_uses_resolved_revision(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        import auto_round.utils.missing_tensors as missing_tensors
        import auto_round.utils.model as model_utils

        calls = {}

        def fake_download(repo_id, platform, revision):
            calls.update(repo_id=repo_id, platform=platform, revision=revision)
            return str(tmp_path)

        monkeypatch.setattr(model_utils, "download_or_get_path", fake_download)
        monkeypatch.setattr(missing_tensors, "keep_special_fp32_params", lambda model, source_dir: [])
        model = self._make_model()
        model.config = SimpleNamespace(_commit_hash="resolved-commit")

        model_utils._keep_checkpoint_fp32_params(model, "org/model", "hf", revision="requested-branch")

        assert calls == {"repo_id": "org/model", "platform": "hf", "revision": "resolved-commit"}

    def test_all_fp32_checkpoint_is_untouched(self, tmp_path):
        from auto_round.utils.missing_tensors import keep_special_fp32_params

        model = self._make_model()
        _save_safetensors(model.state_dict(), str(tmp_path / "model.safetensors"))
        model = model.to(torch.bfloat16)

        assert keep_special_fp32_params(model, str(tmp_path)) == []
        assert model.norm.weight.dtype == torch.bfloat16


def test_model_free_index_total_size_matches_payload(tmp_path):
    """_write_index_file must record the real referenced payload, not 0."""
    from safetensors.torch import save_file

    from auto_round.utils.model_free_utils import _write_index_file

    save_file({"a": torch.zeros(4, 8, dtype=torch.bfloat16)}, str(tmp_path / "s1.safetensors"))
    save_file(
        {"b": torch.zeros(3, dtype=torch.float32), "c": torch.zeros(5, dtype=torch.uint8)},
        str(tmp_path / "s2.safetensors"),
    )
    _write_index_file(str(tmp_path), {"a": "s1.safetensors", "b": "s2.safetensors", "c": "s2.safetensors"})
    with open(tmp_path / "model.safetensors.index.json") as f:
        index = json.load(f)
    assert index["metadata"]["total_size"] == 4 * 8 * 2 + 3 * 4 + 5
