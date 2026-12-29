#!/usr/bin/env python
#
# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Unit tests for MOE GEMM kernel.

This tests the ARK MOE GEMM kernel at the unit test level
"""

import auto_round_kernel
import pytest
import torch

ark = auto_round_kernel
CRI_SYCL_TARGETS = {"cri", "intel_gpu_cri"}


def is_xpu_available():
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def has_moe_gemm():
    """Check if MOE GEMM kernel is available."""
    if ark.xpu_lib is None:
        return False
    return hasattr(ark.xpu_lib, "moe_gemm")


def has_moe_gemm_decode():
    """Check if MoE decode GEMV kernel is available."""
    if ark.xpu_lib is None:
        return False
    return hasattr(ark.xpu_lib, "moe_gemm_decode")


def has_moe_gemm_prefill_mxfp8_mxfp4():
    """Check if MXFP8 x MXFP4 MoE prefill kernel is available."""
    if ark.xpu_lib is None:
        return False
    return hasattr(ark.xpu_lib, "moe_gemm_prefill_mxfp8_mxfp4")


def has_moe_gemm_prefill_mxfp4_mxfp4():
    """Check if MXFP4 x MXFP4 MoE prefill kernel is available."""
    if ark.xpu_lib is None:
        return False
    return hasattr(ark.xpu_lib, "moe_gemm_prefill_mxfp4_mxfp4")


def has_moe_gemm_prefill_hmt_mxfp4_mxfp4():
    """Check if the FWHT HMT + MXFP4 x MXFP4 MoE prefill path is available."""
    if ark.xpu_lib is None:
        return False
    return (
        getattr(ark.xpu_lib, "sycl_target", None) in CRI_SYCL_TARGETS
        and hasattr(ark.xpu_lib, "mxfp4_hadamard_quant")
        and hasattr(ark.xpu_lib, "moe_gemm_prefill_mxfp4_mxfp4")
    )


@pytest.mark.skipif(not is_xpu_available(), reason="XPU not available")
@pytest.mark.skipif(
    not has_moe_gemm_prefill_mxfp8_mxfp4(),
    reason="MXFP8 x MXFP4 MoE prefill kernel not built (need ARK_SYCL_TLA=ON)",
)
class TestMoEGemmPrefillMXFP8MXFP4:
    """Unit tests for MXFP8 activation x MXFP4 weight MoE prefill."""

    @pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16])
    def test_constant_block_scaled_values(self, fp8_dtype, output_dtype):
        num_experts = 2
        total_tokens = 4
        N = 16
        K = 64

        activations = torch.ones(total_tokens, K, dtype=torch.float16, device="xpu").to(fp8_dtype)
        # 128 -> activation scale 2.0. 126 -> weight scale 0.5. FP4 nibble 0x2 -> 1.0.
        # Each product is therefore 1.0, so every output element must equal K exactly.
        activation_scales = torch.full((total_tokens, K // 32), 128, dtype=torch.uint8, device="xpu")
        weights = torch.full((num_experts, N, K // 2), 0x22, dtype=torch.uint8, device="xpu")
        weight_scales = torch.full((num_experts, N, K // 32), 126, dtype=torch.uint8, device="xpu")
        num_tokens_per_expert = torch.tensor([2, 2], dtype=torch.int32, device="xpu")

        output = ark.moe_gemm_prefill_mxfp8_mxfp4(
            activations,
            activation_scales,
            weights,
            weight_scales,
            num_tokens_per_expert,
            output_dtype=output_dtype,
            group_size=32,
        )

        expected = torch.full((total_tokens, N), float(K), dtype=torch.float32, device="xpu")
        torch.testing.assert_close(output.float(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not is_xpu_available(), reason="XPU not available")
@pytest.mark.skipif(
    not has_moe_gemm_prefill_mxfp4_mxfp4(),
    reason="MXFP4 x MXFP4 MoE prefill kernel not built (need ARK_SYCL_TLA=ON)",
)
class TestMoEGemmPrefillMXFP4MXFP4:
    """Unit tests for MXFP4 activation x MXFP4 weight MoE prefill."""

    @pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16])
    def test_constant_block_scaled_values(self, output_dtype):
        num_experts = 2
        total_tokens = 4
        N = 16
        K = 64

        # 128 -> activation scale 2.0. 126 -> weight scale 0.5. FP4 nibble 0x2 -> 1.0.
        # Each product is therefore 1.0, so every output element must equal K exactly.
        activations = torch.full((total_tokens, K // 2), 0x22, dtype=torch.uint8, device="xpu")
        activation_scales = torch.full((total_tokens, K // 32), 128, dtype=torch.uint8, device="xpu")
        weights = torch.full((num_experts, N, K // 2), 0x22, dtype=torch.uint8, device="xpu")
        weight_scales = torch.full((num_experts, N, K // 32), 126, dtype=torch.uint8, device="xpu")
        num_tokens_per_expert = torch.tensor([2, 2], dtype=torch.int32, device="xpu")

        output = ark.moe_gemm_prefill_mxfp4_mxfp4(
            activations,
            activation_scales,
            weights,
            weight_scales,
            num_tokens_per_expert,
            output_dtype=output_dtype,
            group_size=32,
        )

        expected = torch.full((total_tokens, N), float(K), dtype=torch.float32, device="xpu")
        torch.testing.assert_close(output.float(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not is_xpu_available(), reason="XPU not available")
@pytest.mark.skipif(
    not has_moe_gemm_prefill_hmt_mxfp4_mxfp4(),
    reason="HMT MXFP4 x MXFP4 MoE prefill kernel was not built for CRI",
)
class TestMoEGemmPrefillHMTMXFP4MXFP4:
    """Unit tests for fused HMT + MXFP4 activation x MXFP4 weight MoE prefill."""

    @pytest.mark.parametrize("activation_dtype", [torch.float16, torch.bfloat16])
    def test_constant_hadamard_block_scaled_values(self, activation_dtype):
        num_experts = 2
        total_tokens = 4
        N = 16
        K = 64

        activations = torch.ones(total_tokens, K, dtype=activation_dtype, device="xpu")
        weights = torch.zeros((num_experts, N, K // 2), dtype=torch.uint8, device="xpu")
        weights[:, :, 0] = 0x02
        weights[:, :, 16] = 0x02
        weight_scales = torch.full((num_experts, N, K // 32), 127, dtype=torch.uint8, device="xpu")
        num_tokens_per_expert = torch.tensor([2, 2], dtype=torch.int32, device="xpu")

        output = ark.moe_gemm_prefill_hmt_mxfp4_mxfp4(
            activations,
            weights,
            weight_scales,
            num_tokens_per_expert,
            output_dtype=torch.bfloat16,
            group_size=32,
        )

        expected = torch.full((total_tokens, N), 12.0, dtype=torch.float32, device="xpu")
        torch.testing.assert_close(output.float(), expected, rtol=0, atol=0)

    def test_custom_hadamard_rejected(self):
        from auto_round_kernel.mxfp4_hadamard import get_hadamard_matrix

        num_experts = 2
        total_tokens = 4
        N = 16
        K = 64

        activations = torch.ones(total_tokens, K, dtype=torch.bfloat16, device="xpu")
        weights = torch.zeros((num_experts, N, K // 2), dtype=torch.uint8, device="xpu")
        weight_scales = torch.full((num_experts, N, K // 32), 127, dtype=torch.uint8, device="xpu")
        num_tokens_per_expert = torch.tensor([2, 2], dtype=torch.int32, device="xpu")
        hadamard = get_hadamard_matrix(32, "xpu").clone()
        hadamard[0, 1] = -hadamard[0, 1]

        with pytest.raises(NotImplementedError, match="Sylvester FWHT"):
            ark.moe_gemm_prefill_hmt_mxfp4_mxfp4(
                activations,
                weights,
                weight_scales,
                num_tokens_per_expert,
                hadamard,
                output_dtype=torch.bfloat16,
                group_size=32,
            )


@pytest.mark.skipif(not is_xpu_available(), reason="XPU not available")
@pytest.mark.skipif(
    not has_moe_gemm_decode() or not hasattr(ark.xpu_lib, "moe_gemm_prefill"),
    reason="Quantized MoE kernels unavailable",
)
@pytest.mark.skipif(
    not all(hasattr(getattr(torch, "xpu", None), api_name) for api_name in ("XPUGraph", "graph", "Stream")),
    reason="Required XPU graph APIs unavailable",
)
@pytest.mark.parametrize("phase", ("prefill", "decode"))
@pytest.mark.parametrize("activation_dtype", (torch.float16, torch.bfloat16), ids=("fp16", "bf16"))
@pytest.mark.parametrize("total_tokens", (16, 32, 128, 1024))
def test_int4_graph_replay_updates_inputs_and_routing(phase, activation_dtype, total_tokens):
    """Graph capture must not wait on recorded events or freeze expert routing."""
    activations = torch.ones((total_tokens, 128), dtype=activation_dtype).to("xpu")
    weights = (torch.arange(1, 5, dtype=torch.uint8) * 0x11).reshape(4, 1, 1)
    weights = weights.expand(4, 128, 64).contiguous().to("xpu")
    scales = torch.full((4, 128, 1), 1.0 / 128, dtype=activation_dtype).to("xpu")
    counts = torch.full((4,), total_tokens // 4, dtype=torch.int32).to("xpu")
    operation = getattr(ark, f"moe_gemm_{phase}")

    def apply_gemm(inputs):
        return operation(inputs, weights, counts, scales=scales, weight_bits=4, group_size=128)

    capture_stream = torch.xpu.Stream()
    capture_stream.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(capture_stream):
        for warmup_index in range(3):
            eager_intermediate = apply_gemm(activations)
            eager_output = apply_gemm(eager_intermediate)
    capture_stream.synchronize()
    eager_expected = torch.arange(1, 5, dtype=torch.float32).square().repeat_interleave(total_tokens // 4)
    torch.testing.assert_close(
        eager_output.cpu(), eager_expected.unsqueeze(1).expand(total_tokens, 128).to(activation_dtype)
    )

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=capture_stream):
        captured_intermediate = apply_gemm(activations)
        captured_output = apply_gemm(captured_intermediate)

    cases = (
        (1, [total_tokens // 4] * 4),
        (2, [0, total_tokens // 2, 0, total_tokens // 2]),
        (3, [total_tokens, 0, 0, 0]),
    )
    for input_value, tokens_per_expert in cases:
        host_counts = torch.tensor(tokens_per_expert, dtype=torch.int32)
        activations.copy_(torch.full((total_tokens, 128), input_value, dtype=activation_dtype))
        counts.copy_(host_counts)
        captured_output.copy_(torch.full((total_tokens, 128), float("nan"), dtype=activation_dtype))
        graph.replay()
        torch.xpu.synchronize()
        expert_outputs = torch.arange(1, 5, dtype=torch.float32).square() * input_value
        expected = expert_outputs.repeat_interleave(host_counts).unsqueeze(1).expand(total_tokens, 128)
        torch.testing.assert_close(captured_output.cpu(), expected.to(activation_dtype))


@pytest.mark.skipif(not is_xpu_available(), reason="XPU not available")
@pytest.mark.skipif(not has_moe_gemm_decode(), reason="MoE decode kernel unavailable")
@pytest.mark.skipif(
    not all(hasattr(getattr(torch, "xpu", None), api_name) for api_name in ("XPUGraph", "graph", "Stream")),
    reason="Required XPU graph APIs unavailable",
)
@pytest.mark.parametrize("asym", (False, True), ids=("repack", "activation_sums"))
@pytest.mark.parametrize("scratch_state", ("cold", "warm", "grow"))
def test_int4_decode_graph_scratch_growth(monkeypatch, asym, scratch_state):
    """Only growth of an existing decode scratch slab is rejected during capture."""
    monkeypatch.setenv("ARK_MOE_DECODE_DPAS_S4", "0")
    monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_INT4", "1")
    monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_MIN_TOKENS", "0")
    monkeypatch.setenv("ARK_MOE_DECODE_INT4_REPACK_CACHE", "0")

    dtype = torch.bfloat16
    activations = torch.ones((8, 128), dtype=dtype).to("xpu")
    weights = (torch.arange(1 + int(asym), 5 + int(asym), dtype=torch.uint8) * 0x11).reshape(4, 1, 1)
    weights = weights.expand(4, 128, 64).contiguous().to("xpu")
    scales = torch.full((4, 128, 1), 1.0 / 128, dtype=dtype).to("xpu")
    zeros = torch.ones_like(scales) if asym else None
    counts = torch.full((4,), 2, dtype=torch.int32).to("xpu")
    small_counts = torch.ones((4,), dtype=torch.int32).to("xpu")
    small_weights = weights[:, :64].contiguous()
    small_scales = scales[:, :64].contiguous()

    def apply_gemm(small=False):
        return ark.moe_gemm_decode(
            activations[:4] if small and asym else activations,
            small_weights if small and not asym else weights,
            small_counts if small and asym else counts,
            scales=small_scales if small and not asym else scales,
            zeros=zeros,
            weight_bits=4,
            group_size=128,
            asym=asym,
        )

    warmup_stream = torch.xpu.Stream()
    capture_stream = torch.xpu.Stream()
    warmup_stream.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(warmup_stream):
        for warmup_index in range(3):
            apply_gemm()
    warmup_stream.synchronize()

    capture_stream.wait_stream(torch.xpu.current_stream())
    if scratch_state != "cold":
        with torch.xpu.stream(capture_stream):
            for warmup_index in range(3):
                apply_gemm(small=scratch_state == "grow")
        capture_stream.synchronize()

    graph = torch.xpu.XPUGraph()
    if scratch_state == "grow":
        with (
            pytest.raises(RuntimeError, match="cannot grow device scratch during XPU graph capture"),
            torch.xpu.graph(graph, stream=capture_stream),
        ):
            apply_gemm()
        del graph
        with torch.xpu.stream(capture_stream):
            eager_output = apply_gemm()
        capture_stream.synchronize()
        expected = torch.arange(1, 5, dtype=torch.float32).repeat_interleave(2)
        torch.testing.assert_close(eager_output.cpu(), expected.unsqueeze(1).expand(8, 128).to(dtype))
        graph = torch.xpu.XPUGraph()

    with torch.xpu.graph(graph, stream=capture_stream):
        captured_output = apply_gemm()

    for input_value, host_counts in ((1, [2, 2, 2, 2]), (2, [0, 4, 0, 4])):
        activations.copy_(torch.full((8, 128), input_value, dtype=dtype))
        counts.copy_(torch.tensor(host_counts, dtype=torch.int32))
        graph.replay()
        torch.xpu.synchronize()
        expert_outputs = torch.arange(1, 5, dtype=torch.float32) * input_value
        expected = expert_outputs.repeat_interleave(torch.tensor(host_counts)).unsqueeze(1).expand(8, 128)
        torch.testing.assert_close(captured_output.cpu(), expected.to(dtype))


@pytest.mark.skipif(not is_xpu_available(), reason="XPU not available")
@pytest.mark.skipif(not has_moe_gemm(), reason="MOE GEMM kernel not built (need ARK_SYCL_TLA=ON)")
class TestMoEGemm:
    """Unit tests for MOE GEMM kernel."""

    def test_moe_gemm_fp16_basic(self):
        """Test basic MOE GEMM with FP16."""
        num_experts = 8
        total_tokens = 64
        N = 256  # output features
        K = 128  # input features

        # Create test tensors
        # Note: weights layout is [num_experts, K, N] (Row major)
        activations = torch.randn(total_tokens, K, dtype=torch.float16, device="xpu")
        weights = torch.randn(num_experts, K, N, dtype=torch.float16, device="xpu")

        # Distribute tokens evenly among experts
        tokens_per_expert = [total_tokens // num_experts] * num_experts
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        # Run MOE GEMM
        output = ark.moe_gemm(activations, weights, num_tokens_per_expert)

        # Verify output shape
        assert output.shape == (total_tokens, N), f"Expected shape {(total_tokens, N)}, got {output.shape}"
        assert output.dtype == torch.float16, f"Expected dtype float16, got {output.dtype}"

        # Compute reference output using PyTorch
        # GEMM: [num_tokens, K] @ [K, N] -> [num_tokens, N]
        ref_output = torch.zeros(total_tokens, N, dtype=torch.float16, device="xpu")
        token_offset = 0
        for expert_idx in range(num_experts):
            num_tokens = tokens_per_expert[expert_idx]
            if num_tokens > 0:
                expert_activations = activations[token_offset : token_offset + num_tokens]
                expert_weight = weights[expert_idx]  # [K, N]
                # GEMM: [num_tokens, K] @ [K, N] -> [num_tokens, N]
                ref_output[token_offset : token_offset + num_tokens] = expert_activations @ expert_weight
                token_offset += num_tokens

        # Compare results (allow some tolerance for FP16)
        torch.testing.assert_close(output, ref_output, rtol=1e-2, atol=1e-2)
        print("FP16 MOE GEMM test passed!")

    def test_moe_gemm_uneven_distribution(self):
        """Test MOE GEMM with uneven token distribution."""
        num_experts = 4
        total_tokens = 100
        N = 256
        K = 128

        activations = torch.randn(total_tokens, K, dtype=torch.float16, device="xpu")
        weights = torch.randn(num_experts, K, N, dtype=torch.float16, device="xpu")

        # Uneven distribution: 10, 30, 25, 35 tokens
        tokens_per_expert = [10, 30, 25, 35]
        assert sum(tokens_per_expert) == total_tokens
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        output = ark.moe_gemm(activations, weights, num_tokens_per_expert)

        assert output.shape == (total_tokens, N)

        # Reference computation
        ref_output = torch.zeros(total_tokens, N, dtype=torch.float16, device="xpu")
        token_offset = 0
        for expert_idx in range(num_experts):
            num_tokens = tokens_per_expert[expert_idx]
            if num_tokens > 0:
                expert_activations = activations[token_offset : token_offset + num_tokens]
                expert_weight = weights[expert_idx]  # [K, N]
                ref_output[token_offset : token_offset + num_tokens] = expert_activations @ expert_weight
                token_offset += num_tokens

        torch.testing.assert_close(output, ref_output, rtol=1e-2, atol=1e-2)
        print("Uneven distribution MOE GEMM test passed!")

    def test_moe_gemm_many_experts(self):
        """Test MOE GEMM with many experts (like DeepSeek models)."""
        num_experts = 64  # DeepSeek uses 64 experts
        total_tokens = 128
        N = 256
        K = 128

        activations = torch.randn(total_tokens, K, dtype=torch.float16, device="xpu")
        weights = torch.randn(num_experts, K, N, dtype=torch.float16, device="xpu")

        # Only activate some experts (sparse activation pattern)
        tokens_per_expert = [0] * num_experts
        # Activate 8 experts with 16 tokens each
        active_experts = [0, 8, 16, 24, 32, 40, 48, 56]
        for i, exp_idx in enumerate(active_experts):
            tokens_per_expert[exp_idx] = 16

        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")
        output = ark.moe_gemm(activations, weights, num_tokens_per_expert)

        assert output.shape == (total_tokens, N)
        print(f"Many experts ({num_experts}) MOE GEMM test passed!")

    @pytest.mark.parametrize(
        "N,K",
        [
            (256, 128),
            (512, 256),
            (1024, 512),
            (2048, 1024),
        ],
    )
    def test_moe_gemm_various_sizes(self, N, K):
        """Test MOE GEMM with various matrix sizes."""
        num_experts = 8
        total_tokens = 64

        activations = torch.randn(total_tokens, K, dtype=torch.float16, device="xpu")
        weights = torch.randn(num_experts, K, N, dtype=torch.float16, device="xpu")
        tokens_per_expert = [8] * num_experts
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        output = ark.moe_gemm(activations, weights, num_tokens_per_expert)

        assert output.shape == (total_tokens, N)
        print(f"MOE GEMM test passed for N={N}, K={K}")


# ---------------------------------------------------------------------------
# Decode-path tests (M per expert is typically 1-2, mirrors top-k routing
# after the activations have been gathered/sorted by the upper layer).
# ---------------------------------------------------------------------------


def _pack_int4_sym(w_float, scales, group_size):
    """Quantize a [E, N, K] fp tensor to symmetric int4 packed [E, N, K/2].

    scales is filled in-place with [E, N, K/group_size] values.
    """
    E, N, K = w_float.shape
    G = K // group_size
    w = w_float.reshape(E, N, G, group_size)
    absmax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    s = (absmax / 7.0).squeeze(-1).to(scales.dtype)
    scales.copy_(s)
    q = torch.clamp(torch.round(w / (s.to(w.dtype).unsqueeze(-1))), -8, 7).to(torch.int8)
    q = q.reshape(E, N, K)
    # Pack two nibbles per byte: low nibble at lower K, high nibble at higher K.
    q_low = q[..., 0::2] & 0x0F
    q_high = q[..., 1::2] & 0x0F
    packed = (q_low | (q_high << 4)).to(torch.uint8)
    return packed


def _pack_int4_asym(w_float, scales, zeros, group_size):
    """Quantize to asymmetric int4 (range [0, 15]); returns packed weights."""
    E, N, K = w_float.shape
    G = K // group_size
    w = w_float.reshape(E, N, G, group_size)
    wmin = w.amin(dim=-1, keepdim=True)
    wmax = w.amax(dim=-1, keepdim=True)
    s = ((wmax - wmin) / 15.0).clamp(min=1e-8)
    z = torch.round(-wmin / s).clamp(0, 15)
    scales.copy_(s.squeeze(-1).to(scales.dtype))
    zeros.copy_(z.squeeze(-1).to(zeros.dtype))
    q = torch.clamp(torch.round(w / s + z), 0, 15).to(torch.int32)
    q = q.reshape(E, N, K)
    q_low = q[..., 0::2] & 0x0F
    q_high = q[..., 1::2] & 0x0F
    packed = (q_low | (q_high << 4)).to(torch.uint8)
    return packed


def _dequant_int4_sym(packed, scales, group_size):
    """Inverse of _pack_int4_sym. Returns [E, N, K] in scales.dtype."""
    E, N, K_half = packed.shape
    K = K_half * 2
    low = (packed & 0x0F).to(torch.int8)
    high = ((packed >> 4) & 0x0F).to(torch.int8)
    # Sign extend 4-bit -> 8-bit
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)
    q = torch.empty(E, N, K, dtype=torch.int8, device=packed.device)
    q[..., 0::2] = low
    q[..., 1::2] = high
    q = q.reshape(E, N, K // group_size, group_size).to(scales.dtype)
    return (q * scales.unsqueeze(-1)).reshape(E, N, K)


def _dequant_int4_asym(packed, scales, zeros, group_size):
    E, N, K_half = packed.shape
    K = K_half * 2
    low = (packed & 0x0F).to(torch.int32)
    high = ((packed >> 4) & 0x0F).to(torch.int32)
    q = torch.empty(E, N, K, dtype=torch.int32, device=packed.device)
    q[..., 0::2] = low
    q[..., 1::2] = high
    q = q.reshape(E, N, K // group_size, group_size).to(scales.dtype)
    deq = (q - zeros.to(scales.dtype).unsqueeze(-1)) * scales.unsqueeze(-1)
    return deq.reshape(E, N, K)


# ---------------------------------------------------------------------------
# Int8 / Int2 / FP8 helpers (decode-path).
# ---------------------------------------------------------------------------


def _pack_int8_sym(w_float, scales, group_size):
    """Quantize [E, N, K] fp -> int8 (signed, [-127, 127]); fills scales in place."""
    E, N, K = w_float.shape
    G = K // group_size
    w = w_float.reshape(E, N, G, group_size)
    absmax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    s = (absmax / 127.0).squeeze(-1).to(scales.dtype)
    scales.copy_(s)
    q = torch.clamp(torch.round(w / s.to(w.dtype).unsqueeze(-1)), -127, 127).to(torch.int8)
    # Reinterpret as uint8 with no value change.
    return q.reshape(E, N, K).view(torch.uint8).contiguous()


def _pack_int8_asym(w_float, scales, zeros, group_size):
    """Quantize [E, N, K] fp -> uint8 ([0, 255]); fills scales/zeros in place."""
    E, N, K = w_float.shape
    G = K // group_size
    w = w_float.reshape(E, N, G, group_size)
    wmin = w.amin(dim=-1, keepdim=True)
    wmax = w.amax(dim=-1, keepdim=True)
    s = ((wmax - wmin) / 255.0).clamp(min=1e-8)
    z = torch.round(-wmin / s).clamp(0, 255)
    scales.copy_(s.squeeze(-1).to(scales.dtype))
    zeros.copy_(z.squeeze(-1).to(zeros.dtype))
    q = torch.clamp(torch.round(w / s + z), 0, 255).to(torch.int32)
    return q.reshape(E, N, K).to(torch.uint8).contiguous()


def _dequant_int8_sym(packed_u8, scales, group_size):
    # Reinterpret uint8 bytes as signed int8.
    q = packed_u8.view(torch.int8).to(scales.dtype)
    E, N, K = q.shape
    q = q.reshape(E, N, K // group_size, group_size)
    return (q * scales.unsqueeze(-1)).reshape(E, N, K)


def _dequant_int8_asym(packed_u8, scales, zeros, group_size):
    q = packed_u8.to(torch.int32).to(scales.dtype)
    E, N, K = q.shape
    q = q.reshape(E, N, K // group_size, group_size)
    deq = (q - zeros.to(scales.dtype).unsqueeze(-1)) * scales.unsqueeze(-1)
    return deq.reshape(E, N, K)


def _pack_int2_sym(w_float, scales, group_size):
    """Quantize [E, N, K] fp -> packed int2 (signed [-2, 1]); shape [E, N, K/4].

    Packing: byte = q0 | (q1<<2) | (q2<<4) | (q3<<6), where the j-th 2-bit
    field corresponds to K index 4*i + j.
    """
    E, N, K = w_float.shape
    assert K % 4 == 0, "K must be a multiple of 4 for int2 packing"
    G = K // group_size
    w = w_float.reshape(E, N, G, group_size)
    # Symmetric int2 has signed range [-2, 1] (i.e. clip at 2 and -2 but -2 inclusive).
    absmax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    s = (absmax / 2.0).squeeze(-1).to(scales.dtype)
    scales.copy_(s)
    q = torch.clamp(torch.round(w / s.to(w.dtype).unsqueeze(-1)), -2, 1).to(torch.int32)
    q = q.reshape(E, N, K)
    # Pack 4 values per byte.
    q0 = q[..., 0::4] & 0x3
    q1 = q[..., 1::4] & 0x3
    q2 = q[..., 2::4] & 0x3
    q3 = q[..., 3::4] & 0x3
    packed = (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(torch.uint8)
    return packed


def _pack_int2_asym(w_float, scales, zeros, group_size):
    """Quantize [E, N, K] fp -> packed int2 (unsigned [0, 3]); shape [E, N, K/4]."""
    E, N, K = w_float.shape
    assert K % 4 == 0
    G = K // group_size
    w = w_float.reshape(E, N, G, group_size)
    wmin = w.amin(dim=-1, keepdim=True)
    wmax = w.amax(dim=-1, keepdim=True)
    s = ((wmax - wmin) / 3.0).clamp(min=1e-8)
    z = torch.round(-wmin / s).clamp(0, 3)
    scales.copy_(s.squeeze(-1).to(scales.dtype))
    zeros.copy_(z.squeeze(-1).to(zeros.dtype))
    q = torch.clamp(torch.round(w / s + z), 0, 3).to(torch.int32)
    q = q.reshape(E, N, K)
    q0 = q[..., 0::4] & 0x3
    q1 = q[..., 1::4] & 0x3
    q2 = q[..., 2::4] & 0x3
    q3 = q[..., 3::4] & 0x3
    packed = (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(torch.uint8)
    return packed


def _dequant_int2_sym(packed, scales, group_size):
    E, N, K_q = packed.shape
    K = K_q * 4
    p = packed.to(torch.int32)
    fields = torch.empty(E, N, K, dtype=torch.int32, device=packed.device)
    fields[..., 0::4] = p & 0x3
    fields[..., 1::4] = (p >> 2) & 0x3
    fields[..., 2::4] = (p >> 4) & 0x3
    fields[..., 3::4] = (p >> 6) & 0x3
    # Sign-extend 2-bit (>=2 means negative).
    fields = torch.where(fields >= 2, fields - 4, fields).to(scales.dtype)
    fields = fields.reshape(E, N, K // group_size, group_size)
    return (fields * scales.unsqueeze(-1)).reshape(E, N, K)


def _dequant_int2_asym(packed, scales, zeros, group_size):
    E, N, K_q = packed.shape
    K = K_q * 4
    p = packed.to(torch.int32)
    fields = torch.empty(E, N, K, dtype=torch.int32, device=packed.device)
    fields[..., 0::4] = p & 0x3
    fields[..., 1::4] = (p >> 2) & 0x3
    fields[..., 2::4] = (p >> 4) & 0x3
    fields[..., 3::4] = (p >> 6) & 0x3
    fields = fields.to(scales.dtype)
    fields = fields.reshape(E, N, K // group_size, group_size)
    deq = (fields - zeros.to(scales.dtype).unsqueeze(-1)) * scales.unsqueeze(-1)
    return deq.reshape(E, N, K)


def _pack_fp8(w_float, scales, group_size, fp8_dtype):
    """Quantize [E, N, K] fp -> FP8 (e4m3fn/e5m2) with per-group scale.

    Scales are filled in-place; ``w_float`` is divided by the scale, then cast
    to ``fp8_dtype`` (rounding handled by torch). Returns the FP8 tensor.
    """
    assert fp8_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    E, N, K = w_float.shape
    G = K // group_size
    w = w_float.reshape(E, N, G, group_size)
    absmax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    # Pick fp8 max representable magnitude for the chosen format.
    if fp8_dtype == torch.float8_e4m3fn:
        fp8_max = 448.0
    else:  # e5m2
        fp8_max = 57344.0
    s = (absmax / fp8_max).squeeze(-1).to(scales.dtype)
    scales.copy_(s)
    scaled = (w / s.to(w.dtype).unsqueeze(-1)).reshape(E, N, K)
    # Clamp to fp8 representable range before cast to avoid Inf/NaN.
    scaled = scaled.clamp(-fp8_max, fp8_max)
    return scaled.to(fp8_dtype).contiguous()


def _dequant_fp8(packed_fp8, scales, group_size, out_dtype):
    """Reference dequant: cast fp8 -> out_dtype and multiply per-group scale."""
    E, N, K = packed_fp8.shape
    w = packed_fp8.to(out_dtype).reshape(E, N, K // group_size, group_size)
    return (w * scales.unsqueeze(-1)).reshape(E, N, K)


def _moe_decode_reference(activations, dequant_weights, num_tokens_per_expert):
    """Reference: each token is matmul'd against its routed expert's weights."""
    total_tokens, K = activations.shape
    E, N, _ = dequant_weights.shape
    out = torch.empty(total_tokens, N, dtype=activations.dtype, device=activations.device)
    offset = 0
    for e in range(E):
        n_tokens = int(num_tokens_per_expert[e].item())
        if n_tokens == 0:
            continue
        a = activations[offset : offset + n_tokens]  # [n_tokens, K]
        w = dequant_weights[e]  # [N, K]
        out[offset : offset + n_tokens] = a @ w.T
        offset += n_tokens
    return out


@pytest.mark.skipif(not is_xpu_available(), reason="XPU not available")
@pytest.mark.skipif(not has_moe_gemm_decode(), reason="MoE decode GEMV kernel not built (need ARK_SYCL_TLA=ON)")
class TestMoEGemmDecode:
    """Unit tests for the MoE decode GEMV kernel.

    The activations layout follows the same convention as ``moe_gemm``: the
    upper layer has already gathered/sorted tokens per expert, so the kernel
    only needs ``num_tokens_per_expert`` (no top-k indices).
    """

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_decode_fp_basic(self, dtype):
        num_experts = 4
        # One token per expert with one zero-token expert -> typical top-k=3
        # decode pattern after gather.
        tokens_per_expert = [1, 0, 1, 1]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 128

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        weights = torch.randn(num_experts, N, K, dtype=dtype, device="xpu") * 0.1
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_decode(activations, weights, num_tokens_per_expert, weight_bits=16)

        ref = _moe_decode_reference(activations, weights, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        assert out.dtype == dtype
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("group_size", [32, 128])
    def test_decode_int4_sym(self, dtype, group_size):
        num_experts = 4
        tokens_per_expert = [1, 1, 0, 2]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_int4_sym(w_float, scales, group_size)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_decode(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            weight_bits=4,
            group_size=group_size,
            asym=False,
        )

        dequant = _dequant_int4_sym(packed, scales, group_size).to(dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("group_size", [32, 128])
    @pytest.mark.parametrize("tokens_per_expert", [[1, 0, 1, 1], [1, 1, 1, 1], [2, 0, 0, 1]])
    def test_decode_int4_sym_dpas_matches_scalar(self, monkeypatch, dtype, group_size, tokens_per_expert):
        """int4-sym decode: the S4 DPAS path (ARK_MOE_DECODE_DPAS_S4=1, default)
        must match both the scalar GEMV fallback (ARK_MOE_DECODE_DPAS_S4=0) and
        the dequant->bmm reference within quantization tolerance.

        Shapes satisfy the DPAS per-group shape gate (N%64==0, K%32==0,
        group_size in {32,64,128,256}) and ``ARK_MOE_DECODE_DPAS_S4_MIN_TPE=0``
        disables the tokens-per-expert occupancy gate (these tiny token counts
        would otherwise be routed to the scalar GEMV, which is faster there) so
        the DPAS fast path is actually taken.
        """
        num_experts = 4
        total_tokens = sum(tokens_per_expert)
        N, K = 320, 256  # N%64==0, K%32==0

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_int4_sym(w_float, scales, group_size)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        dequant = _dequant_int4_sym(packed, scales, group_size).to(dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)

        def _run():
            return ark.moe_gemm_decode(
                activations,
                packed,
                num_tokens_per_expert,
                scales=scales,
                weight_bits=4,
                group_size=group_size,
                asym=False,
            )

        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_S4", "1")
        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_S4_MIN_TPE", "0")
        monkeypatch.setenv("ARK_MOE_DECODE_S4_DPAS_M8", "1")
        out_dpas = _run()

        # A/B escape: deferring to the prefill A_avg_M bucket ladder must be
        # numerically identical (only the DPAS tile shape differs).
        monkeypatch.setenv("ARK_MOE_DECODE_S4_DPAS_M8", "0")
        out_dpas_ladder = _run()
        monkeypatch.setenv("ARK_MOE_DECODE_S4_DPAS_M8", "1")

        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_S4", "0")
        out_scalar = _run()

        assert out_dpas.shape == (total_tokens, N)
        assert out_scalar.shape == (total_tokens, N)
        # Both kernels approximate the same dequant reference.
        torch.testing.assert_close(out_dpas, ref, rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(out_scalar, ref, rtol=5e-2, atol=5e-2)
        # And they must agree with each other within the same tolerance.
        torch.testing.assert_close(out_dpas, out_scalar, rtol=5e-2, atol=5e-2)
        # The m_8-pinned decode dispatch and the prefill bucket ladder are the
        # same DPAS math on decode-sized batches.
        torch.testing.assert_close(out_dpas, out_dpas_ladder, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_decode_int4_asym(self, dtype):
        num_experts = 4
        group_size = 128
        tokens_per_expert = [0, 1, 2, 1]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        zeros = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_int4_asym(w_float, scales, zeros, group_size)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_decode(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            zeros=zeros,
            weight_bits=4,
            group_size=group_size,
            asym=True,
        )

        dequant = _dequant_int4_asym(packed, scales, zeros, group_size).to(dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("asym", [False, True])
    @pytest.mark.parametrize("group_size", [32, 128])
    def test_decode_int4_coalesced_matches_scalar(self, monkeypatch, dtype, asym, group_size):
        """int4 scalar-GEMV fallback: the coalesced-load variant
        (ARK_MOE_DECODE_COALESCE_INT4=1, default) must match both the legacy
        per-lane-strided kernel (ARK_MOE_DECODE_COALESCE_INT4=0) and the
        dequant->bmm reference within quantization tolerance.

        The S4 DPAS fast path is disabled so both runs exercise the scalar
        fallback (this is the only path the coalesce flag affects), and the
        coalesce amortization gate is disabled so the coalesced kernel really
        runs at this (tiny) token count instead of silently falling back to the
        per-lane-strided one. Shapes use N%16==0 so the N-tiled repack is exact.
        """
        num_experts = 4
        tokens_per_expert = [1, 0, 2, 1]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        if asym:
            zeros = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
            packed = _pack_int4_asym(w_float, scales, zeros, group_size)
            dequant = _dequant_int4_asym(packed, scales, zeros, group_size).to(dtype)
        else:
            zeros = None
            packed = _pack_int4_sym(w_float, scales, group_size)
            dequant = _dequant_int4_sym(packed, scales, group_size).to(dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)

        def _run():
            return ark.moe_gemm_decode(
                activations,
                packed,
                num_tokens_per_expert,
                scales=scales,
                zeros=zeros,
                weight_bits=4,
                group_size=group_size,
                asym=asym,
            )

        # Force the scalar-GEMV fallback so the coalesce flag actually applies,
        # and disable the tokens-per-expert amortization gate so the coalesced
        # kernel is reached at this token count.
        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_S4", "0")
        monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_MIN_TOKENS", "0")

        monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_INT4", "1")
        out_coalesced = _run()

        monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_INT4", "0")
        out_scalar = _run()

        assert out_coalesced.shape == (total_tokens, N)
        assert out_scalar.shape == (total_tokens, N)
        torch.testing.assert_close(out_coalesced, ref, rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(out_scalar, ref, rtol=5e-2, atol=5e-2)
        # The two kernels are numerically identical (same dequant math, only
        # the weight memory layout differs), so require a tight match.
        torch.testing.assert_close(out_coalesced, out_scalar, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("asym", [False, True])
    def test_decode_int4_coalesced_token_blocking(self, monkeypatch, dtype, asym):
        """The coalesced int4 fallback blocks up to TOKEN_BLOCK consecutive
        tokens per work-item, reusing each loaded weight byte across tokens
        routed to the same expert. This must stay bit-identical to the legacy
        per-lane-strided kernel regardless of routing, so exercise:
          - a run of many tokens on one expert (full + short trailing block),
          - blocks that straddle an expert boundary (mixed experts per block),
          - an expert with zero tokens.
        Shapes keep N%16==0 so the N-tiled repack is exact.
        """
        num_experts = 4
        # 7 tokens on expert 0, none on expert 1, 5 on expert 2, 3 on expert 3.
        # With TOKEN_BLOCK=4 this yields full blocks, short trailing blocks and
        # at least one block straddling the 0->2 and 2->3 expert boundaries.
        tokens_per_expert = [7, 0, 5, 3]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 128
        group_size = 32

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        if asym:
            zeros = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
            packed = _pack_int4_asym(w_float, scales, zeros, group_size)
            dequant = _dequant_int4_asym(packed, scales, zeros, group_size).to(dtype)
        else:
            zeros = None
            packed = _pack_int4_sym(w_float, scales, group_size)
            dequant = _dequant_int4_sym(packed, scales, group_size).to(dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)

        def _run():
            return ark.moe_gemm_decode(
                activations,
                packed,
                num_tokens_per_expert,
                scales=scales,
                zeros=zeros,
                weight_bits=4,
                group_size=group_size,
                asym=asym,
            )

        # Force the scalar-GEMV fallback so the coalesce/token-blocking path
        # runs, and disable the amortization gate so the coalesced kernel is
        # reached at this token count.
        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_S4", "0")
        monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_MIN_TOKENS", "0")

        monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_INT4", "1")
        out_blocked = _run()

        monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_INT4", "0")
        out_scalar = _run()

        assert out_blocked.shape == (total_tokens, N)
        torch.testing.assert_close(out_blocked, ref, rtol=5e-2, atol=5e-2)
        # Token blocking only changes weight reuse, not the dequant math, so the
        # blocked and legacy kernels must match tightly for every routing shape.
        torch.testing.assert_close(out_blocked, out_scalar, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("asym", [False, True])
    @pytest.mark.parametrize("group_size", [4, 12])
    def test_decode_int4_coalesced_unaligned_group_size(self, monkeypatch, dtype, asym, group_size):
        """The coalesced int4 kernel loads four packed bytes per lane out of a
        ``[E, N/16, ceil(K/8), 16, 4]`` layout. Group sizes that are a multiple
        of 8 start every K-group on a 4-byte chunk boundary, so the vectorized
        stage covers the whole group; other even group sizes need the scalar
        prologue/epilogue around it.

        ``group_size=4`` leaves every odd group misaligned with no room for a
        vector step at all, and ``group_size=12`` mixes a misaligned prologue
        with a vector step, so between them both non-vector paths are covered.
        """
        num_experts = 3
        tokens_per_expert = [2, 0, 3]
        total_tokens = sum(tokens_per_expert)
        N, K = 32, 48

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        if asym:
            zeros = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
            packed = _pack_int4_asym(w_float, scales, zeros, group_size)
            dequant = _dequant_int4_asym(packed, scales, zeros, group_size).to(dtype)
        else:
            zeros = None
            packed = _pack_int4_sym(w_float, scales, group_size)
            dequant = _dequant_int4_sym(packed, scales, group_size).to(dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)

        def _run():
            return ark.moe_gemm_decode(
                activations,
                packed,
                num_tokens_per_expert,
                scales=scales,
                zeros=zeros,
                weight_bits=4,
                group_size=group_size,
                asym=asym,
            )

        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_S4", "0")
        monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_MIN_TOKENS", "0")

        monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_INT4", "1")
        out_coalesced = _run()

        monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_INT4", "0")
        out_scalar = _run()

        assert out_coalesced.shape == (total_tokens, N)
        torch.testing.assert_close(out_coalesced, ref, rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(out_coalesced, out_scalar, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("asym", [False, True])
    def test_decode_int4_scratch_reuse(self, monkeypatch, dtype, asym):
        """Reuse global scratch, grow it, then return to a smaller shape.

        Both repack and asymmetric activation-sum buffers persist without
        manual creation or release. In-place weight updates must be honoured
        even though their address and shape have not changed.
        """
        num_experts = 3
        group_size = 32
        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_S4", "0")
        monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_INT4", "1")
        monkeypatch.setenv("ARK_MOE_DECODE_COALESCE_MIN_TOKENS", "0")

        for N, K, tokens_per_expert in (
            (64, 128, [4, 0, 5]),
            (128, 256, [7, 0, 13]),
            (64, 128, [4, 0, 5]),
        ):
            total_tokens = sum(tokens_per_expert)
            activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
            num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")
            w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
            scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
            if asym:
                zeros = torch.empty_like(scales)
                packed = _pack_int4_asym(w_float, scales, zeros, group_size)
            else:
                zeros = None
                packed = _pack_int4_sym(w_float, scales, group_size)

            # Reuse twice, then change the weight contents at the same address.
            for iteration in range(3):
                if iteration == 2:
                    packed.bitwise_xor_(0x11)
                if asym:
                    dequant = _dequant_int4_asym(packed, scales, zeros, group_size).to(dtype)
                else:
                    dequant = _dequant_int4_sym(packed, scales, group_size).to(dtype)
                ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
                out = ark.moe_gemm_decode(
                    activations,
                    packed,
                    num_tokens_per_expert,
                    scales=scales,
                    zeros=zeros,
                    weight_bits=4,
                    group_size=group_size,
                    asym=asym,
                )
                torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)

    def test_decode_validation_errors(self):
        """Sanity-check that Python-side validation catches misuse."""
        num_experts = 2
        activations = torch.randn(2, 128, dtype=torch.float16, device="xpu")
        num_tokens_per_expert = torch.tensor([1, 1], dtype=torch.int32, device="xpu")

        # N must be a multiple of 16
        bad_weights = torch.randn(num_experts, 17, 128, dtype=torch.float16, device="xpu")
        with pytest.raises(ValueError):
            ark.moe_gemm_decode(activations, bad_weights, num_tokens_per_expert, weight_bits=16)

        # weight_bits=4 requires uint8 packed weights
        bad_packed = torch.randn(num_experts, 64, 64, dtype=torch.float16, device="xpu")
        scales = torch.empty(num_experts, 64, 1, dtype=torch.float16, device="xpu")
        with pytest.raises(ValueError):
            ark.moe_gemm_decode(
                activations, bad_packed, num_tokens_per_expert, scales=scales, weight_bits=4, group_size=128
            )

        # asym=True without zeros must error
        packed = torch.zeros(num_experts, 64, 64, dtype=torch.uint8, device="xpu")
        with pytest.raises(ValueError):
            ark.moe_gemm_decode(
                activations,
                packed,
                num_tokens_per_expert,
                scales=scales,
                weight_bits=4,
                group_size=128,
                asym=True,
            )

        # FP8 + asym is rejected
        fp8_w = torch.zeros(num_experts, 64, 128, dtype=torch.float8_e4m3fn, device="xpu")
        zeros = torch.empty(num_experts, 64, 1, dtype=torch.float16, device="xpu")
        with pytest.raises(ValueError):
            ark.moe_gemm_decode(
                activations,
                fp8_w,
                num_tokens_per_expert,
                scales=scales,
                zeros=zeros,
                group_size=128,
                asym=True,
            )

    def test_routing_sum_validation_is_opt_in(self, monkeypatch):
        """A mismatched routing table is only rejected when asked for.

        Summing ``num_tokens_per_expert`` means pulling a device tensor back to
        the host, which stalls the whole queue -- far too expensive to pay once
        per generated token. The check is therefore opt-in via
        ``ARK_MOE_VALIDATE_ROUTING``; otherwise the sum being
        ``activations.shape[0]`` is a caller contract.
        """
        activations = torch.randn(2, 128, dtype=torch.float16, device="xpu")
        weights = torch.randn(2, 32, 128, dtype=torch.float16, device="xpu")
        # Sums to 3, not to activations.shape[0] == 2.
        bad_ntpe = torch.tensor([2, 1], dtype=torch.int32, device="xpu")

        monkeypatch.setenv("ARK_MOE_VALIDATE_ROUTING", "1")
        assert ark.moe_routing_validation_enabled() is True
        with pytest.raises(ValueError, match="num_tokens_per_expert"):
            ark.moe_gemm_decode(activations, weights, bad_ntpe, weight_bits=16)

        monkeypatch.delenv("ARK_MOE_VALIDATE_ROUTING", raising=False)
        assert ark.moe_routing_validation_enabled() is False
        monkeypatch.setenv("ARK_MOE_VALIDATE_ROUTING", "0")
        assert ark.moe_routing_validation_enabled() is False

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("group_size", [32, 128])
    def test_decode_int8_sym(self, dtype, group_size):
        num_experts = 4
        tokens_per_expert = [1, 1, 0, 2]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_int8_sym(w_float, scales, group_size)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_decode(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            weight_bits=8,
            group_size=group_size,
            asym=False,
        )

        dequant = _dequant_int8_sym(packed, scales, group_size).to(dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_decode_int8_asym(self, dtype):
        num_experts = 4
        group_size = 128
        tokens_per_expert = [0, 1, 2, 1]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        zeros = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_int8_asym(w_float, scales, zeros, group_size)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_decode(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            zeros=zeros,
            weight_bits=8,
            group_size=group_size,
            asym=True,
        )

        dequant = _dequant_int8_asym(packed, scales, zeros, group_size).to(dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("group_size", [32, 128])
    def test_decode_int2_sym(self, dtype, group_size):
        num_experts = 4
        tokens_per_expert = [1, 1, 0, 2]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_int2_sym(w_float, scales, group_size)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_decode(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            weight_bits=2,
            group_size=group_size,
            asym=False,
        )

        dequant = _dequant_int2_sym(packed, scales, group_size).to(dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        # Int2 has much higher quant error; relax tolerance vs int4.
        torch.testing.assert_close(out, ref, rtol=1e-1, atol=1e-1)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_decode_int2_asym(self, dtype):
        num_experts = 4
        group_size = 128
        tokens_per_expert = [0, 1, 2, 1]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        zeros = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_int2_asym(w_float, scales, zeros, group_size)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_decode(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            zeros=zeros,
            weight_bits=2,
            group_size=group_size,
            asym=True,
        )

        dequant = _dequant_int2_asym(packed, scales, zeros, group_size).to(dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        torch.testing.assert_close(out, ref, rtol=1e-1, atol=1e-1)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("group_size", [32, 128])
    def test_decode_fp8(self, dtype, fp8_dtype, group_size):
        num_experts = 4
        tokens_per_expert = [1, 0, 2, 1]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_fp8(w_float, scales, group_size, fp8_dtype)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_decode(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            group_size=group_size,
            asym=False,
        )

        dequant = _dequant_fp8(packed, scales, group_size, dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        # E5M2 has only 2 mantissa bits -> coarser; relax tolerance for both.
        rtol = 1e-1 if fp8_dtype == torch.float8_e5m2 else 5e-2
        atol = 1e-1 if fp8_dtype == torch.float8_e5m2 else 5e-2
        torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("group_size", [32, 128])
    def test_decode_fp8_modes_match(self, monkeypatch, dtype, fp8_dtype, group_size):
        """FP8 decode: the word-native decoder (``ARK_FP8_DECODE_MODE=word``,
        the default) must be numerically identical to the LUT and inline-bits
        decoders.

        ``word`` converts each FP8 byte to an fp16 bit pattern with a pure
        bit-field move and folds E4M3's residual ``2**-8`` into the per-K-group
        scale (an exact power of two), so on the finite encodings a real
        checkpoint contains all three modes decode to exactly the same value.
        Only the fp32 accumulation order differs (``word`` uses two partial
        accumulators), hence ``bitwise=False`` and a tight -- not exact --
        tolerance.
        """
        num_experts = 4
        tokens_per_expert = [1, 0, 2, 1]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_fp8(w_float, scales, group_size, fp8_dtype)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        def _run():
            return ark.moe_gemm_decode(
                activations,
                packed,
                num_tokens_per_expert,
                scales=scales,
                group_size=group_size,
                asym=False,
            )

        # Keep every mode on the scalar GEMV so this compares decoders only.
        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_FP8", "0")
        monkeypatch.delenv("ARK_FP8_DECODE_USE_LUT", raising=False)

        monkeypatch.setenv("ARK_FP8_DECODE_MODE", "word")
        out_word = _run()
        monkeypatch.setenv("ARK_FP8_DECODE_MODE", "lut")
        out_lut = _run()
        monkeypatch.setenv("ARK_FP8_DECODE_MODE", "bits")
        out_bits = _run()

        assert out_word.shape == (total_tokens, N)
        torch.testing.assert_close(out_word, out_lut, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(out_word, out_bits, rtol=1e-3, atol=1e-3)

        # Every mode must still track the dequant reference.
        dequant = _dequant_fp8(packed, scales, group_size, dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        rtol = 1e-1 if fp8_dtype == torch.float8_e5m2 else 5e-2
        atol = 1e-1 if fp8_dtype == torch.float8_e5m2 else 5e-2
        torch.testing.assert_close(out_word, ref, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("group_size", [32, 128])
    def test_decode_fp8_dpas_matches_scalar(self, monkeypatch, dtype, fp8_dtype, group_size):
        """FP8 decode: the per-group DPAS path (``ARK_MOE_DECODE_DPAS_FP8=1``,
        the default) must match both the scalar GEMV fallback
        (``ARK_MOE_DECODE_DPAS_FP8=0``) and the dequant->bmm reference.

        Shapes satisfy the DPAS per-group shape gate (N%64==0, K%32==0,
        group_size in {32,64,128,256}) and ``ARK_MOE_DECODE_DPAS_FP8_MIN_TPE=0``
        disables the tokens-per-expert occupancy gate (these tiny token counts
        would otherwise be routed to the scalar GEMV, which is faster there) so
        the DPAS fast path is actually taken.
        """
        num_experts = 4
        tokens_per_expert = [1, 0, 2, 1]
        total_tokens = sum(tokens_per_expert)
        N, K = 320, 256  # N%64==0, K%32==0

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_fp8(w_float, scales, group_size, fp8_dtype)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        def _run():
            return ark.moe_gemm_decode(
                activations,
                packed,
                num_tokens_per_expert,
                scales=scales,
                group_size=group_size,
                asym=False,
            )

        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_FP8", "1")
        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_FP8_MIN_TPE", "0")
        out_dpas = _run()

        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_FP8", "0")
        out_scalar = _run()

        dequant = _dequant_fp8(packed, scales, group_size, dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        rtol = 1e-1 if fp8_dtype == torch.float8_e5m2 else 5e-2
        atol = 1e-1 if fp8_dtype == torch.float8_e5m2 else 5e-2

        assert out_dpas.shape == (total_tokens, N)
        assert out_scalar.shape == (total_tokens, N)
        torch.testing.assert_close(out_dpas, ref, rtol=rtol, atol=atol)
        torch.testing.assert_close(out_scalar, ref, rtol=rtol, atol=atol)
        torch.testing.assert_close(out_dpas, out_scalar, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("group_size", [32, 128])
    def test_decode_fp8_ksplit_matches_strided(self, monkeypatch, dtype, fp8_dtype, group_size):
        """FP8 decode: the K-split GEMV (``ARK_MOE_DECODE_FP8_KSPLIT=1``, the
        default) must match the legacy per-work-item GEMV
        (``ARK_MOE_DECODE_FP8_KSPLIT=0``) and the dequant reference.

        The two kernels compute the same dot products with a different lane
        mapping: the legacy one gives a whole K row to one work-item, the
        K-split one gives one output element to a whole sub-group and splits K
        across its 16 lanes, then reduces. Only the fp32 summation order
        differs, so the two outputs are compared at the same tight tolerance
        used by ``test_decode_fp8_modes_match``.

        K is deliberately larger than one sub-group step (16 lanes x 16
        elements = 256) so the kernel's unrolled main loop *and* its remainder
        loop are both exercised; ``group_size`` covers a group narrower and a
        group wider than a lane's 16-element chunk.
        """
        num_experts = 4
        tokens_per_expert = [1, 0, 2, 1]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 640  # K = 2*256 + 128 -> main loop plus a partial step

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_fp8(w_float, scales, group_size, fp8_dtype)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        def _run():
            return ark.moe_gemm_decode(
                activations,
                packed,
                num_tokens_per_expert,
                scales=scales,
                group_size=group_size,
                asym=False,
            )

        # Compare the two scalar-GEMV lane mappings only: keep DPAS off.
        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_FP8", "0")

        monkeypatch.setenv("ARK_MOE_DECODE_FP8_KSPLIT", "1")
        out_ksplit = _run()
        monkeypatch.setenv("ARK_MOE_DECODE_FP8_KSPLIT", "0")
        out_strided = _run()

        dequant = _dequant_fp8(packed, scales, group_size, dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        rtol = 1e-1 if fp8_dtype == torch.float8_e5m2 else 5e-2
        atol = 1e-1 if fp8_dtype == torch.float8_e5m2 else 5e-2

        assert out_ksplit.shape == (total_tokens, N)
        torch.testing.assert_close(out_ksplit, out_strided, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(out_ksplit, ref, rtol=rtol, atol=atol)
        torch.testing.assert_close(out_strided, ref, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("group_size", [48, 96])
    def test_decode_fp8_ksplit_non_pow2_group_falls_back(self, monkeypatch, dtype, group_size):
        """FP8 decode: a non-power-of-two ``group_size`` must still be correct.

        The K-split GEMV indexes the scale array with a shift, which is only
        valid when ``group_size`` is a power of two of at least 16 (a lane's
        16-element chunk must sit inside one K-group). Other group sizes take
        the legacy GEMV; this pins that fallback so a future gate change cannot
        silently start feeding them to the shift-indexed kernel.

        ``group_size`` stays a multiple of 16 because the shared vectorized
        inner loop reads 16-element blocks from the start of every K-group.
        """
        num_experts = 4
        tokens_per_expert = [1, 0, 2, 1]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 480  # divisible by both 48 and 96

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_fp8(w_float, scales, group_size, torch.float8_e4m3fn)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_FP8", "0")
        monkeypatch.setenv("ARK_MOE_DECODE_FP8_KSPLIT", "1")
        out = ark.moe_gemm_decode(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            group_size=group_size,
            asym=False,
        )

        dequant = _dequant_fp8(packed, scales, group_size, dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("group_size", [32, 128])
    def test_decode_fp8_ksplit_ncols_match(self, monkeypatch, dtype, group_size):
        """FP8 decode: every N-blocking factor must produce the same result.

        ``ARK_MOE_DECODE_FP8_KSPLIT_NCOLS`` sets how many consecutive output
        columns one sub-group owns. The factor only changes which columns share
        an activation load -- the per-output arithmetic (lane -> K chunk
        mapping, per-chunk scale fold, final ``reduce_over_group``) is
        unchanged -- so all factors must agree with each other to within
        fp-contraction noise, and with the dequant reference.

        The N chosen here (256) is divisible by ``16 * 4``, so no factor is
        silently reduced by the host-side tiling fallback, and K is not a
        multiple of the 256-element sub-group step so the remainder loop is
        exercised for every factor.
        """
        num_experts = 4
        tokens_per_expert = [1, 0, 2, 1]
        total_tokens = sum(tokens_per_expert)
        N, K = 256, 640  # 256 % (16*4) == 0; K = 2*256 + 128

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_fp8(w_float, scales, group_size, torch.float8_e4m3fn)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        monkeypatch.setenv("ARK_MOE_DECODE_DPAS_FP8", "0")
        monkeypatch.setenv("ARK_MOE_DECODE_FP8_KSPLIT", "1")

        outs = {}
        for ncols in (1, 2, 4):
            monkeypatch.setenv("ARK_MOE_DECODE_FP8_KSPLIT_NCOLS", str(ncols))
            outs[ncols] = ark.moe_gemm_decode(
                activations,
                packed,
                num_tokens_per_expert,
                scales=scales,
                group_size=group_size,
                asym=False,
            )

        dequant = _dequant_fp8(packed, scales, group_size, dtype)
        ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
        # One ulp of the output dtype at these magnitudes; any indexing bug
        # (wrong column, dropped or double-counted K chunk) is orders of
        # magnitude larger than this.
        tight = 1e-3 if dtype == torch.float16 else 8e-3
        for ncols, out in outs.items():
            assert out.shape == (total_tokens, N), f"ncols={ncols}"
            torch.testing.assert_close(out, outs[1], rtol=tight, atol=tight, msg=f"ncols={ncols} != ncols=1")
            torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16])
    def test_decode_fp8_ksplit_ncols_falls_back_on_untileable_n(self, monkeypatch, dtype):
        """FP8 decode: an N that a blocking factor cannot tile must still work.

        A work-group covers ``16 * NCOLS`` columns, so ``N = 48`` only tiles
        with ``NCOLS == 1`` and ``N = 160`` only with ``NCOLS <= 2``. The host
        selector must shrink the requested factor instead of launching a grid
        that walks past the last column.
        """
        num_experts = 3
        tokens_per_expert = [2, 0, 1]
        total_tokens = sum(tokens_per_expert)
        group_size = 32
        for N in (48, 160):
            K = 512
            activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
            w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
            scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
            packed = _pack_fp8(w_float, scales, group_size, torch.float8_e4m3fn)
            num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

            monkeypatch.setenv("ARK_MOE_DECODE_DPAS_FP8", "0")
            monkeypatch.setenv("ARK_MOE_DECODE_FP8_KSPLIT", "1")
            monkeypatch.setenv("ARK_MOE_DECODE_FP8_KSPLIT_NCOLS", "4")
            out = ark.moe_gemm_decode(
                activations,
                packed,
                num_tokens_per_expert,
                scales=scales,
                group_size=group_size,
                asym=False,
            )

            dequant = _dequant_fp8(packed, scales, group_size, dtype)
            ref = _moe_decode_reference(activations, dequant, num_tokens_per_expert)
            assert out.shape == (total_tokens, N), f"N={N}"
            torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def has_moe_gemm_prefill():
    """Check if the quantized MoE prefill GEMM kernel is available."""
    if ark.xpu_lib is None:
        return False
    return hasattr(ark.xpu_lib, "moe_gemm_prefill")


@pytest.mark.skipif(not is_xpu_available(), reason="XPU not available")
@pytest.mark.skipif(not has_moe_gemm_prefill(), reason="MoE prefill GEMM kernel not built (need ARK_SYCL_TLA=ON)")
class TestMoEGemmPrefill:
    """Parity tests for the quantized MoE prefill kernel.

    The prefill kernel accepts the same quantized weight encodings as
    ``moe_gemm_decode`` (decode-style ``[E, N, K_packed]``); these tests check
    that ``moe_gemm_prefill(q_weights)`` matches ``moe_gemm`` evaluated on the
    same dequantized weights, for multi-token-per-expert workloads typical of
    the prefill phase.
    """

    @staticmethod
    def _run_prefill_reference(activations, weights_NK, num_tokens_per_expert):
        """Reference: per-expert ``A @ W.T`` over ``[E, N, K]`` weights."""
        total_tokens, _ = activations.shape
        E, N, _ = weights_NK.shape
        out = torch.empty(total_tokens, N, dtype=activations.dtype, device=activations.device)
        offset = 0
        for e in range(E):
            n_tokens = int(num_tokens_per_expert[e].item())
            if n_tokens == 0:
                continue
            a = activations[offset : offset + n_tokens]  # [n_tokens, K]
            out[offset : offset + n_tokens] = a @ weights_NK[e].T
            offset += n_tokens
        return out

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_prefill_fp_basic(self, dtype):
        # Many tokens per expert (prefill regime).
        num_experts = 4
        tokens_per_expert = [16, 4, 0, 12]
        total_tokens = sum(tokens_per_expert)
        N, K = 128, 128

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        weights_NK = torch.randn(num_experts, N, K, dtype=dtype, device="xpu") * 0.1
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_prefill(activations, weights_NK, num_tokens_per_expert, weight_bits=16)

        ref = self._run_prefill_reference(activations, weights_NK, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        assert out.dtype == dtype
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("group_size", [32, 128])
    def test_prefill_int4_sym(self, dtype, group_size):
        num_experts = 4
        tokens_per_expert = [8, 8, 0, 16]
        total_tokens = sum(tokens_per_expert)
        N, K = 128, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_int4_sym(w_float, scales, group_size)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_prefill(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            weight_bits=4,
            group_size=group_size,
            asym=False,
        )

        dequant = _dequant_int4_sym(packed, scales, group_size).to(dtype)
        ref = self._run_prefill_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_prefill_int4_asym(self, dtype):
        num_experts = 4
        group_size = 128
        tokens_per_expert = [4, 8, 12, 8]
        total_tokens = sum(tokens_per_expert)
        N, K = 128, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        zeros = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_int4_asym(w_float, scales, zeros, group_size)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_prefill(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            zeros=zeros,
            weight_bits=4,
            group_size=group_size,
            asym=True,
        )

        dequant = _dequant_int4_asym(packed, scales, zeros, group_size).to(dtype)
        ref = self._run_prefill_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("asym", [False, True])
    def test_prefill_int8(self, dtype, asym):
        num_experts = 4
        group_size = 128
        tokens_per_expert = [8, 8, 16, 0]
        total_tokens = sum(tokens_per_expert)
        N, K = 128, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        if asym:
            zeros = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
            packed = _pack_int8_asym(w_float, scales, zeros, group_size)
            dequant = _dequant_int8_asym(packed, scales, zeros, group_size).to(dtype)
        else:
            zeros = None
            packed = _pack_int8_sym(w_float, scales, group_size)
            dequant = _dequant_int8_sym(packed, scales, group_size).to(dtype)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_prefill(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            zeros=zeros,
            weight_bits=8,
            group_size=group_size,
            asym=asym,
        )

        ref = self._run_prefill_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("asym", [False, True])
    def test_prefill_int2(self, dtype, asym):
        num_experts = 4
        group_size = 128
        tokens_per_expert = [4, 8, 4, 16]
        total_tokens = sum(tokens_per_expert)
        N, K = 128, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        if asym:
            zeros = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
            packed = _pack_int2_asym(w_float, scales, zeros, group_size)
            dequant = _dequant_int2_asym(packed, scales, zeros, group_size).to(dtype)
        else:
            zeros = None
            packed = _pack_int2_sym(w_float, scales, group_size)
            dequant = _dequant_int2_sym(packed, scales, group_size).to(dtype)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_prefill(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            zeros=zeros,
            weight_bits=2,
            group_size=group_size,
            asym=asym,
        )

        ref = self._run_prefill_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        # Int2 quantization noise is high; relax tolerances.
        torch.testing.assert_close(out, ref, rtol=1e-1, atol=1e-1)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    def test_prefill_fp8(self, dtype, fp8_dtype):
        num_experts = 4
        group_size = 128
        tokens_per_expert = [8, 0, 12, 4]
        total_tokens = sum(tokens_per_expert)
        N, K = 128, 256

        activations = torch.randn(total_tokens, K, dtype=dtype, device="xpu")
        w_float = (torch.randn(num_experts, N, K, dtype=torch.float32, device="xpu") * 0.1).to(dtype)
        scales = torch.empty(num_experts, N, K // group_size, dtype=dtype, device="xpu")
        packed = _pack_fp8(w_float, scales, group_size, fp8_dtype)
        num_tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int32, device="xpu")

        out = ark.moe_gemm_prefill(
            activations,
            packed,
            num_tokens_per_expert,
            scales=scales,
            group_size=group_size,
            asym=False,
        )

        dequant = _dequant_fp8(packed, scales, group_size, dtype)
        ref = self._run_prefill_reference(activations, dequant, num_tokens_per_expert)
        assert out.shape == (total_tokens, N)
        torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)
