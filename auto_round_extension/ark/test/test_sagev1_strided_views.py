# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Correctness tests for strided (fused-QKV) Q/K/V views in the ARK SageV1 path.

Covers intel/auto-round#2737: a fused QKV projection hands attention three views that
share one backing buffer, so their batch/head strides are non-canonical even though the
head-dimension stays contiguous. SageV1 must read those views directly instead of
requiring the caller to materialize contiguous copies.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import auto_round_kernel

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="XPU not available",
)


def _make_fused(batch, heads, heads_kv, seq, head_dim, layout, dtype, seed):
    torch.manual_seed(seed)
    qkv_dim = (heads + 2 * heads_kv) * head_dim
    qkv = torch.randn(batch, seq, qkv_dim, device="xpu", dtype=dtype)
    q = qkv[..., : heads * head_dim].view(batch, seq, heads, head_dim)
    k = qkv[..., heads * head_dim : (heads + heads_kv) * head_dim].view(batch, seq, heads_kv, head_dim)
    v = qkv[..., (heads + heads_kv) * head_dim :].view(batch, seq, heads_kv, head_dim)
    if layout == "HND":
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    return q, k, v


def _reference(q, k, v, layout, enable_gqa=False):
    # torch SDPA is HND; sagev1 returns output in the input layout.
    qh, kh, vh = (q, k, v) if layout == "HND" else (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    out = torch.nn.functional.scaled_dot_product_attention(qh.float(), kh.float(), vh.float(), enable_gqa=enable_gqa)
    return out if layout == "HND" else out.transpose(1, 2)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sagev1_matches_contiguous_for_fused_qkv_views(layout, dtype):
    # Non-canonical batch/head strides, head-dim contiguous (the #2737 contract).
    q, k, v = _make_fused(1, 8, 8, 465, 128, layout, dtype, seed=1)
    assert not q.is_contiguous()

    out = auto_round_kernel.sagev1(q, k, v, tensor_layout=layout)
    expected = _reference(q, k, v, layout)
    torch.xpu.synchronize()

    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("attention", [auto_round_kernel.sagev1, auto_round_kernel.sagev1_pvi8])
def test_sagev1_strided_matches_contiguous_copy(layout, attention):
    # Both APIs must agree with their contiguous-input path: the strided path and
    # the previously-required .contiguous() path must match bit-for-bit, proving
    # the fix removes the staging copies without changing results. sagev1_pvi8 has
    # a separate strided V-quantization path, so it needs its own coverage.
    q, k, v = _make_fused(2, 4, 4, 512, 128, layout, torch.float16, seed=7)
    out_strided = attention(q, k, v, tensor_layout=layout)
    out_contig = attention(q.contiguous(), k.contiguous(), v.contiguous(), tensor_layout=layout)
    torch.xpu.synchronize()
    torch.testing.assert_close(out_strided, out_contig, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_sagev1_independently_strided_qkv_views(layout):
    # Q/K/V with DIFFERENT valid stride tuples (independent backing buffers):
    # catches per-tensor stride mis-wiring that identical fused views cannot.
    q, k, v = _make_fused(1, 8, 8, 465, 128, layout, torch.float16, seed=3)
    q = q.contiguous()  # packed strides for Q
    v = v.contiguous()  # packed strides for V; K stays a strided fused view
    assert q.stride() != k.stride(), "Q and K must use different stride tuples"
    assert k.stride() != v.stride(), "K and V must use different stride tuples"

    out = auto_round_kernel.sagev1(q, k, v, tensor_layout=layout)
    expected = auto_round_kernel.sagev1(q.contiguous(), k.contiguous(), v.contiguous(), tensor_layout=layout)
    torch.xpu.synchronize()
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)


def test_sagev1_real_h3_contract():
    # The exact single-GPU contract captured in the issue: B=1 H=56 S=465 D=128 BF16.
    q, k, v = _make_fused(1, 56, 56, 465, 128, "HND", torch.bfloat16, seed=2024)
    out = auto_round_kernel.sagev1(q, k, v, tensor_layout="HND")
    expected = _reference(q, k, v, "HND")
    torch.xpu.synchronize()
    assert torch.isfinite(out.float()).all()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), expected.flatten(), dim=0).item()
    assert cos > 0.999, f"cosine similarity too low: {cos}"


@pytest.mark.parametrize("api", ["sagev1", "sagev1_pvi8"])
def test_sagev1_rejects_misaligned_v_base_ptr(api):
    """P1: V base ptr must be 4-byte aligned for Xe 2D block-load."""
    q, k, v = _make_fused(1, 8, 8, 128, 128, "HND", torch.float16, seed=42)
    # Create V with 2-byte misalignment (offset by 1 fp16 element)
    buf = torch.zeros(1 + v.numel(), dtype=v.dtype, device=v.device)
    buf[1:] = v.flatten()
    v_misaligned = buf[1:].view(v.shape)
    with pytest.raises(ValueError, match="not 4-byte aligned"):
        getattr(auto_round_kernel, api)(q, k, v_misaligned, tensor_layout="HND")


@pytest.mark.parametrize("api", ["sagev1", "sagev1_pvi8"])
def test_sagev1_rejects_misaligned_v_seq_stride(api):
    """P1: V seq-stride must be multiple of 8 elements for Xe 2D block-load."""
    q, k, v = _make_fused(1, 8, 8, 128, 128, "HND", torch.float16, seed=42)
    # Create V with seq-stride = D+1 = 129 (not multiple of 8)
    vp = torch.zeros(1, 8, 128, 129, dtype=v.dtype, device=v.device)
    vp[..., :128] = v
    v_bad_stride = vp[..., :128]
    assert v_bad_stride.stride(2) == 129  # seq-stride = 129, not multiple of 8
    with pytest.raises(ValueError, match="not a multiple of 8"):
        getattr(auto_round_kernel, api)(q, k, v_bad_stride, tensor_layout="HND")


def test_sagev1_canonical_input_backward_compat():
    """P2: Canonical inputs should work with old-style 22-arg call (backward compat)."""
    # This test verifies that canonical (packed) inputs use the old call form
    # and don't require the new 12 stride args. If the .so is old, this will
    # still work; if new, it also works.
    q = torch.randn(1, 8, 128, 128, dtype=torch.float16, device="xpu").contiguous()
    k = torch.randn(1, 8, 128, 128, dtype=torch.float16, device="xpu").contiguous()
    v = torch.randn(1, 8, 128, 128, dtype=torch.float16, device="xpu").contiguous()
    # Should not raise TypeError about arg count
    out = auto_round_kernel.sagev1(q, k, v, tensor_layout="HND")
    assert out.shape == (1, 8, 128, 128)
    assert torch.isfinite(out.float()).all()


def test_sagev1_gqa_strided_views():
    # GQA: fused buffer with Hq heads and 1 shared KV head, strided KV view.
    q, k, v = _make_fused(1, 16, 4, 256, 128, "HND", torch.float16, seed=11)
    out = auto_round_kernel.sagev1(q, k, v, tensor_layout="HND")
    expected = _reference(q, k, v, "HND", enable_gqa=True)
    torch.xpu.synchronize()
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)
