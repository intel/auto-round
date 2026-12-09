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
"""Equivalence tests for the vectorized Qwen4-Exp QSA indexer.

Regression coverage for intel/auto-round#2323: the upstream indexer loops over
every (batch, query) pair, which made the full-attention blocks of
Qwen3.8-Flash-Next take minutes each during tuning.
"""

import unittest
from unittest.mock import patch

import pytest
import torch

qwen4_exp = pytest.importorskip(
    "transformers.models.qwen4_exp.modeling_qwen4_exp",
    reason="qwen4_exp requires transformers >= 5.16",
)
from transformers.masking_utils import create_compression_mask

from auto_round.modeling.qwen4_exp_qsa import (  # noqa: E402
    _needs_qsa_vectorize_patch,
    _upstream_forward,
    qsa_indexer_forward,
)


def _reference(indexer, hidden, embeds, mask):
    """Upstream per-token loop; ``import auto_round`` already patched the class."""
    with torch.no_grad():
        return _upstream_forward()(indexer, hidden, embeds, mask, None)


def _config(seq_len: int, ratio: int = 4, budget: int = 64):
    from transformers import Qwen4ExpTextConfig

    cfg = Qwen4ExpTextConfig(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=budget,
        indexer_compress_ratio=ratio,
        hc_count=2,
        hc_lowrank=16,
        ngram_size=3,
        ngram_vocab_size_base=512,
        heads_per_ngram=2,
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ple_layer_ids=[2],
        split_ngram_parts=4,
        make_ngram_vocab_size_divisible_by=128,
        max_position_embeddings=seq_len,
        vocab_size=512,
        partial_rotary_factor=0.25,
        rope_parameters={
            "rope_theta": 10000000,
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
        },
        eos_token_id=1,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def _build_inputs(cfg, batch, seq_len, device, dtype, attention_mask=None, cu_seq_lens_q=None):
    layer_idx = cfg.layer_types.index("indexed_attention")
    indexer = qwen4_exp.Qwen4ExpTextQSAIndexer(cfg, layer_idx).to(device, dtype)

    hidden = torch.randn(batch, seq_len, cfg.hidden_size, device=device, dtype=dtype)
    position_ids = torch.arange(seq_len, device=device)[None, :].expand(batch, -1)
    mask = create_compression_mask(
        config=cfg,
        inputs_embeds=hidden,
        attention_mask=attention_mask,
        cache=None,
        layer_idx=layer_idx,
        group_size=indexer.compress_ratio,
        cu_seq_lens_q=cu_seq_lens_q,
    )
    embeds = qwen4_exp.Qwen4ExpTextRotaryEmbedding(cfg).to(device)(hidden.float(), position_ids)
    return indexer, hidden, mask, embeds


def _block_scores(indexer, hidden, embeds, ratio, batch_idx, query_idx, n_blocks):
    """Upstream's block scores for one query, to tell ties apart from real mistakes."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

    dim = indexer.index_head_dim
    seq_len = hidden.shape[1]
    with torch.no_grad():
        qk = indexer.index_qk_proj(hidden)
        q, token_k = torch.split(qk, [indexer.index_n_heads * dim, indexer.index_kv_heads * dim], dim=-1)
        q = indexer.q_layernorm(q.reshape(hidden.shape[0], seq_len, -1, dim))
        q = apply_rotary_pos_emb(q, cos=embeds[0][:, -seq_len:], sin=embeds[1][:, -seq_len:], unsqueeze_dim=2)
        keys = token_k.reshape(hidden.shape[0], seq_len, dim)[batch_idx, : n_blocks * ratio]
        pooled = indexer.k_layernorm(keys.view(n_blocks, ratio, dim).float().mean(dim=1).to(hidden.dtype))
        starts = torch.arange(0, n_blocks * ratio, ratio)
        block_keys = apply_rotary_pos_emb(
            pooled.unsqueeze(1),
            cos=embeds[0][batch_idx].index_select(0, starts),
            sin=embeds[1][batch_idx].index_select(0, starts),
        ).squeeze(1)
        return torch.relu(torch.matmul(q[batch_idx, query_idx].float(), block_keys.float().T)).sum(0)


@unittest.skipUnless(
    _needs_qsa_vectorize_patch(qwen4_exp),
    "transformers >= 5.26 natively vectorizes Qwen4ExpTextQSAIndexer",
)
class TestQSAIndexerEquivalence(unittest.TestCase):
    """The vectorized indexer must select the same keys as the upstream loop."""

    def _compare(self, batch, seq_len, ratio=4, budget=64, dtype=torch.bfloat16):
        cfg = _config(seq_len, ratio=ratio, budget=budget)
        indexer, hidden, mask, embeds = _build_inputs(cfg, batch, seq_len, "cpu", dtype)
        expected = _reference(indexer, hidden, embeds, mask)
        with torch.no_grad():
            actual = qsa_indexer_forward(indexer, hidden, embeds, mask, None)
        self.assertEqual(expected.shape, actual.shape)
        return cfg, indexer, hidden, mask, embeds, expected, actual

    def _assert_equal(self, *args, **kwargs):
        *_, expected, actual = self._compare(*args, **kwargs)
        self.assertTrue(torch.equal(expected, actual), f"{(expected != actual).sum().item()} differing elements")

    def _assert_equivalent(self, batch, seq_len, ratio, budget):
        """Equal up to torch.topk's unspecified tie-breaking between equal block scores."""
        cfg, indexer, hidden, mask, embeds, expected, actual = self._compare(batch, seq_len, ratio, budget)
        for b in range(batch):
            for q in torch.nonzero((expected[b, 0] != actual[b, 0]).any(dim=-1)).flatten().tolist():
                n_blocks = int(mask[b, q + 1]) // ratio
                scores = _block_scores(indexer, hidden, embeds, ratio, b, q, n_blocks)

                def chosen(m):
                    return sorted({token // ratio for token in m[b, q].tolist() if 0 <= token < mask[b, q + 1]})

                self.assertEqual(
                    sorted(scores[chosen(expected)].tolist()),
                    sorted(scores[chosen(actual)].tolist()),
                    f"query {q}: selected blocks differ and are not tied",
                )

    def test_short_sequence(self):
        self._assert_equal(batch=1, seq_len=16)

    def test_single_block(self):
        self._assert_equal(batch=2, seq_len=8, ratio=4, budget=64)

    def test_odd_sequence_length(self):
        self._assert_equal(batch=2, seq_len=37)

    def test_budget_smaller_than_visible_blocks(self):
        self._assert_equivalent(batch=1, seq_len=256, ratio=4, budget=8)

    def test_multiple_blocks(self):
        self._assert_equivalent(batch=2, seq_len=128, ratio=4, budget=64)

    def test_ratio_one(self):
        self._assert_equivalent(batch=2, seq_len=64, ratio=1, budget=32)

    def test_ratio_eight(self):
        self._assert_equivalent(batch=2, seq_len=128, ratio=8, budget=64)


@unittest.skipUnless(
    _needs_qsa_vectorize_patch(qwen4_exp),
    "transformers >= 5.26 natively vectorizes Qwen4ExpTextQSAIndexer",
)
class TestQSAIndexerMaskContract(unittest.TestCase):
    """The indexer consumes cumulative compression counts and returns KV indices."""

    def test_cumulative_mask_matches_upstream(self):
        cfg = _config(64)
        indexer, hidden, mask, embeds = _build_inputs(cfg, 1, 64, "cpu", torch.float32)
        self.assertEqual(mask.shape, (1, 65))
        self.assertEqual(mask.dtype, torch.long)
        torch.testing.assert_close(mask[0], torch.arange(65))
        expected = _reference(indexer, hidden, embeds, mask)
        with torch.no_grad():
            actual = qsa_indexer_forward(indexer, hidden, embeds, mask, None)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_left_padded_mask_matches_upstream(self):
        """Non-prefix rows (left padding) must keep the real visible key positions."""
        cfg = _config(32, ratio=4, budget=16)
        attention_mask = torch.ones(2, 32, dtype=torch.long)
        attention_mask[0, :8] = 0
        indexer, hidden, mask, embeds = _build_inputs(cfg, 2, 32, "cpu", torch.float32, attention_mask=attention_mask)
        torch.testing.assert_close(mask[0, :9], torch.zeros(9, dtype=torch.long))
        torch.testing.assert_close(mask[0, 9:], torch.arange(1, 25))
        expected = _reference(indexer, hidden, embeds, mask)
        with torch.no_grad():
            actual = qsa_indexer_forward(indexer, hidden, embeds, mask, None)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        selected = actual[0][actual[0] >= 0]
        self.assertTrue(torch.all(selected >= 8))

    def test_right_padded_mask_matches_upstream(self):
        cfg = _config(32, ratio=4, budget=16)
        attention_mask = torch.ones(2, 32, dtype=torch.long)
        attention_mask[0, 24:] = 0
        indexer, hidden, mask, embeds = _build_inputs(cfg, 2, 32, "cpu", torch.float32, attention_mask=attention_mask)
        expected = _reference(indexer, hidden, embeds, mask)
        with torch.no_grad():
            actual = qsa_indexer_forward(indexer, hidden, embeds, mask, None)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        selected = actual[0][actual[0] >= 0]
        self.assertTrue(torch.all(selected < 24))

    def test_packed_mask_falls_back_to_upstream(self):
        cfg = _config(16, ratio=4, budget=8)
        indexer, hidden, mask, embeds = _build_inputs(
            cfg,
            1,
            16,
            "cpu",
            torch.float32,
            cu_seq_lens_q=torch.tensor([0, 5, 16]),
        )
        self.assertEqual(mask.ndim, 1)
        expected = _reference(indexer, hidden, embeds, mask)
        with torch.no_grad():
            actual = qsa_indexer_forward(indexer, hidden, embeds, mask, None)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class TestQSAIndexerPatch(unittest.TestCase):
    """The installed patch must be idempotent and keep the original around."""

    def test_patch_is_idempotent(self):
        from auto_round.modeling.qwen4_exp_qsa import patch_qwen4_exp_indexer

        cls = qwen4_exp.Qwen4ExpTextQSAIndexer
        if _needs_qsa_vectorize_patch(qwen4_exp):
            self.assertTrue(patch_qwen4_exp_indexer())
            patched = cls.forward
            self.assertTrue(patch_qwen4_exp_indexer())
            self.assertIs(patched, cls.forward)
            self.assertTrue(getattr(cls.forward, "_auto_round_vectorized", False))
            self.assertIsNotNone(getattr(cls.forward, "_auto_round_original", None))
        else:
            self.assertFalse(patch_qwen4_exp_indexer())
            self.assertFalse(getattr(cls.forward, "_auto_round_vectorized", False))
            cfg = _config(32, ratio=4, budget=16)
            layer_idx = cfg.layer_types.index("indexed_attention")
            indexer = cls(cfg, layer_idx)
            hidden = torch.randn(2, 32, cfg.hidden_size)
            position_ids = torch.arange(32)[None, :].expand(3, 2, -1)
            embeds = qwen4_exp.Qwen4ExpTextRotaryEmbedding(cfg)(hidden, position_ids)
            mask = qwen4_exp.create_compression_mask(config=cfg, inputs_embeds=hidden, attention_mask=None, cache=None)
            with torch.no_grad():
                selected = indexer(hidden, embeds, mask)
            self.assertEqual(selected.shape[:2], (2, 32))

    def test_cache_argument_is_forwarded(self):
        from auto_round.modeling.qwen4_exp_qsa import patch_qwen4_exp_indexer

        self.assertTrue(patch_qwen4_exp_indexer())
        cfg = _config(16)
        indexer, hidden, mask, embeds = _build_inputs(cfg, 1, 16, "cpu", torch.float32)
        cache = object()
        expected = torch.empty(0)
        with patch("auto_round.modeling.qwen4_exp_qsa.qsa_indexer_forward", return_value=expected) as forward:
            actual = indexer(hidden, embeds, mask, cache=cache)
        self.assertIs(actual, expected)
        forward.assert_called_once_with(indexer, hidden, embeds, mask, cache)


if __name__ == "__main__":
    unittest.main()
