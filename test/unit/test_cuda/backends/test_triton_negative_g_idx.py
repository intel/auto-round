import torch

from auto_round_extension.triton.triton_utils.kernels import _wrap_negative_g_idx


def test_wrap_negative_g_idx_maps_minus_one_to_last_group():
    scales = torch.zeros(4, 2)
    g_idx = torch.tensor([0, -1, 2, -1], dtype=torch.int32)

    wrapped = _wrap_negative_g_idx(g_idx, scales)

    assert torch.equal(wrapped, torch.tensor([0, 3, 2, 3], dtype=torch.int32))


def test_wrap_negative_g_idx_leaves_none_unchanged():
    assert _wrap_negative_g_idx(None, torch.zeros(4, 2)) is None
