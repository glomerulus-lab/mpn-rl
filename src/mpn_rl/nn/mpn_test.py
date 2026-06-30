from typing import Literal

import torch

from mpn_rl.nn.mpn import MPNLayer


def _compute_m_grad(*, m_detach: Literal["none", "update", "all"]) -> torch.Tensor | None:
    torch.manual_seed(0)
    layer = MPNLayer(input_dim=4, hidden_dim=3, activation="tanh", m_detach=m_detach)
    M = layer.init_state(batch_size=2).requires_grad_(True)
    state = M
    for _ in range(3):
        h, state = layer(torch.randn(2, 4), state)
    h.sum().backward()
    return M.grad


def test_m_detach_none_propagates_gradient_through_m() -> None:
    grad = _compute_m_grad(m_detach="none")
    assert grad is not None and grad.abs().sum() > 0.0


def test_m_detach_all_blocks_all_gradient_through_m() -> None:
    assert _compute_m_grad(m_detach="all") is None


def test_m_detach_update_changes_the_gradient_vs_none() -> None:
    none = _compute_m_grad(m_detach="none")
    update = _compute_m_grad(m_detach="update")
    assert none is not None and update is not None
    assert not torch.allclose(none, update)
