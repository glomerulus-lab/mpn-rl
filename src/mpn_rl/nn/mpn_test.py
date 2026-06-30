from typing import Literal

import torch

from mpn_rl.nn.mpn import MPNLayer


def _compute_m_grad(
    *, m_detach: Literal["none", "update", "all"]
) -> torch.Tensor | None:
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


def _compute_eta_and_lambda_grads(
    *,
    eta_frozen: bool,
    lambda_frozen: bool,
    m_detach: Literal["none", "update", "all"] = "none",
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    torch.manual_seed(0)
    layer = MPNLayer(
        input_dim=4,
        hidden_dim=3,
        activation="tanh",
        eta_frozen=eta_frozen,
        lambda_frozen=lambda_frozen,
        m_detach=m_detach,
    )
    state = None
    for _ in range(3):
        h, state = layer(torch.randn(2, 4), state)
    h.sum().backward()
    return layer.eta.grad, layer._lambda_raw.grad


def test_eta_and_lambda_learned_by_default() -> None:
    eta_grad, lambda_grad = _compute_eta_and_lambda_grads(
        eta_frozen=False, lambda_frozen=False
    )
    assert eta_grad is not None and lambda_grad is not None


def test_eta_frozen_receives_no_gradient() -> None:
    eta_grad, lambda_grad = _compute_eta_and_lambda_grads(
        eta_frozen=True, lambda_frozen=False
    )
    assert eta_grad is None and lambda_grad is not None


def test_lambda_frozen_receives_no_gradient() -> None:
    eta_grad, lambda_grad = _compute_eta_and_lambda_grads(
        eta_frozen=False, lambda_frozen=True
    )
    assert lambda_grad is None and eta_grad is not None


def test_m_detach_update_keeps_eta_and_lambda_learnable() -> None:
    eta_grad, lambda_grad = _compute_eta_and_lambda_grads(
        eta_frozen=False, lambda_frozen=False, m_detach="update"
    )
    assert eta_grad is not None and lambda_grad is not None


def test_m_detach_all_starves_eta_and_lambda_of_gradient() -> None:
    eta_grad, lambda_grad = _compute_eta_and_lambda_grads(
        eta_frozen=False, lambda_frozen=False, m_detach="all"
    )
    assert eta_grad is None and lambda_grad is None
