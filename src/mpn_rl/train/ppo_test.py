import math

import pytest
import torch

from mpn_rl.train.a2c_episodic import compute_losses as compute_a2c_losses
from mpn_rl.train.ppo import compute_losses


def test_compute_losses_actor_weights_advantages_by_the_importance_ratio() -> None:
    losses = compute_losses(
        log_probs=torch.zeros(1, 2),
        old_log_probs=torch.tensor([[-math.log(2.0), -math.log(4.0)]]),
        advantages=torch.tensor([[3.0, 5.0]]),
        values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
    )

    assert losses.actor.item() == pytest.approx(-(2.0 * 3.0 + 4.0 * 5.0) / 2)


def test_compute_losses_critic_is_mean_squared_error_against_targets() -> None:
    losses = compute_losses(
        log_probs=torch.zeros(1, 2),
        old_log_probs=torch.zeros(1, 2),
        advantages=torch.zeros(1, 2),
        values=torch.tensor([[1.0, 2.0]]),
        value_targets=torch.tensor([[3.0, 5.0]]),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
    )

    assert losses.critic.item() == 6.5


def test_compute_losses_total_weights_critic_and_subtracts_entropy() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[-1.0, -2.0]]),
        old_log_probs=torch.tensor([[-1.0, -2.0]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.tensor([[1.0, 2.0]]),
        value_targets=torch.tensor([[3.0, 5.0]]),
        entropy=torch.tensor(2.0),
        value_coef=0.5,
        entropy_coef=0.1,
    )

    assert losses.total.item() == pytest.approx(-3.5 + 0.5 * 6.5 - 0.1 * 2.0)


def test_compute_losses_total_carries_the_graph() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[-1.0, -2.0]], requires_grad=True),
        old_log_probs=torch.tensor([[-1.0, -2.0]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
    )

    assert losses.total.requires_grad


def test_compute_losses_approx_kl_is_zero_when_the_policy_has_not_moved() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[-1.0, -2.0]]),
        old_log_probs=torch.tensor([[-1.0, -2.0]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
    )

    assert losses.approx_kl.item() == 0.0


def test_compute_losses_approx_kl_is_positive_once_the_policy_moves() -> None:
    losses = compute_losses(
        log_probs=torch.zeros(1, 2),
        old_log_probs=torch.tensor([[-math.log(2.0), -math.log(2.0)]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
    )

    assert losses.approx_kl.item() == pytest.approx(1.0 - math.log(2.0))


def test_compute_losses_approx_kl_carries_no_graph() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[-1.0, -2.0]], requires_grad=True),
        old_log_probs=torch.tensor([[-1.0, -2.0]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
    )

    assert not losses.approx_kl.requires_grad


def test_compute_losses_actor_gradient_matches_the_a2c_loss_at_ratio_one() -> None:
    ppo_log_probs = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    a2c_log_probs = torch.tensor([[-1.0, -2.0]], requires_grad=True)

    ppo = compute_losses(
        log_probs=ppo_log_probs,
        old_log_probs=ppo_log_probs.detach().clone(),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
    )
    a2c = compute_a2c_losses(
        log_probs=a2c_log_probs,
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
    )

    (ppo_grad,) = torch.autograd.grad(ppo.total, ppo_log_probs)
    (a2c_grad,) = torch.autograd.grad(a2c.total, a2c_log_probs)
    assert torch.equal(ppo_grad, a2c_grad)
