import pytest
import torch

from mpn_rl.configs import A2CEpisodicConfig
from mpn_rl.train.a2c_episodic import compute_losses


def test_compute_losses_actor_is_negative_advantage_weighted_log_prob() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[-1.0, -2.0]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
    )

    assert losses.actor.item() == 5.5


def test_compute_losses_critic_is_half_the_mean_squared_error_against_targets() -> None:
    losses = compute_losses(
        log_probs=torch.zeros(1, 2),
        advantages=torch.zeros(1, 2),
        values=torch.tensor([[1.0, 2.0]]),
        value_targets=torch.tensor([[3.0, 5.0]]),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
    )

    assert losses.critic.item() == 3.25


def test_compute_losses_total_weights_critic_and_subtracts_entropy() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[-1.0, -2.0]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.tensor([[1.0, 2.0]]),
        value_targets=torch.tensor([[3.0, 5.0]]),
        entropy=torch.tensor(2.0),
        value_coef=0.5,
        entropy_coef=0.1,
    )

    assert losses.total.item() == pytest.approx(5.5 + 0.5 * 3.25 - 0.1 * 2.0)


def test_compute_losses_default_value_coef_keeps_the_whole_squared_error() -> None:
    losses = compute_losses(
        log_probs=torch.zeros(1, 2),
        advantages=torch.zeros(1, 2),
        values=torch.tensor([[1.0, 2.0]]),
        value_targets=torch.tensor([[3.0, 5.0]]),
        entropy=torch.tensor(0.0),
        value_coef=A2CEpisodicConfig().value_coef,
        entropy_coef=0.0,
    )

    assert losses.total.item() == pytest.approx((4.0 + 9.0) / 2)


def test_compute_losses_total_carries_the_graph() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[-1.0, -2.0]], requires_grad=True),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
    )

    assert losses.total.requires_grad
