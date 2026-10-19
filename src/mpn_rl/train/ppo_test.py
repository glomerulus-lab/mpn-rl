import math

import pytest
import torch

from mpn_rl.configs import A2CVectorizedConfig
from mpn_rl.train.a2c_episodic import compute_losses as compute_a2c_losses
from mpn_rl.train.ppo import (
    MinibatchLosses,
    PPOUpdate,
    annealed_learning_rate,
    compute_explained_variance,
    compute_losses,
)
from mpn_rl.train.rollout import Rollout


def test_compute_losses_actor_weights_advantages_by_the_ratio_inside_the_band() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[math.log(0.5), math.log(0.8)]]),
        old_log_probs=torch.tensor([[math.log(0.25), math.log(0.2)]]),
        advantages=torch.tensor([[3.0, 5.0]]),
        values=torch.zeros(1, 2),
        old_values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=10.0,
        value_clip_coef=None,
    )

    assert losses.actor.item() == pytest.approx(-(2.0 * 3.0 + 4.0 * 5.0) / 2)


def test_compute_losses_critic_is_half_the_mean_squared_error_against_targets() -> None:
    losses = compute_losses(
        log_probs=torch.zeros(1, 2),
        old_log_probs=torch.zeros(1, 2),
        advantages=torch.zeros(1, 2),
        values=torch.tensor([[1.0, 2.0]]),
        old_values=torch.zeros(1, 2),
        value_targets=torch.tensor([[3.0, 5.0]]),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=None,
    )

    assert losses.critic.item() == 3.25


def test_compute_losses_total_weights_critic_and_subtracts_entropy() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[-1.0, -2.0]]),
        old_log_probs=torch.tensor([[-1.0, -2.0]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.tensor([[1.0, 2.0]]),
        old_values=torch.zeros(1, 2),
        value_targets=torch.tensor([[3.0, 5.0]]),
        entropy=torch.tensor(2.0),
        value_coef=0.5,
        entropy_coef=0.1,
        policy_clip_coef=0.1,
        value_clip_coef=None,
    )

    assert losses.total.item() == pytest.approx(-3.5 + 0.5 * 3.25 - 0.1 * 2.0)


def test_compute_losses_default_value_coef_keeps_half_the_squared_error() -> None:
    losses = compute_losses(
        log_probs=torch.zeros(1, 2),
        old_log_probs=torch.zeros(1, 2),
        advantages=torch.zeros(1, 2),
        values=torch.tensor([[1.0, 2.0]]),
        old_values=torch.zeros(1, 2),
        value_targets=torch.tensor([[3.0, 5.0]]),
        entropy=torch.tensor(0.0),
        value_coef=A2CVectorizedConfig().value_coef,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=None,
    )

    assert losses.total.item() == pytest.approx(0.5 * (4.0 + 9.0) / 2)


def test_compute_losses_total_carries_the_graph() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[-1.0, -2.0]], requires_grad=True),
        old_log_probs=torch.tensor([[-1.0, -2.0]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        old_values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=None,
    )

    assert losses.total.requires_grad


def test_compute_losses_approx_kl_is_zero_when_the_policy_has_not_moved() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[-1.0, -2.0]]),
        old_log_probs=torch.tensor([[-1.0, -2.0]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        old_values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=None,
    )

    assert losses.approx_kl.item() == 0.0


def test_compute_losses_approx_kl_is_positive_once_the_policy_moves() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[math.log(0.5), math.log(0.5)]]),
        old_log_probs=torch.tensor([[math.log(0.25), math.log(0.25)]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        old_values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=None,
    )

    assert losses.approx_kl.item() == pytest.approx(1.0 - math.log(2.0))


def test_compute_losses_approx_kl_carries_no_graph() -> None:
    losses = compute_losses(
        log_probs=torch.tensor([[-1.0, -2.0]], requires_grad=True),
        old_log_probs=torch.tensor([[-1.0, -2.0]]),
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        old_values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=None,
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
        old_values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=None,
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


def test_compute_losses_actor_gradient_stops_if_a_good_action_got_too_likely() -> None:
    log_probs = torch.tensor([[math.log(0.111)]], requires_grad=True)
    old_log_probs = torch.tensor([[math.log(0.1)]])
    advantages = torch.tensor([[3.0]])
    policy_clip_coef = 0.1

    losses = compute_losses(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        advantages=advantages,
        values=torch.zeros(1, 1),
        old_values=torch.zeros(1, 1),
        value_targets=torch.zeros(1, 1),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=policy_clip_coef,
        value_clip_coef=None,
    )
    (grad,) = torch.autograd.grad(losses.actor, log_probs)

    assert grad.item() == 0.0


def test_compute_losses_actor_gradient_stops_if_a_bad_action_got_too_unlikely() -> None:
    log_probs = torch.tensor([[math.log(0.089)]], requires_grad=True)
    old_log_probs = torch.tensor([[math.log(0.1)]])
    advantages = torch.tensor([[-4.0]])
    policy_clip_coef = 0.1

    losses = compute_losses(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        advantages=advantages,
        values=torch.zeros(1, 1),
        old_values=torch.zeros(1, 1),
        value_targets=torch.zeros(1, 1),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=policy_clip_coef,
        value_clip_coef=None,
    )
    (grad,) = torch.autograd.grad(losses.actor, log_probs)

    assert grad.item() == 0.0


def test_compute_losses_actor_clips_a_positive_advantage_at_the_upper_bound() -> None:
    log_probs = torch.tensor([[math.log(0.111)]])
    old_log_probs = torch.tensor([[math.log(0.1)]])
    advantages = torch.tensor([[3.0]])
    policy_clip_coef = 0.1

    losses = compute_losses(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        advantages=advantages,
        values=torch.zeros(1, 1),
        old_values=torch.zeros(1, 1),
        value_targets=torch.zeros(1, 1),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=policy_clip_coef,
        value_clip_coef=None,
    )

    assert losses.actor.item() == pytest.approx(-3.0 * 1.1)


def test_compute_losses_actor_clips_a_negative_advantage_at_the_lower_bound() -> None:
    log_probs = torch.tensor([[math.log(0.089)]])
    old_log_probs = torch.tensor([[math.log(0.1)]])
    advantages = torch.tensor([[-4.0]])
    policy_clip_coef = 0.1

    losses = compute_losses(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        advantages=advantages,
        values=torch.zeros(1, 1),
        old_values=torch.zeros(1, 1),
        value_targets=torch.zeros(1, 1),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=policy_clip_coef,
        value_clip_coef=None,
    )

    assert losses.actor.item() == pytest.approx(4.0 * 0.9)


def test_compute_losses_actor_gradient_flows_if_a_good_action_got_less_likely() -> None:
    log_probs = torch.tensor([[math.log(0.089)]], requires_grad=True)
    old_log_probs = torch.tensor([[math.log(0.1)]])
    advantages = torch.tensor([[3.0]])
    policy_clip_coef = 0.1

    losses = compute_losses(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        advantages=advantages,
        values=torch.zeros(1, 1),
        old_values=torch.zeros(1, 1),
        value_targets=torch.zeros(1, 1),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=policy_clip_coef,
        value_clip_coef=None,
    )
    (grad,) = torch.autograd.grad(losses.actor, log_probs)

    assert grad.item() == pytest.approx(-3.0 * 0.89)


def test_compute_losses_actor_gradient_flows_if_a_bad_action_got_more_likely() -> None:
    log_probs = torch.tensor([[math.log(0.111)]], requires_grad=True)
    old_log_probs = torch.tensor([[math.log(0.1)]])
    advantages = torch.tensor([[-4.0]])
    policy_clip_coef = 0.1

    losses = compute_losses(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        advantages=advantages,
        values=torch.zeros(1, 1),
        old_values=torch.zeros(1, 1),
        value_targets=torch.zeros(1, 1),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=policy_clip_coef,
        value_clip_coef=None,
    )
    (grad,) = torch.autograd.grad(losses.actor, log_probs)

    assert grad.item() == pytest.approx(4.0 * 1.11)


def test_compute_losses_policy_clipfrac_is_zero_when_the_policy_has_not_moved() -> None:
    log_probs = torch.tensor([[-1.0, -2.0]])
    old_log_probs = torch.tensor([[-1.0, -2.0]])
    policy_clip_coef = 0.1

    losses = compute_losses(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        advantages=torch.tensor([[3.0, 4.0]]),
        values=torch.zeros(1, 2),
        old_values=torch.zeros(1, 2),
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=policy_clip_coef,
        value_clip_coef=None,
    )

    assert losses.policy_clipfrac.item() == 0.0


def test_compute_losses_policy_clipfrac_is_the_fraction_outside_the_band() -> None:
    log_probs = torch.tensor(
        [[math.log(0.121), math.log(0.079), math.log(0.119), math.log(0.1)]]
    )
    old_log_probs = torch.full((1, 4), math.log(0.1))
    policy_clip_coef = 0.2

    losses = compute_losses(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        advantages=torch.ones(1, 4),
        values=torch.zeros(1, 4),
        old_values=torch.zeros(1, 4),
        value_targets=torch.zeros(1, 4),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=policy_clip_coef,
        value_clip_coef=None,
    )

    assert losses.policy_clipfrac.item() == 0.5


def test_compute_losses_critic_is_half_the_mean_squared_error_inside_the_band() -> None:
    values = torch.tensor([[1.09, 2.09]])
    old_values = torch.tensor([[1.0, 2.0]])
    value_targets = torch.tensor([[3.0, 5.0]])
    value_clip_coef = 0.1

    losses = compute_losses(
        log_probs=torch.zeros(1, 2),
        old_log_probs=torch.zeros(1, 2),
        advantages=torch.zeros(1, 2),
        values=values,
        old_values=old_values,
        value_targets=value_targets,
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=value_clip_coef,
    )

    assert losses.critic.item() == pytest.approx(
        0.5 * ((1.09 - 3.0) ** 2 + (2.09 - 5.0) ** 2) / 2
    )


def test_compute_losses_critic_gradient_is_zero_past_the_band_toward_target() -> None:
    values = torch.tensor([[0.11]], requires_grad=True)
    old_values = torch.tensor([[0.0]])
    value_targets = torch.tensor([[1.0]])
    value_clip_coef = 0.1

    losses = compute_losses(
        log_probs=torch.zeros(1, 1),
        old_log_probs=torch.zeros(1, 1),
        advantages=torch.zeros(1, 1),
        values=values,
        old_values=old_values,
        value_targets=value_targets,
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=value_clip_coef,
    )
    (grad,) = torch.autograd.grad(losses.critic, values)

    assert grad.item() == 0.0


def test_compute_losses_critic_gradient_flows_if_it_raised_an_overestimate() -> None:
    values = torch.tensor([[0.11]], requires_grad=True)
    old_values = torch.tensor([[0.0]])
    value_targets = torch.tensor([[-1.0]])
    value_clip_coef = 0.1

    losses = compute_losses(
        log_probs=torch.zeros(1, 1),
        old_log_probs=torch.zeros(1, 1),
        advantages=torch.zeros(1, 1),
        values=values,
        old_values=old_values,
        value_targets=value_targets,
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=value_clip_coef,
    )
    (grad,) = torch.autograd.grad(losses.critic, values)

    assert grad.item() == pytest.approx(0.11 - -1.0)


def test_compute_losses_critic_gradient_flows_if_it_lowered_an_underestimate() -> None:
    values = torch.tensor([[0.89]], requires_grad=True)
    old_values = torch.tensor([[1.0]])
    value_targets = torch.tensor([[3.0]])
    value_clip_coef = 0.1

    losses = compute_losses(
        log_probs=torch.zeros(1, 1),
        old_log_probs=torch.zeros(1, 1),
        advantages=torch.zeros(1, 1),
        values=values,
        old_values=old_values,
        value_targets=value_targets,
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=value_clip_coef,
    )
    (grad,) = torch.autograd.grad(losses.critic, values)

    assert grad.item() == pytest.approx(0.89 - 3.0)


def test_compute_losses_critic_clips_an_upward_move_at_the_upper_bound() -> None:
    values = torch.tensor([[1.21]])
    old_values = torch.tensor([[1.0]])
    value_targets = torch.tensor([[3.0]])
    value_clip_coef = 0.2

    losses = compute_losses(
        log_probs=torch.zeros(1, 1),
        old_log_probs=torch.zeros(1, 1),
        advantages=torch.zeros(1, 1),
        values=values,
        old_values=old_values,
        value_targets=value_targets,
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=value_clip_coef,
    )

    assert losses.critic.item() == pytest.approx(0.5 * (1.2 - 3.0) ** 2)


def test_compute_losses_critic_clips_a_downward_move_at_the_lower_bound() -> None:
    values = torch.tensor([[0.79]])
    old_values = torch.tensor([[1.0]])
    value_targets = torch.tensor([[-1.0]])
    value_clip_coef = 0.2

    losses = compute_losses(
        log_probs=torch.zeros(1, 1),
        old_log_probs=torch.zeros(1, 1),
        advantages=torch.zeros(1, 1),
        values=values,
        old_values=old_values,
        value_targets=value_targets,
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=value_clip_coef,
    )

    assert losses.critic.item() == pytest.approx(0.5 * (0.8 - -1.0) ** 2)


def test_compute_losses_value_clipfrac_is_zero_when_value_clipping_is_off() -> None:
    values = torch.tensor([[5.0, -5.0]])
    old_values = torch.tensor([[0.0, 0.0]])
    value_clip_coef = None

    losses = compute_losses(
        log_probs=torch.zeros(1, 2),
        old_log_probs=torch.zeros(1, 2),
        advantages=torch.zeros(1, 2),
        values=values,
        old_values=old_values,
        value_targets=torch.zeros(1, 2),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=value_clip_coef,
    )

    assert losses.value_clipfrac.item() == 0.0


def test_compute_losses_value_clipfrac_is_the_fraction_outside_the_band() -> None:
    values = torch.tensor([[1.21, 0.79, 1.19, 1.0]])
    old_values = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    value_clip_coef = 0.2

    losses = compute_losses(
        log_probs=torch.zeros(1, 4),
        old_log_probs=torch.zeros(1, 4),
        advantages=torch.zeros(1, 4),
        values=values,
        old_values=old_values,
        value_targets=torch.zeros(1, 4),
        entropy=torch.tensor(0.0),
        value_coef=0.0,
        entropy_coef=0.0,
        policy_clip_coef=0.1,
        value_clip_coef=value_clip_coef,
    )

    assert losses.value_clipfrac.item() == 0.5


def test_annealed_learning_rate_is_the_full_rate_on_the_first_iteration() -> None:
    assert annealed_learning_rate(0.001, iteration=1, num_iterations=4) == 0.001


def test_annealed_learning_rate_is_half_the_rate_at_the_midpoint() -> None:
    assert annealed_learning_rate(0.001, iteration=3, num_iterations=4) == 0.0005


def test_annealed_learning_rate_is_one_step_short_of_zero_at_the_end() -> None:
    assert annealed_learning_rate(0.001, iteration=4, num_iterations=4) == 0.00025


def make_minibatch_losses(
    actor: float = 0.0,
    critic: float = 0.0,
    total: float = 0.0,
    entropy: float = 0.0,
    approx_kl: float = 0.0,
    policy_clipfrac: float = 0.0,
    value_clipfrac: float = 0.0,
) -> MinibatchLosses:
    return MinibatchLosses(
        torch.tensor(actor),
        torch.tensor(critic),
        torch.tensor(total),
        torch.tensor(entropy),
        torch.tensor(approx_kl),
        torch.tensor(policy_clipfrac),
        torch.tensor(value_clipfrac),
    )


def make_rollout(values: list[float], targets: list[float]) -> Rollout:
    unused = torch.zeros(len(values))
    return Rollout(
        initial_state=None,
        obs=unused,
        actions=unused,
        log_probs=unused,
        values=torch.tensor(values),
        rewards=unused,
        dones=unused,
        advantages=unused,
        targets=torch.tensor(targets),
    )


def test_from_minibatches_takes_the_losses_from_the_last_minibatch() -> None:
    update = PPOUpdate.from_minibatches(
        [
            make_minibatch_losses(actor=1.0, critic=2.0, total=3.0, approx_kl=4.0),
            make_minibatch_losses(actor=5.0, critic=6.0, total=7.0, approx_kl=8.0),
        ],
        make_rollout([0.0], [0.0]),
    )

    assert update.actor.item() == 5.0
    assert update.critic.item() == 6.0
    assert update.total.item() == 7.0
    assert update.approx_kl.item() == 8.0


def test_from_minibatches_averages_the_policy_clipfrac() -> None:
    update = PPOUpdate.from_minibatches(
        [
            make_minibatch_losses(policy_clipfrac=0.125),
            make_minibatch_losses(policy_clipfrac=0.625),
        ],
        make_rollout([0.0], [0.0]),
    )

    assert update.policy_clipfrac.item() == 0.375


def test_from_minibatches_averages_the_value_clipfrac() -> None:
    update = PPOUpdate.from_minibatches(
        [
            make_minibatch_losses(value_clipfrac=0.25),
            make_minibatch_losses(value_clipfrac=0.75),
        ],
        make_rollout([0.0], [0.0]),
    )

    assert update.value_clipfrac.item() == 0.5


def test_from_minibatches_averages_the_entropy() -> None:
    update = PPOUpdate.from_minibatches(
        [
            make_minibatch_losses(entropy=0.5),
            make_minibatch_losses(entropy=1.5),
        ],
        make_rollout([0.0], [0.0]),
    )

    assert update.entropy.item() == 1.0


def test_from_minibatches_computes_explained_variance_of_the_whole_rollout() -> None:
    update = PPOUpdate.from_minibatches(
        [make_minibatch_losses()],
        make_rollout([0.0, 2.0], [0.0, 4.0]),
    )

    assert update.explained_variance.item() == 0.75


def test_compute_explained_variance_is_one_when_the_values_match_the_targets() -> None:
    targets = torch.tensor([1.0, 2.0])

    assert compute_explained_variance(targets, targets).item() == 1.0


def test_compute_explained_variance_is_zero_when_values_are_the_target_mean() -> None:
    out = compute_explained_variance(torch.tensor([2.0, 2.0]), torch.tensor([1.0, 3.0]))

    assert out.item() == 0.0


def test_compute_explained_variance_is_negative_when_values_invert_targets() -> None:
    out = compute_explained_variance(torch.tensor([3.0, 1.0]), torch.tensor([1.0, 3.0]))

    assert out.item() == -3.0


def test_compute_explained_variance_divides_by_the_target_variance() -> None:
    out = compute_explained_variance(
        torch.tensor([[0.0, 0.0], [2.0, 2.0]]),
        torch.tensor([[0.0, 0.0], [4.0, 4.0]]),
    )

    assert out.item() == 0.75


def test_compute_explained_variance_is_zero_for_a_single_value() -> None:
    out = compute_explained_variance(torch.tensor([1.0]), torch.tensor([2.0]))

    assert out.item() == 0.0


def test_compute_explained_variance_is_zero_when_the_targets_are_constant() -> None:
    out = compute_explained_variance(torch.tensor([1.0, 2.0]), torch.tensor([7.0, 7.0]))

    assert out.item() == 0.0
