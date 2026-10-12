import numpy as np
import torch

from mpn_rl.train.advantages import (
    compute_gae,
    compute_monte_carlo_returns,
    normalize_advantages,
)


def test_lambda_one_is_monte_carlo_advantage() -> None:
    rng = np.random.default_rng(0)
    gamma = 0.98
    for _ in range(1000):
        T = int(rng.integers(1, 12))
        rewards = rng.normal(size=T)
        values = rng.normal(size=T)
        dones = (rng.random(T) < 0.25).astype(float)
        next_value = float(rng.normal())

        returns = np.array(
            compute_monte_carlo_returns(list(rewards), list(dones), next_value, gamma)
        )
        expected_advantages = returns - values
        expected_targets = returns
        advantages, targets = compute_gae(
            torch.tensor(rewards),
            torch.tensor(values),
            torch.tensor(dones),
            torch.tensor(next_value, dtype=torch.float64),
            gamma,
            gae_lambda=1.0,
        )

        assert torch.allclose(advantages, torch.tensor(expected_advantages))
        assert torch.allclose(targets, torch.tensor(expected_targets))


def test_lambda_zero_is_one_step_td() -> None:
    rng = np.random.default_rng(1)
    gamma = 0.98
    T = 8
    rewards = rng.normal(size=T)
    values = rng.normal(size=T)
    dones = (rng.random(T) < 0.2).astype(float)
    next_value = float(rng.normal())

    advantages, _ = compute_gae(
        torch.tensor(rewards),
        torch.tensor(values),
        torch.tensor(dones),
        torch.tensor(next_value),
        gamma,
        gae_lambda=0.0,
    )

    expected = np.empty(T)
    for t in range(T):
        v_next = next_value if t == T - 1 else values[t + 1]
        expected[t] = rewards[t] + gamma * v_next * (1.0 - dones[t]) - values[t]

    assert torch.allclose(advantages, torch.tensor(expected))


def test_matches_per_env_over_batch() -> None:
    rng = np.random.default_rng(2)
    gamma = 0.98
    lam = 0.95
    T = 7
    num_envs = 5
    rewards = rng.normal(size=(T, num_envs))
    values = rng.normal(size=(T, num_envs))
    dones = (rng.random((T, num_envs)) < 0.2).astype(float)
    next_value = rng.normal(size=num_envs)

    advantages, targets = compute_gae(
        torch.tensor(rewards),
        torch.tensor(values),
        torch.tensor(dones),
        torch.tensor(next_value),
        gamma,
        gae_lambda=lam,
    )

    for i in range(num_envs):
        advantages_i, targets_i = compute_gae(
            torch.tensor(rewards[:, i]),
            torch.tensor(values[:, i]),
            torch.tensor(dones[:, i]),
            torch.tensor(next_value[i]),
            gamma,
            gae_lambda=lam,
        )

        assert torch.allclose(advantages[:, i], advantages_i)
        assert torch.allclose(targets[:, i], targets_i)


def test_done_blocks_advantage_propagation() -> None:
    gamma = 0.98
    values = torch.zeros(3, dtype=torch.float64)
    dones = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    next_value = torch.tensor(0.0, dtype=torch.float64)

    before, _ = compute_gae(
        torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
        values,
        dones,
        next_value,
        gamma,
        gae_lambda=1.0,
    )
    after, _ = compute_gae(
        torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64),
        values,
        dones,
        next_value,
        gamma,
        gae_lambda=1.0,
    )

    assert torch.allclose(before[:2], after[:2])


def test_normalize_advantages_is_zero_mean_unit_std() -> None:
    adv = torch.tensor([1.0, 2.0, 3.0, 4.0, 10.0])
    out = normalize_advantages(adv)
    assert torch.allclose(out.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(out.std(), torch.tensor(1.0), atol=1e-6)


def test_normalize_advantages_constant_maps_to_zero() -> None:
    adv = torch.full((5,), 3.0)
    out = normalize_advantages(adv)
    assert torch.allclose(out, torch.zeros_like(out))


def test_normalize_advantages_single_element_maps_to_zero() -> None:
    assert torch.allclose(normalize_advantages(torch.tensor([3.0])), torch.zeros(1))
