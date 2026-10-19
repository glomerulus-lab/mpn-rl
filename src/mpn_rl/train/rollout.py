from typing import NamedTuple

import gymnasium
import numpy as np
import torch

from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.nn.recurrent_core import (
    RecurrentState,
    reset_recurrent_state,
    select_recurrent_state_envs,
)
from mpn_rl.train.advantages import compute_gae


class EpisodeStat(NamedTuple):
    reward: float
    length: int


class Rollout(NamedTuple):
    initial_state: RecurrentState
    obs: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    advantages: torch.Tensor
    targets: torch.Tensor


class Replay(NamedTuple):
    log_probs: torch.Tensor
    entropies: torch.Tensor
    values: torch.Tensor


@torch.no_grad()
def collect_rollout(
    *,
    model: ActorCriticNet,
    envs: gymnasium.vector.VectorEnv,
    obs: torch.Tensor,
    state: RecurrentState,
    num_steps: int,
    gamma: float,
    gae_lambda: float,
    device: torch.device,
) -> tuple[Rollout, torch.Tensor, RecurrentState, list[EpisodeStat]]:
    """Step the vector env num_steps times, carrying the recurrent state across steps.

    Returns the stacked rollout, the next observation, the next recurrent state (with
    the slices of envs that just ended zeroed), and one EpisodeStat per episode that
    finished during the rollout, in the order they finished.
    """
    initial_state = state
    observations: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    log_probs: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    rewards: list[torch.Tensor] = []
    dones: list[torch.Tensor] = []
    episode_stats: list[EpisodeStat] = []
    for _ in range(num_steps):
        logits, value, next_state = model(obs, state)
        cat = torch.distributions.Categorical(logits=logits)
        action = cat.sample()

        next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
        # done drives the per-env state reset, and the vector env (Sync or Async)
        # autoresets on either flag, so both MUST be included. It also feeds GAE,
        # where lumping truncation in is the cleanrl-parity approximation (no value
        # bootstrap on truncated steps).
        done_np = np.logical_or(terminated, truncated)
        done = torch.as_tensor(done_np, dtype=torch.float32, device=device)

        observations.append(obs)
        actions.append(action)
        log_probs.append(cat.log_prob(action))
        values.append(value.squeeze(-1))
        rewards.append(torch.as_tensor(reward, dtype=torch.float32, device=device))
        dones.append(done)

        for fin in info.get("final_info", []):
            if fin is not None and "episode" in fin:
                episode_stats.append(
                    EpisodeStat(
                        float(fin["episode"]["r"][0]), int(fin["episode"]["l"][0])
                    )
                )

        obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
        state = reset_recurrent_state(next_state, done)

    stacked_values = torch.stack(values)
    stacked_rewards = torch.stack(rewards)
    stacked_dones = torch.stack(dones)
    _, next_value, _ = model(obs, state)
    advantages, targets = compute_gae(
        stacked_rewards,
        stacked_values,
        stacked_dones,
        next_value.squeeze(-1),
        gamma,
        gae_lambda,
    )
    rollout = Rollout(
        initial_state=initial_state,
        obs=torch.stack(observations),
        actions=torch.stack(actions),
        log_probs=torch.stack(log_probs),
        values=stacked_values,
        rewards=stacked_rewards,
        dones=stacked_dones,
        advantages=advantages,
        targets=targets,
    )
    return rollout, obs, state, episode_stats


def select_rollout_envs(rollout: Rollout, env_indices: torch.Tensor) -> Rollout:
    return Rollout(
        initial_state=select_recurrent_state_envs(rollout.initial_state, env_indices),
        obs=rollout.obs[:, env_indices],
        actions=rollout.actions[:, env_indices],
        log_probs=rollout.log_probs[:, env_indices],
        values=rollout.values[:, env_indices],
        rewards=rollout.rewards[:, env_indices],
        dones=rollout.dones[:, env_indices],
        advantages=rollout.advantages[:, env_indices],
        targets=rollout.targets[:, env_indices],
    )


def replay_rollout(*, model: ActorCriticNet, rollout: Rollout) -> Replay:
    log_probs: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    state = rollout.initial_state
    num_steps, *_ = rollout.obs.shape
    for t in range(num_steps):
        logits, value, next_state = model(rollout.obs[t], state)
        cat = torch.distributions.Categorical(logits=logits)
        log_probs.append(cat.log_prob(rollout.actions[t]))
        entropies.append(cat.entropy())
        values.append(value.squeeze(-1))
        state = reset_recurrent_state(next_state, rollout.dones[t])
    return Replay(
        log_probs=torch.stack(log_probs),
        entropies=torch.stack(entropies),
        values=torch.stack(values),
    )
