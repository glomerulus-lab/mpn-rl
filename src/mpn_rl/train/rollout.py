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


class Replay(NamedTuple):
    log_probs: torch.Tensor
    entropies: torch.Tensor
    values: torch.Tensor


class RolloutBuffer:
    def __init__(self, *, initial_state: RecurrentState) -> None:
        self.initial_state = initial_state
        self.obs: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []
        self.log_probs: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        self.rewards: list[torch.Tensor] = []
        self.dones: list[torch.Tensor] = []

    def append(
        self,
        *,
        obs: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def stack(self) -> Rollout:
        return Rollout(
            initial_state=self.initial_state,
            obs=torch.stack(self.obs),
            actions=torch.stack(self.actions),
            log_probs=torch.stack(self.log_probs),
            values=torch.stack(self.values),
            rewards=torch.stack(self.rewards),
            dones=torch.stack(self.dones),
        )


@torch.no_grad()
def collect_rollout(
    *,
    model: ActorCriticNet,
    envs: gymnasium.vector.VectorEnv,
    obs: torch.Tensor,
    state: RecurrentState,
    num_steps: int,
    device: torch.device,
) -> tuple[Rollout, torch.Tensor, RecurrentState, list[EpisodeStat]]:
    """Step the vector env num_steps times, carrying the recurrent state across steps.

    Returns the stacked rollout, the next observation, the next recurrent state (with
    the slices of envs that just ended zeroed), and one EpisodeStat per episode that
    finished during the rollout, in the order they finished.
    """
    buffer = RolloutBuffer(initial_state=state)
    episode_stats: list[EpisodeStat] = []
    for _ in range(num_steps):
        dist, value, next_state = model(obs, state)
        cat = torch.distributions.Categorical(probs=dist)
        action = cat.sample()

        next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
        # done drives the per-env state reset, and the vector env (Sync or Async)
        # autoresets on either flag, so both MUST be included. It also feeds GAE,
        # where lumping truncation in is the cleanrl-parity approximation (no value
        # bootstrap on truncated steps).
        done_np = np.logical_or(terminated, truncated)
        done = torch.as_tensor(done_np, dtype=torch.float32, device=device)

        buffer.append(
            obs=obs,
            action=action,
            log_prob=cat.log_prob(action),
            value=value.squeeze(-1),
            reward=torch.as_tensor(reward, dtype=torch.float32, device=device),
            done=done,
        )

        for fin in info.get("final_info", []):
            if fin is not None and "episode" in fin:
                episode_stats.append(
                    EpisodeStat(
                        float(fin["episode"]["r"][0]), int(fin["episode"]["l"][0])
                    )
                )

        obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
        state = reset_recurrent_state(next_state, done)
    return buffer.stack(), obs, state, episode_stats


def select_rollout_envs(rollout: Rollout, env_indices: torch.Tensor) -> Rollout:
    return Rollout(
        initial_state=select_recurrent_state_envs(rollout.initial_state, env_indices),
        obs=rollout.obs[:, env_indices],
        actions=rollout.actions[:, env_indices],
        log_probs=rollout.log_probs[:, env_indices],
        values=rollout.values[:, env_indices],
        rewards=rollout.rewards[:, env_indices],
        dones=rollout.dones[:, env_indices],
    )


def replay_rollout(*, model: ActorCriticNet, rollout: Rollout) -> Replay:
    log_probs: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    state = rollout.initial_state
    num_steps, *_ = rollout.obs.shape
    for t in range(num_steps):
        dist, value, next_state = model(rollout.obs[t], state)
        cat = torch.distributions.Categorical(probs=dist)
        log_probs.append(cat.log_prob(rollout.actions[t]))
        entropies.append(cat.entropy())
        values.append(value.squeeze(-1))
        state = reset_recurrent_state(next_state, rollout.dones[t])
    return Replay(
        log_probs=torch.stack(log_probs),
        entropies=torch.stack(entropies),
        values=torch.stack(values),
    )
