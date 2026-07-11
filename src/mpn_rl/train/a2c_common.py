from typing import Callable, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from mpn_rl.envs import TrialEndWrapper, make_a2c_env
from mpn_rl.evaluation import evaluate_actorcritic
from mpn_rl.experiment import EvalMetricRow, TrainMetricRow
from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.models.neurogym_oracle import GTOracle


class A2CTrainMetricRow(TrainMetricRow):
    frame: int
    episode: int
    loss: float
    critic_loss: float
    ep_reward: float
    length: int


class A2CEvalMetricRow(EvalMetricRow):
    reward: float
    reward_std: float
    oracle_reward: float
    pct_oracle: float | None


class AtariEvalMetricRow(EvalMetricRow):
    reward: float
    reward_std: float


class A2CLosses(NamedTuple):
    actor: torch.Tensor
    critic: torch.Tensor
    total: torch.Tensor


def normalize_advantages(advantages: torch.Tensor) -> torch.Tensor:
    if advantages.numel() <= 1:
        return torch.zeros_like(advantages)
    return (advantages - advantages.mean()) / (advantages.std() + 1e-8)


def compute_losses(
    *,
    log_probs: torch.Tensor,
    advantages: torch.Tensor,
    values: torch.Tensor,
    value_targets: torch.Tensor,
    entropy: torch.Tensor,
    value_coef: float,
    entropy_coef: float,
) -> A2CLosses:
    actor_loss = -(log_probs * advantages).mean()
    critic_loss = F.mse_loss(values, value_targets)
    total_loss = actor_loss + value_coef * critic_loss - entropy_coef * entropy
    return A2CLosses(actor_loss, critic_loss, total_loss)


class NeurogymEvaluator:
    def __init__(
        self,
        make_env: Callable[[int | None], TrialEndWrapper],
        num_episodes: int,
        max_episode_steps: int,
        device: torch.device,
        seed: int,
    ):
        self._make_env = make_env
        self._num_episodes = num_episodes
        self._max_episode_steps = max_episode_steps
        self._device = device
        self._rng = np.random.default_rng(seed=seed)

    def evaluate(self, model: ActorCriticNet) -> A2CEvalMetricRow:
        eval_seed = int(self._rng.integers(0, 2**31))
        env = self._make_env(eval_seed)
        eval_rewards, _ = evaluate_actorcritic(
            model, env, self._num_episodes, self._max_episode_steps, self._device
        )
        env.close()
        eval_reward = float(np.mean(eval_rewards))
        eval_reward_std = float(np.std(eval_rewards))
        oracle_env = self._make_env(eval_seed)
        oracle_rewards, _ = evaluate_actorcritic(
            GTOracle(oracle_env),
            oracle_env,
            self._num_episodes,
            self._max_episode_steps,
            self._device,
        )
        oracle_env.close()
        oracle_reward = float(np.mean(oracle_rewards))
        pct_oracle = (
            (eval_reward / oracle_reward * 100.0) if oracle_reward > 0 else None
        )
        return A2CEvalMetricRow(
            reward=eval_reward,
            reward_std=eval_reward_std,
            oracle_reward=oracle_reward,
            pct_oracle=pct_oracle,
        )


class AtariEvaluator:
    def __init__(
        self,
        env_name: str,
        num_episodes: int,
        max_episode_steps: int,
        device: torch.device,
        seed: int,
    ):
        self._env_name = env_name
        self._num_episodes = num_episodes
        self._max_episode_steps = max_episode_steps
        self._device = device
        self._rng = np.random.default_rng(seed=seed)

    def evaluate(self, model: ActorCriticNet) -> AtariEvalMetricRow:
        eval_seed = int(self._rng.integers(0, 2**31))
        env = make_a2c_env(
            self._env_name, seed=eval_seed, training=False, env_kwargs={}
        )
        rewards, _ = evaluate_actorcritic(
            model, env, self._num_episodes, self._max_episode_steps, self._device
        )
        env.close()
        return AtariEvalMetricRow(
            reward=float(np.mean(rewards)),
            reward_std=float(np.std(rewards)),
        )
