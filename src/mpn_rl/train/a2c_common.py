from typing import Callable, NamedTuple

import numpy as np
import torch

from mpn_rl.envs import TrialEndWrapper
from mpn_rl.evaluation import evaluate_actorcritic
from mpn_rl.experiment import EvalMetricRow, TrainMetricRow
from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.oracle_agents import get_oracle_reward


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


class EvalResult(NamedTuple):
    reward: float
    reward_std: float
    oracle_reward: float
    pct_oracle: float


def evaluate_a2c_with_oracle(
    model: ActorCriticNet,
    make_env: Callable[[], TrialEndWrapper],
    env_name: str,
    num_eval_episodes: int,
    max_episode_steps: int,
    eval_seed: int,
    device: torch.device,
) -> EvalResult:
    eval_rewards, _ = evaluate_actorcritic(
        model,
        make_env,
        num_eval_episodes,
        max_episode_steps,
        eval_seed,
        device,
    )
    eval_reward = float(np.mean(eval_rewards))
    eval_reward_std = float(np.std(eval_rewards))
    oracle_reward = get_oracle_reward(
        env_name,
        n_episodes=num_eval_episodes,
        max_steps=max_episode_steps,
        seed=eval_seed,
        env_factory=make_env,
    )
    pct_oracle = (
        (eval_reward / oracle_reward * 100.0) if oracle_reward > 0 else float("nan")
    )
    return EvalResult(eval_reward, eval_reward_std, oracle_reward, pct_oracle)
