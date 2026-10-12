from typing import Any, Callable

import gymnasium
import numpy as np
import torch
import tqdm

from mpn_rl.envs import TrialEndWrapper, make_a2c_env
from mpn_rl.experiment import EvalMetricRow
from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.models.neurogym_oracle import GTOracle


def _run_episode(
    model: torch.nn.Module,
    env: gymnasium.Env[Any, Any],
    obs: Any,
    max_steps: int,
    device: torch.device,
) -> tuple[float, int]:
    state = None
    ep_reward = 0.0
    # ep_length counts agent steps (one per env.step). For Atari this is NOT the same
    # scale as the training metric, which reports raw ALE frames (~frame_skip x this)
    # because RecordEpisodeStatistics is nested inside AtariPreprocessing's frame-skip
    # loop there; see ppo._collect_rollout.
    ep_length = 0
    for _ in range(max_steps):
        obs_t = torch.FloatTensor(np.asarray(obs)).unsqueeze(0).to(device)
        policy_dist, _, state = model(obs_t, state)
        action = int(policy_dist.argmax(-1).item())
        obs, reward, terminated, truncated, _ = env.step(action)
        ep_reward += float(reward)
        ep_length += 1
        if terminated or truncated:
            break
    return ep_reward, ep_length


def evaluate_actorcritic(
    model: torch.nn.Module,
    env: gymnasium.Env[Any, Any],
    num_episodes: int,
    max_steps: int,
    device: torch.device,
    progress: bool = False,
) -> tuple[list[float], list[int]]:
    """Greedy eval on a single pre-seeded env, reset between episodes.

    The env must already carry its eval seed (the caller builds it via
    make_a2c_env(seed=...)); the per-episode plain resets then draw from one
    reproducible stream, so seeding is uniform across env families. Returns
    (per-episode rewards, per-episode lengths). progress=True shows a tqdm bar.
    """
    model.eval()
    rewards: list[float] = []
    lengths: list[int] = []
    bar = tqdm.tqdm(
        range(num_episodes), desc="Evaluating", unit="episode", disable=not progress
    )
    with torch.no_grad():
        for _ in bar:
            obs, _ = env.reset()
            ep_reward, ep_length = _run_episode(model, env, obs, max_steps, device)
            rewards.append(ep_reward)
            lengths.append(ep_length)
            bar.set_postfix(reward=f"{ep_reward:.2f}")
    model.train()
    return rewards, lengths


class A2CEvalMetricRow(EvalMetricRow):
    reward: float
    reward_std: float
    oracle_reward: float
    pct_oracle: float | None


class AtariEvalMetricRow(EvalMetricRow):
    reward: float
    reward_std: float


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
