"""Greedy evaluation of trained agents."""

from typing import Any, Callable

import gymnasium
import numpy as np
import torch
import tqdm

from mpn_rl.envs import make_atari_env
from mpn_rl.models.supervised import SupervisedNet
from mpn_rl.supervised_data import MaskedSequenceSampler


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
    # loop there; see a2c_vectorized._collect_rollout.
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
    env_factory: Callable[[], gymnasium.Env[Any, Any]],
    num_episodes: int,
    max_steps: int,
    seed: int | None,
    device: torch.device,
    progress: bool = False,
) -> tuple[list[float], list[int]]:
    """Evaluate ActorCriticNet greedily on a fresh env from env_factory.

    Returns (per-episode rewards, per-episode lengths). progress=True shows a
    tqdm bar.
    """
    model.eval()
    rewards = []
    lengths = []
    bar = tqdm.tqdm(
        range(num_episodes), desc="Evaluating", unit="episode", disable=not progress
    )
    with torch.no_grad():
        for ep in bar:
            env = env_factory()
            if seed is not None:
                env.unwrapped.rng = np.random.RandomState(seed + ep)
            obs, _ = env.reset()
            ep_reward, ep_length = _run_episode(model, env, obs, max_steps, device)
            rewards.append(ep_reward)
            lengths.append(ep_length)
            env.close()
            bar.set_postfix(reward=f"{ep_reward:.2f}")
    model.train()
    return rewards, lengths


def evaluate_actorcritic_atari(
    model: torch.nn.Module,
    env_name: str,
    num_episodes: int,
    max_steps: int,
    device: torch.device,
    seed: int | None,
) -> tuple[list[float], list[int]]:
    """Greedy eval on a single reused ALE env, reset between episodes.

    ALE construction is expensive, so one env is reused; only the first reset is
    seeded, so the episodes come from one reproducible stream (see AtariEvaluator).
    """
    model.eval()
    env = make_atari_env(env_name, training=False)
    rewards = []
    lengths = []
    with torch.no_grad():
        for ep in range(num_episodes):
            obs, _ = env.reset(seed=seed if ep == 0 else None)
            ep_reward, ep_length = _run_episode(model, env, obs, max_steps, device)
            rewards.append(ep_reward)
            lengths.append(ep_length)
    env.close()
    model.train()
    return rewards, lengths


def evaluate_supervised(
    model: SupervisedNet,
    sampler: MaskedSequenceSampler,
    num_sequences: int,
    device: torch.device,
) -> float:
    """Masked accuracy over num_sequences freshly sampled sequences."""
    model.eval()
    correct = total = 0
    seen = 0
    with torch.no_grad():
        while seen < num_sequences:
            inputs_np, targets_np, mask_np = sampler.sample()
            inputs = torch.as_tensor(inputs_np, dtype=torch.float32, device=device)
            targets = torch.as_tensor(targets_np, dtype=torch.long, device=device)
            mask = torch.as_tensor(mask_np, device=device)
            pred = model(inputs).argmax(-1)
            correct += int((pred == targets)[mask].sum())
            total += int(mask.sum())
            seen += inputs.shape[0]
    model.train()
    return correct / total if total else 0.0
