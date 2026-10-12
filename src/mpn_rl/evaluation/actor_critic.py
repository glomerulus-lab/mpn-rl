from typing import Any

import gymnasium
import numpy as np
import torch
import tqdm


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
