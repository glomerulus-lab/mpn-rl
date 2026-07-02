import math
import random
import sys
from pathlib import Path
from typing import Any, Callable, NamedTuple

import gymnasium
import numpy as np
import torch
import torch.nn.functional as F
import tqdm

import mpn_rl
from mpn_rl.configs import A2CConfig, TrainConfig
from mpn_rl.device import get_device
from mpn_rl.envs import TrialEndWrapper, make_neurogym_env
from mpn_rl.evaluation import evaluate_actorcritic
from mpn_rl.experiment import EvalMetricRow, ExperimentManager, TrainMetricRow
from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.oracle_agents import get_oracle_reward
from mpn_rl.seeding import seed_rngs


def _compute_returns_episode(
    rewards: list[float], dones: list[float], next_value: float, gamma: float
) -> list[float]:
    """List-based return computation matching the reference repo."""
    R = next_value
    returns: list[float] = []
    for step in reversed(range(len(rewards))):
        R = rewards[step] + gamma * R * (1 - dones[step])
        returns.insert(0, R)
    return returns


class _A2CTrainMetricRow(TrainMetricRow):
    frame: int
    episode: int
    loss: float
    critic_loss: float
    ep_reward: float
    length: int


class _A2CEvalMetricRow(EvalMetricRow):
    reward: float
    reward_std: float
    oracle_reward: float
    pct_oracle: float | None


class _EvalResult(NamedTuple):
    reward: float
    reward_std: float
    oracle_reward: float
    pct_oracle: float


def _evaluate(
    model: ActorCriticNet,
    make_env: Callable[[], TrialEndWrapper],
    env_name: str,
    num_eval_episodes: int,
    max_episode_steps: int,
    eval_seed: int,
    device: torch.device,
) -> _EvalResult:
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
    return _EvalResult(eval_reward, eval_reward_std, oracle_reward, pct_oracle)


def train_a2c(
    args: TrainConfig, exp_manager: ExperimentManager, env_kwargs: dict[str, Any]
) -> None:
    """Train on NeuroGym env using episode-based A2C with full BPTT.

    Uses ActorCriticNet (matching the example repo architecture) for proper
    BPTT through each episode.
    Supports rnn, lstm, mpn, mpn-frozen.
    """
    algorithm = args.algorithm
    assert isinstance(algorithm, A2CConfig)
    seed_rngs(args.seed)
    # Single-threaded sequential RL with tiny nets: 1 thread is fastest and keeps
    # a job from oversubscribing its CPU slot (see the Condor env in sweep.py).
    torch.set_num_threads(1)
    print("=" * 60)
    print("Training with A2C + BPTT on NeuroGym")
    print("=" * 60)
    print(f"Code:       {Path(mpn_rl.__file__).parent}")
    print(f"Experiment: {exp_manager.experiment_name}")
    print(f"Directory:  {exp_manager.exp_dir}\n")

    device = get_device(args.device)
    print()

    def make_env() -> TrialEndWrapper:
        env = make_neurogym_env(args.env_name, **env_kwargs)
        for key in ("fail", "miss"):
            if key in env.unwrapped.rewards:
                env.unwrapped.rewards[key] = -1.0
        return TrialEndWrapper(env)

    # Build one env to get dims, then close it
    _tmp = make_env()
    assert _tmp.observation_space.shape is not None
    assert isinstance(_tmp.action_space, gymnasium.spaces.Discrete)
    input_dim = _tmp.observation_space.shape[0]
    action_dim = int(_tmp.action_space.n)
    _tmp.close()

    print(f"Environment:  {args.env_name}")
    print(f"Obs dim: {input_dim}, Action dim: {action_dim}")
    print(f"Model: {args.model.model_type.upper()}, hidden_dim={args.hidden_dim}")
    print(
        f"lr={args.learning_rate}, gamma={algorithm.gamma}, value_coef={algorithm.value_coef}"
    )
    print(f"total_frames={algorithm.total_frames}\n")

    model = ActorCriticNet(
        input_dim=input_dim,
        output_dim=action_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        random_proj_dim=args.random_proj_dim,
        input_noise_scale=args.input_noise_scale,
        **args.model.model_dump(),
    ).to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    env = make_env()
    ep_rewards: list[float] = []
    eval_rewards_history: list[float] = []
    total_frames = 0
    last_eval_episode = 0
    best_rolling_avg = -float("inf")
    _eval_rng = np.random.default_rng(seed=42)

    print("Starting training...")
    print("-" * 60)

    use_ep_limit = algorithm.num_episodes > 0
    pbar_total = algorithm.num_episodes if use_ep_limit else algorithm.total_frames
    pbar = tqdm.tqdm(
        total=pbar_total,
        desc="Episodes" if use_ep_limit else "Frames",
        unit="ep" if use_ep_limit else "fr",
        disable=not sys.stderr.isatty(),
    )

    episode = 0
    while (use_ep_limit and episode < algorithm.num_episodes) or (
        not use_ep_limit and total_frames < algorithm.total_frames
    ):
        obs, _ = env.reset(seed=random.randint(0, 10_000_000))
        state = None
        ep_reward = 0.0
        actor_loss = critic_loss = total_loss = None

        chunk_log_probs, chunk_values, chunk_rewards, chunk_dones, chunk_entropies = (
            [],
            [],
            [],
            [],
            [],
        )

        for step in range(algorithm.max_episode_steps):
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            policy_dist, value, state = model(obs_t, state)
            action = int(
                np.random.choice(
                    action_dim, p=policy_dist.detach().cpu().numpy().squeeze()
                )
            )
            log_prob = torch.log(policy_dist.squeeze(0)[action])
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_frames += 1
            ep_reward += reward

            chunk_log_probs.append(log_prob)
            chunk_values.append(value)
            chunk_rewards.append(reward)
            chunk_dones.append(float(done))
            chunk_entropies.append(
                -(policy_dist * torch.log(policy_dist + 1e-8)).sum(-1)
            )

            obs = next_obs

            chunk_full = (
                algorithm.tbptt_len > 0 and len(chunk_log_probs) == algorithm.tbptt_len
            )
            if chunk_full or done or step == algorithm.max_episode_steps - 1:
                with torch.no_grad():
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
                    _, next_value, _ = model(obs_t, state)
                    next_value = next_value.squeeze().item() * (1.0 - float(done))

                returns = _compute_returns_episode(
                    chunk_rewards, chunk_dones, next_value, algorithm.gamma
                )

                log_probs_t = torch.stack(chunk_log_probs)
                returns_t = torch.FloatTensor(returns).to(device)
                values_t = torch.cat(chunk_values).squeeze(-1)
                entropy = torch.stack(chunk_entropies).mean()

                advantages = returns_t - values_t.detach()
                if algorithm.normalize_advantages and advantages.std() > 1e-8:
                    advantages = (advantages - advantages.mean()) / advantages.std()

                actor_loss = -(log_probs_t * advantages).mean()
                critic_loss = F.mse_loss(values_t, returns_t.detach())
                total_loss = (
                    actor_loss
                    + algorithm.value_coef * critic_loss
                    - algorithm.entropy_coef * entropy
                )

                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

                # Detach state to cut gradient graph between chunks
                if isinstance(state, tuple):
                    state = tuple(s.detach() for s in state)
                elif isinstance(state, list):
                    state = [s.detach() for s in state]
                elif state is not None:
                    state = state.detach()

                (
                    chunk_log_probs,
                    chunk_values,
                    chunk_rewards,
                    chunk_dones,
                    chunk_entropies,
                ) = ([], [], [], [], [])

            if done:
                break

        ep_rewards.append(ep_reward)
        episode += 1
        pbar.update((episode if use_ep_limit else total_frames) - pbar.n)

        if episode - last_eval_episode >= algorithm.eval_every_n_episodes:
            last_eval_episode = episode
            eval_seed = int(_eval_rng.integers(0, 2**31))

            eval_result = _evaluate(
                model,
                make_env,
                args.env_name,
                algorithm.num_eval_episodes,
                algorithm.max_episode_steps,
                eval_seed,
                device,
            )

            avg_ep_reward = float(np.mean(ep_rewards[-100:])) if ep_rewards else 0.0

            last_actor_loss = actor_loss.item() if actor_loss is not None else 0.0
            last_critic_loss = critic_loss.item() if critic_loss is not None else 0.0

            exp_manager.append_metrics(
                _A2CTrainMetricRow(
                    frame=total_frames,
                    episode=episode,
                    loss=last_actor_loss,
                    critic_loss=last_critic_loss,
                    ep_reward=avg_ep_reward,
                    length=step + 1,
                ),
                _A2CEvalMetricRow(
                    reward=eval_result.reward,
                    reward_std=eval_result.reward_std,
                    oracle_reward=eval_result.oracle_reward,
                    pct_oracle=(
                        None
                        if math.isnan(eval_result.pct_oracle)
                        else eval_result.pct_oracle
                    ),
                ),
            )

            tqdm.tqdm.write(
                f"Frames {total_frames:7d} | ep {episode:6d} | "
                f"Eval: {eval_result.reward:7.2f} ± {eval_result.reward_std:5.2f} | "
                f"Oracle: {eval_result.pct_oracle:5.1f}% ({eval_result.oracle_reward:.1f}) | "
                f"Loss: {last_actor_loss:.4f}"
            )

            eval_rewards_history.append(eval_result.reward)
            rolling_avg = float(np.mean(eval_rewards_history[-30:]))
            if rolling_avg > best_rolling_avg:
                best_rolling_avg = rolling_avg
                exp_manager.save_model(
                    model,
                    optimizer=optimizer,
                    checkpoint_name="best_model.pt",
                    metadata={"episode": episode, "eval_reward": rolling_avg},
                )

    env.close()
    pbar.close()

    exp_manager.save_model(
        model,
        optimizer=optimizer,
        checkpoint_name="final_model.pt",
        metadata={"total_frames": algorithm.total_frames, "final": True},
    )

    print("\n" + "=" * 60)
    print("Training complete")
    print(f"Best rolling avg reward (last 30): {best_rolling_avg:.3f}")
    print(f"Results saved to: {exp_manager.exp_dir}")
    print("=" * 60)
