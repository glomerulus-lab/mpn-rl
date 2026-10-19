import random
import sys
from typing import Any, NamedTuple

import gymnasium
import numpy as np
import torch
import torch.nn.functional as F
import tqdm

from mpn_rl.configs import A2CEpisodicConfig, TrainConfig
from mpn_rl.device import get_device
from mpn_rl.envs import TrialEndWrapper, make_neurogym_a2c_env
from mpn_rl.evaluation.actor_critic import NeurogymEvaluator
from mpn_rl.experiment import ExperimentManager, TrainMetricRow
from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.nn.recurrent_core import detach_recurrent_state
from mpn_rl.seeding import seed_rngs
from mpn_rl.train.advantages import (
    compute_monte_carlo_returns,
    normalize_advantages,
)


class A2CTrainMetricRow(TrainMetricRow):
    frame: int
    episode: int
    loss: float
    critic_loss: float
    ep_reward: float
    length: int


class A2CLosses(NamedTuple):
    actor: torch.Tensor
    critic: torch.Tensor
    total: torch.Tensor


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
    critic_loss = 0.5 * F.mse_loss(values, value_targets)
    total_loss = actor_loss + value_coef * critic_loss - entropy_coef * entropy
    return A2CLosses(actor_loss, critic_loss, total_loss)


def train_a2c_episodic(
    args: TrainConfig, exp_manager: ExperimentManager, env_kwargs: dict[str, Any]
) -> None:
    """Train on NeuroGym env using episode-based A2C with full BPTT.

    Uses ActorCriticNet (matching the example repo architecture) for proper
    BPTT through each episode.
    Supports rnn, lstm, mpn, mpn-frozen.
    """
    algorithm = args.algorithm
    assert isinstance(algorithm, A2CEpisodicConfig)
    seed_rngs(args.seed)
    # Single-threaded sequential RL with tiny nets: 1 thread is fastest and keeps
    # a job from oversubscribing its CPU slot (see the Condor env in sweep.py).
    torch.set_num_threads(1)
    device = get_device(args.device)

    def make_env(seed: int | None = None) -> TrialEndWrapper:
        return make_neurogym_a2c_env(args.env_name, env_kwargs, seed=seed)

    # Build one env to get dims, then close it
    _tmp = make_env()
    assert _tmp.observation_space.shape is not None
    assert isinstance(_tmp.action_space, gymnasium.spaces.Discrete)
    obs_shape = _tmp.observation_space.shape
    action_dim = int(_tmp.action_space.n)
    _tmp.close()

    exp_manager.log_training_start("Training with A2C + BPTT on NeuroGym")

    model = ActorCriticNet(
        obs_shape=obs_shape,
        output_dim=action_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        random_proj_dim=args.random_proj_dim,
        input_noise_scale=args.input_noise_scale,
        head_type=args.head_type,
        orthogonal_init=args.orthogonal_init,
        **args.model.model_dump(),
    ).to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )

    env = make_neurogym_a2c_env(args.env_name, env_kwargs, seed=args.seed)
    evaluator = NeurogymEvaluator(
        make_env,
        algorithm.num_eval_episodes,
        algorithm.max_episode_steps,
        device,
        seed=42,
    )
    ep_rewards: list[float] = []
    eval_rewards_history: list[float] = []
    total_frames = 0
    last_eval_episode = 0
    best_rolling_avg = -float("inf")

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
        losses: A2CLosses | None = None

        chunk_log_probs = []
        chunk_values = []
        chunk_rewards = []
        chunk_dones = []
        chunk_entropies = []

        for step in range(algorithm.max_episode_steps):
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            logits, value, state = model(obs_t, state)
            probs = torch.softmax(logits, dim=-1)
            action = int(
                np.random.choice(action_dim, p=probs.detach().cpu().numpy().squeeze())
            )
            cat = torch.distributions.Categorical(logits=logits.squeeze(0))
            log_prob = cat.log_prob(torch.tensor(action, device=logits.device))
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_frames += 1
            ep_reward += reward

            chunk_log_probs.append(log_prob)
            chunk_values.append(value)
            chunk_rewards.append(reward)
            chunk_dones.append(float(done))
            chunk_entropies.append(cat.entropy())

            obs = next_obs

            chunk_full = (
                algorithm.tbptt_len > 0 and len(chunk_log_probs) == algorithm.tbptt_len
            )
            if chunk_full or done or step == algorithm.max_episode_steps - 1:
                with torch.no_grad():
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
                    _, next_value, _ = model(obs_t, state)
                    next_value = next_value.squeeze().item() * (1.0 - float(done))

                returns = compute_monte_carlo_returns(
                    chunk_rewards, chunk_dones, next_value, algorithm.gamma
                )

                log_probs_t = torch.stack(chunk_log_probs)
                returns_t = torch.FloatTensor(returns).to(device)
                values_t = torch.cat(chunk_values).squeeze(-1)
                entropy = torch.stack(chunk_entropies).mean()

                advantages = returns_t - values_t.detach()
                if algorithm.normalize_advantages:
                    advantages = normalize_advantages(advantages)

                losses = compute_losses(
                    log_probs=log_probs_t,
                    advantages=advantages,
                    values=values_t,
                    value_targets=returns_t.detach(),
                    entropy=entropy,
                    value_coef=algorithm.value_coef,
                    entropy_coef=algorithm.entropy_coef,
                )

                optimizer.zero_grad()
                losses.total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

                # Detach state to cut gradient graph between chunks
                state = detach_recurrent_state(state)

                chunk_log_probs = []
                chunk_values = []
                chunk_rewards = []
                chunk_dones = []
                chunk_entropies = []

            if done:
                break

        ep_rewards.append(ep_reward)
        episode += 1
        pbar.update((episode if use_ep_limit else total_frames) - pbar.n)

        if episode - last_eval_episode >= algorithm.eval_every_n_episodes:
            last_eval_episode = episode
            eval_row = evaluator.evaluate(model)

            avg_ep_reward = float(np.mean(ep_rewards[-100:])) if ep_rewards else 0.0

            last_actor_loss = losses.actor.item() if losses is not None else 0.0
            last_critic_loss = losses.critic.item() if losses is not None else 0.0

            exp_manager.append_metrics(
                A2CTrainMetricRow(
                    frame=total_frames,
                    episode=episode,
                    loss=last_actor_loss,
                    critic_loss=last_critic_loss,
                    ep_reward=avg_ep_reward,
                    length=step + 1,
                ),
                eval_row,
            )

            tqdm.tqdm.write(
                f"Frames {total_frames:7d} | ep {episode:6d} | "
                f"Eval: {eval_row.reward:7.2f} ± {eval_row.reward_std:5.2f} | "
                f"Loss: {last_actor_loss:.4f}"
            )

            eval_rewards_history.append(eval_row.reward)
            rolling_avg = float(
                np.mean(eval_rewards_history[-algorithm.best_model_eval_window :])
            )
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

    exp_manager.log_training_completion(
        f"Best rolling avg reward (last {algorithm.best_model_eval_window}): "
        f"{best_rolling_avg:.3f}"
    )
