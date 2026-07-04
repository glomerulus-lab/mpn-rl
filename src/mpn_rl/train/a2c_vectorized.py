import math
import sys
from collections import deque
from pathlib import Path
from typing import Any, Callable, NamedTuple

import gymnasium
import numpy as np
import torch
import tqdm

import mpn_rl
from mpn_rl.configs import A2CVectorizedConfig, TrainConfig
from mpn_rl.device import get_device
from mpn_rl.envs import TrialEndWrapper, make_neurogym_a2c_env
from mpn_rl.experiment import ExperimentManager
from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.nn.recurrent_core import detach_recurrent_state, reset_recurrent_state
from mpn_rl.seeding import seed_rngs
from mpn_rl.train.a2c_common import (
    A2CEvalMetricRow,
    A2CTrainMetricRow,
    compute_losses,
    evaluate_a2c_with_oracle,
    normalize_advantages,
)
from mpn_rl.train.advantages import compute_gae


class Rollout(NamedTuple):
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    entropies: torch.Tensor


class RolloutBuffer:
    def __init__(self) -> None:
        self.log_probs: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        self.rewards: list[torch.Tensor] = []
        self.dones: list[torch.Tensor] = []
        self.entropies: list[torch.Tensor] = []

    def append(
        self,
        *,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        entropy: torch.Tensor,
    ) -> None:
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)
        self.entropies.append(entropy)

    def stack(self) -> Rollout:
        return Rollout(
            log_probs=torch.stack(self.log_probs),
            values=torch.stack(self.values),
            rewards=torch.stack(self.rewards),
            dones=torch.stack(self.dones),
            entropies=torch.stack(self.entropies),
        )


def train_a2c_vectorized(
    args: TrainConfig, exp_manager: ExperimentManager, env_kwargs: dict[str, Any]
) -> None:
    """Train on NeuroGym envs with vectorized, fixed-horizon A2C + GAE.

    Steps num_envs parallel envs, collecting num_steps-long rollouts that straddle
    episode boundaries (per-env hidden state reset via done-masking), and does one
    A2C update per rollout. Supports rnn, lstm, mpn, mpn-frozen.
    """
    algorithm = args.algorithm
    assert isinstance(algorithm, A2CVectorizedConfig)
    seed_rngs(args.seed)
    torch.set_num_threads(1)
    print("=" * 60)
    print("Training with vectorized A2C + GAE on NeuroGym")
    print("=" * 60)
    print(f"Code:       {Path(mpn_rl.__file__).parent}")
    print(f"Experiment: {exp_manager.experiment_name}")
    print(f"Directory:  {exp_manager.exp_dir}\n")

    device = get_device(args.device)
    print()

    def make_env(seed: int | None = None) -> TrialEndWrapper:
        return make_neurogym_a2c_env(args.env_name, env_kwargs, seed=seed)

    def make_train_env(seed: int) -> Callable[[], gymnasium.Env[Any, Any]]:
        def thunk() -> gymnasium.Env[Any, Any]:
            return gymnasium.wrappers.RecordEpisodeStatistics(  # type: ignore[attr-defined]
                make_env(seed)
            )

        return thunk

    envs = gymnasium.vector.SyncVectorEnv(
        [make_train_env(args.seed + i) for i in range(algorithm.num_envs)]
    )
    assert envs.single_observation_space.shape is not None
    assert isinstance(envs.single_action_space, gymnasium.spaces.Discrete)
    input_dim = envs.single_observation_space.shape[0]
    action_dim = int(envs.single_action_space.n)

    n_envs = algorithm.num_envs
    n_steps = algorithm.num_steps
    batch = n_envs * n_steps
    num_iterations = algorithm.total_frames // batch

    print(f"Environment:  {args.env_name}")
    print(f"Obs dim: {input_dim}, Action dim: {action_dim}")
    print(f"Model: {args.model.model_type.upper()}, hidden_dim={args.hidden_dim}")
    print(
        f"lr={args.learning_rate}, gamma={algorithm.gamma}, "
        f"gae_lambda={algorithm.gae_lambda}, value_coef={algorithm.value_coef}"
    )
    print(f"num_envs={n_envs}, num_steps={n_steps}, batch={batch}")
    print(f"iterations={num_iterations} (frames={num_iterations * batch})\n")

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

    ep_rewards: deque[float] = deque(maxlen=100)
    eval_rewards_history: list[float] = []
    best_rolling_avg = -float("inf")
    episode = 0
    last_length = 0
    _eval_rng = np.random.default_rng(seed=42)

    obs, _ = envs.reset()
    obs = torch.as_tensor(obs, dtype=torch.float32, device=device)
    state = None

    print("Starting training...")
    print("-" * 60)
    pbar = tqdm.tqdm(total=num_iterations, unit="it", disable=not sys.stderr.isatty())

    for iteration in range(1, num_iterations + 1):
        buffer = RolloutBuffer()

        for _ in range(n_steps):
            dist, value, state = model(obs, state)
            cat = torch.distributions.Categorical(probs=dist)
            action = cat.sample()

            obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            obs = torch.as_tensor(obs, dtype=torch.float32, device=device)
            # NeuroGym only terminates; truncation (e.g. Atari time limits) would need
            # final_observation bootstrapping, not terminated-only masking -- trip here.
            assert not np.any(truncated)
            done = torch.as_tensor(terminated, dtype=torch.float32, device=device)

            buffer.append(
                log_prob=cat.log_prob(action),
                value=value.squeeze(-1),
                reward=torch.as_tensor(reward, dtype=torch.float32, device=device),
                done=done,
                entropy=cat.entropy(),
            )

            for fin in info.get("final_info", []):
                if fin is not None and "episode" in fin:
                    ep_rewards.append(float(fin["episode"]["r"]))
                    episode += 1
                    # Last completed episode's length, mirroring the episodic loop's
                    # `length` field (rather than a rolling mean over the window).
                    last_length = int(fin["episode"]["l"])

            state = reset_recurrent_state(state, done)

        with torch.no_grad():
            _, next_value, _ = model(obs, state)

        rollout = buffer.stack()
        advantages, targets = compute_gae(
            rollout.rewards,
            rollout.values.detach(),
            rollout.dones,
            next_value.squeeze(-1),
            algorithm.gamma,
            algorithm.gae_lambda,
        )
        if algorithm.normalize_advantages:
            advantages = normalize_advantages(advantages)

        losses = compute_losses(
            log_probs=rollout.log_probs,
            advantages=advantages,
            values=rollout.values,
            value_targets=targets,
            entropy=rollout.entropies.mean(),
            value_coef=algorithm.value_coef,
            entropy_coef=algorithm.entropy_coef,
        )

        optimizer.zero_grad()
        losses.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        state = detach_recurrent_state(state)
        pbar.update(1)

        if iteration % algorithm.eval_every_n_iters == 0 or iteration == num_iterations:
            frame = iteration * batch
            eval_seed = int(_eval_rng.integers(0, 2**31))
            result = evaluate_a2c_with_oracle(
                model,
                make_env,
                args.env_name,
                algorithm.num_eval_episodes,
                algorithm.eval_max_episode_steps,
                eval_seed,
                device,
            )
            avg_ep_reward = float(np.mean(ep_rewards)) if ep_rewards else 0.0

            exp_manager.append_metrics(
                A2CTrainMetricRow(
                    frame=frame,
                    episode=episode,
                    loss=losses.actor.item(),
                    critic_loss=losses.critic.item(),
                    ep_reward=avg_ep_reward,
                    length=last_length,
                ),
                A2CEvalMetricRow(
                    reward=result.reward,
                    reward_std=result.reward_std,
                    oracle_reward=result.oracle_reward,
                    pct_oracle=(
                        None if math.isnan(result.pct_oracle) else result.pct_oracle
                    ),
                ),
            )
            tqdm.tqdm.write(
                f"Frames {frame:8d} | it {iteration:5d} | "
                f"Eval: {result.reward:7.2f} ± {result.reward_std:5.2f} | "
                f"Oracle: {result.pct_oracle:5.1f}% ({result.oracle_reward:.1f}) | "
                f"Loss: {losses.actor.item():.4f}"
            )

            eval_rewards_history.append(result.reward)
            rolling_avg = float(
                np.mean(eval_rewards_history[-algorithm.best_model_eval_window :])
            )
            if rolling_avg > best_rolling_avg:
                best_rolling_avg = rolling_avg
                exp_manager.save_model(
                    model,
                    optimizer=optimizer,
                    checkpoint_name="best_model.pt",
                    metadata={"iteration": iteration, "eval_reward": rolling_avg},
                )

    envs.close()
    pbar.close()

    exp_manager.save_model(
        model,
        optimizer=optimizer,
        checkpoint_name="final_model.pt",
        metadata={"frames": num_iterations * batch, "final": True},
    )

    print("\n" + "=" * 60)
    print("Training complete")
    print(
        f"Best rolling avg reward (last {algorithm.best_model_eval_window}): "
        f"{best_rolling_avg:.3f}"
    )
    print(f"Results saved to: {exp_manager.exp_dir}")
    print("=" * 60)
