import sys
from collections import deque
from typing import Any, Callable, NamedTuple

import gymnasium
import numpy as np
import torch
import torch.nn.functional as F
import tqdm

from mpn_rl.configs import A2CVectorizedConfig, PPOConfig, TrainConfig
from mpn_rl.device import get_device
from mpn_rl.envs import TrialEndWrapper, is_atari, make_a2c_env, make_neurogym_a2c_env
from mpn_rl.evaluation.actor_critic import AtariEvaluator, NeurogymEvaluator
from mpn_rl.experiment import ExperimentManager, TrainMetricRow
from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.nn.recurrent_core import RecurrentState
from mpn_rl.seeding import seed_rngs, spawn_seeds
from mpn_rl.train.advantages import normalize_advantages
from mpn_rl.train.rollout import (
    Rollout,
    collect_rollout,
    replay_rollout,
    select_rollout_envs,
)


class PPOTrainMetricRow(TrainMetricRow):
    frame: int
    episode: int
    loss: float
    critic_loss: float
    entropy: float
    approx_kl: float
    policy_clipfrac: float
    value_clipfrac: float
    explained_variance: float
    learning_rate: float
    ep_reward: float
    length: int


class MinibatchLosses(NamedTuple):
    actor: torch.Tensor
    critic: torch.Tensor
    total: torch.Tensor
    entropy: torch.Tensor
    approx_kl: torch.Tensor
    policy_clipfrac: torch.Tensor
    value_clipfrac: torch.Tensor


class PPOUpdate(NamedTuple):
    actor: torch.Tensor
    critic: torch.Tensor
    total: torch.Tensor
    entropy: torch.Tensor
    approx_kl: torch.Tensor
    policy_clipfrac: torch.Tensor
    value_clipfrac: torch.Tensor
    explained_variance: torch.Tensor

    @classmethod
    def from_minibatches(
        cls, minibatches: list[MinibatchLosses], rollout: Rollout
    ) -> "PPOUpdate":
        last = minibatches[-1]
        return cls(
            actor=last.actor,
            critic=last.critic,
            total=last.total,
            entropy=torch.stack(
                [minibatch.entropy for minibatch in minibatches]
            ).mean(),
            approx_kl=last.approx_kl,
            policy_clipfrac=torch.stack(
                [minibatch.policy_clipfrac for minibatch in minibatches]
            ).mean(),
            value_clipfrac=torch.stack(
                [minibatch.value_clipfrac for minibatch in minibatches]
            ).mean(),
            explained_variance=compute_explained_variance(
                rollout.values, rollout.targets
            ),
        )


def compute_losses(
    *,
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    values: torch.Tensor,
    old_values: torch.Tensor,
    value_targets: torch.Tensor,
    entropy: torch.Tensor,
    value_coef: float,
    entropy_coef: float,
    policy_clip_coef: float,
    value_clip_coef: float | None,
) -> MinibatchLosses:
    logratio = log_probs - old_log_probs
    ratio = logratio.exp()
    unclipped_actor_loss = -advantages * ratio
    clipped_actor_loss = -advantages * ratio.clamp(
        1 - policy_clip_coef, 1 + policy_clip_coef
    )
    actor_loss = torch.max(unclipped_actor_loss, clipped_actor_loss).mean()
    if value_clip_coef is None:
        critic_loss = 0.5 * F.mse_loss(values, value_targets)
    else:
        clipped_values = old_values + (values - old_values).clamp(
            -value_clip_coef, value_clip_coef
        )
        unclipped_critic_loss = (values - value_targets) ** 2
        clipped_critic_loss = (clipped_values - value_targets) ** 2
        critic_loss = 0.5 * torch.max(unclipped_critic_loss, clipped_critic_loss).mean()
    total_loss = actor_loss + value_coef * critic_loss - entropy_coef * entropy
    with torch.no_grad():
        approx_kl = ((ratio - 1) - logratio).mean()
        policy_clipfrac = ((ratio - 1.0).abs() > policy_clip_coef).float().mean()
        value_clipfrac = (
            torch.zeros((), device=values.device)
            if value_clip_coef is None
            else ((values - old_values).abs() > value_clip_coef).float().mean()
        )
    return MinibatchLosses(
        actor_loss,
        critic_loss,
        total_loss,
        entropy,
        approx_kl,
        policy_clipfrac,
        value_clipfrac,
    )


def compute_explained_variance(
    values: torch.Tensor, value_targets: torch.Tensor
) -> torch.Tensor:
    target_variance = value_targets.var(correction=0)
    if target_variance == 0:
        return torch.zeros_like(target_variance)
    return 1 - (value_targets - values).var(correction=0) / target_variance


def annealed_learning_rate(
    base_lr: float, iteration: int, num_iterations: int
) -> float:
    return base_lr * (1.0 - (iteration - 1) / num_iterations)


class PPOTrainer:
    """Train on NeuroGym envs with vectorized, fixed-horizon A2C + GAE.

    Steps num_envs parallel envs, collecting num_steps-long rollouts that straddle
    episode boundaries (per-env hidden state reset via done-masking). Supports
    rnn, lstm, mpn, mpn-frozen.
    """

    def __init__(
        self,
        args: TrainConfig,
        exp_manager: ExperimentManager,
        env_kwargs: dict[str, Any],
    ) -> None:
        self.args = args
        self.exp_manager = exp_manager
        self.env_kwargs = env_kwargs
        assert isinstance(args.algorithm, A2CVectorizedConfig)
        self.algorithm = (
            args.algorithm
            if isinstance(args.algorithm, PPOConfig)
            else PPOConfig.from_a2c_vectorized_config(args.algorithm)
        )
        seed_rngs(args.seed)
        torch.set_num_threads(1)
        self.device = get_device(args.device)

        def make_env(seed: int | None = None) -> TrialEndWrapper:
            return make_neurogym_a2c_env(args.env_name, env_kwargs, seed=seed)

        def make_train_env(seed: int) -> Callable[[], gymnasium.Env[Any, Any]]:
            def thunk() -> gymnasium.Env[Any, Any]:
                return make_a2c_env(
                    args.env_name, seed=seed, training=True, env_kwargs=env_kwargs
                )

            return thunk

        env_thunks = [
            make_train_env(s) for s in spawn_seeds(args.seed, self.algorithm.num_envs)
        ]
        # Atari stepping (ALE emulation + 84x84 preprocessing) dominates wall-clock, so
        # run each env in its own subprocess. NeuroGym obs are tiny vectors and stepping
        # is cheap, so IPC overhead would only make async slower -- keep those in-process.
        self.envs: gymnasium.vector.VectorEnv
        if is_atari(args.env_name):
            self.envs = gymnasium.vector.AsyncVectorEnv(env_thunks)
        else:
            self.envs = gymnasium.vector.SyncVectorEnv(env_thunks)
        assert self.envs.single_observation_space.shape is not None
        assert isinstance(self.envs.single_action_space, gymnasium.spaces.Discrete)
        obs_shape = self.envs.single_observation_space.shape
        action_dim = int(self.envs.single_action_space.n)

        self.minibatch_rng = torch.Generator().manual_seed(args.seed)
        self.envs_per_minibatch = (
            self.algorithm.num_envs // self.algorithm.num_minibatches
        )

        self.num_steps = self.algorithm.num_steps
        self.batch = self.algorithm.num_envs * self.num_steps
        self.num_iterations = self.algorithm.total_frames // self.batch

        self.model = ActorCriticNet(
            obs_shape=obs_shape,
            output_dim=action_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            random_proj_dim=args.random_proj_dim,
            input_noise_scale=args.input_noise_scale,
            **args.model.model_dump(),
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

        self.evaluator: NeurogymEvaluator | AtariEvaluator
        if is_atari(args.env_name):
            self.evaluator = AtariEvaluator(
                args.env_name,
                self.algorithm.num_eval_episodes,
                self.algorithm.eval_max_episode_steps,
                self.device,
                seed=42,
            )
        else:
            self.evaluator = NeurogymEvaluator(
                make_env,
                self.algorithm.num_eval_episodes,
                self.algorithm.eval_max_episode_steps,
                self.device,
                seed=42,
            )

        self.ep_rewards: deque[float] = deque(maxlen=100)
        self.eval_rewards_history: list[float] = []
        self.best_rolling_avg = -float("inf")
        self.episode = 0
        self.last_length = 0

        obs, _ = self.envs.reset()
        self.obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        self.state: RecurrentState = None

    def train(self) -> None:
        self.exp_manager.log_training_start(
            f"Training with {self.args.algorithm.algorithm} + GAE"
        )

        pbar = tqdm.tqdm(
            total=self.num_iterations, unit="it", disable=not sys.stderr.isatty()
        )

        for iteration in range(1, self.num_iterations + 1):
            if self.algorithm.anneal_lr:
                learning_rate = annealed_learning_rate(
                    self.args.learning_rate, iteration, self.num_iterations
                )
                for group in self.optimizer.param_groups:
                    group["lr"] = learning_rate

            rollout = self._collect_rollout()
            losses = self._update_from_rollout(rollout)
            pbar.update(1)

            if (
                iteration % self.algorithm.eval_every_n_iters == 0
                or iteration == self.num_iterations
            ):
                frame = iteration * self.batch
                eval_row = self.evaluator.evaluate(self.model)
                avg_ep_reward = (
                    float(np.mean(self.ep_rewards)) if self.ep_rewards else 0.0
                )

                self.exp_manager.append_metrics(
                    PPOTrainMetricRow(
                        frame=frame,
                        episode=self.episode,
                        loss=losses.actor.item(),
                        critic_loss=losses.critic.item(),
                        entropy=losses.entropy.item(),
                        approx_kl=losses.approx_kl.item(),
                        policy_clipfrac=losses.policy_clipfrac.item(),
                        value_clipfrac=losses.value_clipfrac.item(),
                        explained_variance=losses.explained_variance.item(),
                        learning_rate=float(self.optimizer.param_groups[0]["lr"]),
                        ep_reward=avg_ep_reward,
                        length=self.last_length,
                    ),
                    eval_row,
                )
                tqdm.tqdm.write(
                    f"Frames {frame:8d} | it {iteration:5d} | "
                    f"Eval: {eval_row.reward:7.2f} ± {eval_row.reward_std:5.2f} | "
                    f"Loss: {losses.actor.item():.4f}"
                )

                self.eval_rewards_history.append(eval_row.reward)
                rolling_avg = float(
                    np.mean(
                        self.eval_rewards_history[
                            -self.algorithm.best_model_eval_window :
                        ]
                    )
                )
                if rolling_avg > self.best_rolling_avg:
                    self.best_rolling_avg = rolling_avg
                    self.exp_manager.save_model(
                        self.model,
                        optimizer=self.optimizer,
                        checkpoint_name="best_model.pt",
                        metadata={"iteration": iteration, "eval_reward": rolling_avg},
                    )

        self.envs.close()
        pbar.close()

        self.exp_manager.save_model(
            self.model,
            optimizer=self.optimizer,
            checkpoint_name="final_model.pt",
            metadata={"frames": self.num_iterations * self.batch, "final": True},
        )
        self.exp_manager.log_training_completion(
            f"Best rolling avg reward (last {self.algorithm.best_model_eval_window}): "
            f"{self.best_rolling_avg:.3f}"
        )

    def _collect_rollout(self) -> Rollout:
        rollout, self.obs, self.state, episode_stats = collect_rollout(
            model=self.model,
            envs=self.envs,
            obs=self.obs,
            state=self.state,
            num_steps=self.num_steps,
            gamma=self.algorithm.gamma,
            gae_lambda=self.algorithm.gae_lambda,
            device=self.device,
        )
        for stat in episode_stats:
            self.ep_rewards.append(stat.reward)
            self.episode += 1
            # Last completed episode's length, mirroring the episodic loop's
            # `length` field (rather than a rolling mean over the window).
            # For Atari this is in raw ALE frames (~frame_skip x agent steps):
            # RecordEpisodeStatistics sits inside AtariPreprocessing's frame-skip
            # loop, matching cleanrl's ppo_atari. Note the eval path
            # (evaluation._run_episode) counts agent steps, so the two lengths
            # differ by frame_skip for Atari -- don't compare them directly.
            self.last_length = stat.length
        return rollout

    def _update_from_rollout(self, rollout: Rollout) -> PPOUpdate:
        minibatch_losses: list[MinibatchLosses] = []
        for _ in range(self.algorithm.update_epochs):
            shuffled_env_indices = torch.randperm(
                self.algorithm.num_envs, generator=self.minibatch_rng
            )
            for start in range(0, self.algorithm.num_envs, self.envs_per_minibatch):
                env_indices = shuffled_env_indices[
                    start : start + self.envs_per_minibatch
                ]
                minibatch_rollout = select_rollout_envs(rollout, env_indices)
                minibatch_advantages = minibatch_rollout.advantages
                if self.algorithm.normalize_advantages:
                    minibatch_advantages = normalize_advantages(minibatch_advantages)

                replay = replay_rollout(model=self.model, rollout=minibatch_rollout)

                losses = compute_losses(
                    log_probs=replay.log_probs,
                    old_log_probs=minibatch_rollout.log_probs,
                    advantages=minibatch_advantages,
                    values=replay.values,
                    old_values=minibatch_rollout.values,
                    value_targets=minibatch_rollout.targets,
                    entropy=replay.entropies.mean(),
                    value_coef=self.algorithm.value_coef,
                    entropy_coef=self.algorithm.entropy_coef,
                    policy_clip_coef=self.algorithm.policy_clip_coef,
                    value_clip_coef=self.algorithm.value_clip_coef,
                )
                minibatch_losses.append(losses)

                self.optimizer.zero_grad()
                losses.total.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.args.grad_clip
                )
                self.optimizer.step()

        return PPOUpdate.from_minibatches(minibatch_losses, rollout)


def train_ppo(
    args: TrainConfig, exp_manager: ExperimentManager, env_kwargs: dict[str, Any]
) -> None:
    PPOTrainer(args, exp_manager, env_kwargs).train()
