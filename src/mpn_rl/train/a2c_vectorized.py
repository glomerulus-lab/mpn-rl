import sys
from collections import deque
from typing import Any, Callable, NamedTuple

import gymnasium
import numpy as np
import torch
import tqdm

from mpn_rl.configs import A2CVectorizedConfig, TrainConfig
from mpn_rl.device import get_device
from mpn_rl.envs import TrialEndWrapper, is_atari, make_a2c_env, make_neurogym_a2c_env
from mpn_rl.experiment import ExperimentManager
from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.nn.recurrent_core import (
    RecurrentState,
    detach_recurrent_state,
    reset_recurrent_state,
)
from mpn_rl.seeding import seed_rngs, spawn_seeds
from mpn_rl.train.a2c_common import (
    A2CLosses,
    A2CTrainMetricRow,
    AtariEvaluator,
    NeurogymEvaluator,
    compute_losses,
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


class A2CVectorizedTrainer:
    """Train on NeuroGym envs with vectorized, fixed-horizon A2C + GAE.

    Steps num_envs parallel envs, collecting num_steps-long rollouts that straddle
    episode boundaries (per-env hidden state reset via done-masking), and does one
    A2C update per rollout. Supports rnn, lstm, mpn, mpn-frozen.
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
        self.algorithm = args.algorithm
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

        self.n_steps = self.algorithm.num_steps
        self.batch = self.algorithm.num_envs * self.n_steps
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
            "Training with vectorized A2C + GAE on NeuroGym"
        )

        pbar = tqdm.tqdm(
            total=self.num_iterations, unit="it", disable=not sys.stderr.isatty()
        )

        for iteration in range(1, self.num_iterations + 1):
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
                    A2CTrainMetricRow(
                        frame=frame,
                        episode=self.episode,
                        loss=losses.actor.item(),
                        critic_loss=losses.critic.item(),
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
        buffer = RolloutBuffer()
        for _ in range(self.n_steps):
            dist, value, self.state = self.model(self.obs, self.state)
            cat = torch.distributions.Categorical(probs=dist)
            action = cat.sample()

            obs, reward, terminated, truncated, info = self.envs.step(
                action.cpu().numpy()
            )
            self.obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            # done drives the per-env state reset, and the vector env (Sync or Async)
            # autoresets on either flag, so both MUST be included. It also feeds GAE,
            # where lumping truncation in is the cleanrl-parity approximation (no value
            # bootstrap on truncated steps).
            done_np = np.logical_or(terminated, truncated)
            done = torch.as_tensor(done_np, dtype=torch.float32, device=self.device)

            buffer.append(
                log_prob=cat.log_prob(action),
                value=value.squeeze(-1),
                reward=torch.as_tensor(reward, dtype=torch.float32, device=self.device),
                done=done,
                entropy=cat.entropy(),
            )

            for fin in info.get("final_info", []):
                if fin is not None and "episode" in fin:
                    self.ep_rewards.append(float(fin["episode"]["r"]))
                    self.episode += 1
                    # Last completed episode's length, mirroring the episodic loop's
                    # `length` field (rather than a rolling mean over the window).
                    # For Atari this is in raw ALE frames (~frame_skip x agent steps):
                    # RecordEpisodeStatistics sits inside AtariPreprocessing's frame-skip
                    # loop, matching cleanrl's ppo_atari. Note the eval path
                    # (evaluation._run_episode) counts agent steps, so the two lengths
                    # differ by frame_skip for Atari -- don't compare them directly.
                    self.last_length = int(fin["episode"]["l"])

            self.state = reset_recurrent_state(self.state, done)
        return buffer.stack()

    def _update_from_rollout(self, rollout: Rollout) -> A2CLosses:
        with torch.no_grad():
            _, next_value, _ = self.model(self.obs, self.state)

        advantages, targets = compute_gae(
            rollout.rewards,
            rollout.values.detach(),
            rollout.dones,
            next_value.squeeze(-1),
            self.algorithm.gamma,
            self.algorithm.gae_lambda,
        )
        if self.algorithm.normalize_advantages:
            advantages = normalize_advantages(advantages)

        losses = compute_losses(
            log_probs=rollout.log_probs,
            advantages=advantages,
            values=rollout.values,
            value_targets=targets,
            entropy=rollout.entropies.mean(),
            value_coef=self.algorithm.value_coef,
            entropy_coef=self.algorithm.entropy_coef,
        )

        self.optimizer.zero_grad()
        losses.total.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
        self.optimizer.step()

        self.state = detach_recurrent_state(self.state)
        return losses


def train_a2c_vectorized(
    args: TrainConfig, exp_manager: ExperimentManager, env_kwargs: dict[str, Any]
) -> None:
    A2CVectorizedTrainer(args, exp_manager, env_kwargs).train()
