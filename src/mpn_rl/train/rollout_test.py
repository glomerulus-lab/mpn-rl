from typing import Any, Callable

import gymnasium
import numpy as np
import numpy.typing as npt
import pytest
import torch
from gymnasium.wrappers import RecordEpisodeStatistics  # type: ignore[attr-defined]

from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.train.rollout import (
    EpisodeStat,
    Rollout,
    collect_rollout,
    replay_rollout,
    select_rollout_envs,
)


class ScriptedEnv(gymnasium.Env[npt.NDArray[np.float32], np.int64]):
    def __init__(self, episodes: list[list[float]]) -> None:
        self.observation_space = gymnasium.spaces.Box(
            -np.inf, np.inf, (1,), dtype=np.float32
        )
        self.action_space = gymnasium.spaces.Discrete(2)
        self._episodes = iter(episodes)
        self._observations: list[float] = []
        self._step_index = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        self._observations = next(self._episodes)
        self._step_index = 0
        return np.array([self._observations[0]], dtype=np.float32), {}

    def step(
        self, action: np.int64
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        self._step_index += 1
        observation = np.array([self._observations[self._step_index]], dtype=np.float32)
        reward = 1.0
        on_last_observation = self._step_index == len(self._observations) - 1
        return observation, reward, on_last_observation, False, {}


def make_envs(*episodes: list[list[float]]) -> gymnasium.vector.SyncVectorEnv:
    # One argument per env, listing that env's episodes in order. An episode of k
    # observations runs k-1 steps: reset emits the first, each step emits the next,
    # and the step that emits the last one terminates. SyncVectorEnv then autoresets
    # that env by calling its reset() (sync_vector_env.py:151), which consumes the
    # next episode. So an n-step rollout reads n+1 observations per env, plus one
    # more episode per termination -- or one spare observation to avoid terminating.
    def make_env(
        env_episodes: list[list[float]],
    ) -> Callable[[], gymnasium.Env[Any, Any]]:
        return lambda: RecordEpisodeStatistics(ScriptedEnv(episodes=env_episodes))

    return gymnasium.vector.SyncVectorEnv(
        [make_env(env_episodes) for env_episodes in episodes]
    )


def make_model(
    envs: gymnasium.vector.SyncVectorEnv, model_type: str = "lstm"
) -> ActorCriticNet:
    assert envs.single_observation_space.shape is not None
    assert isinstance(envs.single_action_space, gymnasium.spaces.Discrete)
    torch.manual_seed(0)
    return ActorCriticNet(
        obs_shape=envs.single_observation_space.shape,
        output_dim=int(envs.single_action_space.n),
        hidden_dim=8,
        model_type=model_type,
    )


def test_collect_rollout_stacks_every_field_as_steps_by_envs() -> None:
    envs = make_envs(
        [[1.0, 2.0, 3.0, 4.0], [5.0]],
        [[1.0, 2.0, 3.0, 4.0], [5.0]],
    )
    obs, _ = envs.reset(seed=0)

    rollout, next_obs, _, _ = collect_rollout(
        model=make_model(envs),
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=None,
        num_steps=3,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )

    assert rollout.obs.shape == (3, 2, 1)
    assert rollout.actions.shape == (3, 2)
    assert rollout.log_probs.shape == (3, 2)
    assert rollout.values.shape == (3, 2)
    assert rollout.rewards.shape == (3, 2)
    assert rollout.dones.shape == (3, 2)
    assert next_obs.shape == (2, 1)


def test_collect_rollout_dones_record_the_termination_exiting_each_step() -> None:
    envs = make_envs(
        [[1.0, 2.0], [3.0, 4.0, 5.0]],
        [[10.0, 11.0, 12.0], [13.0]],
    )
    obs, _ = envs.reset(seed=0)

    rollout, _, _, _ = collect_rollout(
        model=make_model(envs),
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=None,
        num_steps=2,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )

    assert torch.equal(rollout.dones, torch.tensor([[1.0, 0.0], [0.0, 1.0]]))


def test_collect_rollout_returns_episode_stats_in_completion_order() -> None:
    envs = make_envs(
        [[1.0, 2.0], [3.0, 4.0, 5.0]],
        [[10.0, 11.0, 12.0], [13.0]],
    )
    obs, _ = envs.reset(seed=0)

    _, _, _, stats = collect_rollout(
        model=make_model(envs),
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=None,
        num_steps=2,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )

    assert stats == [EpisodeStat(1.0, 1), EpisodeStat(2.0, 2)]


def test_collect_rollout_next_obs_after_a_termination() -> None:
    envs = make_envs(
        [[10.0, 11.0], [12.0]],
        [[20.0, 21.0, 22.0]],
    )
    obs, _ = envs.reset(seed=0)

    _, next_obs, _, _ = collect_rollout(
        model=make_model(envs),
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=None,
        num_steps=1,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )

    assert torch.equal(next_obs, torch.tensor([[12.0], [21.0]]))


def test_collect_rollout_zeroes_state_only_for_envs_that_just_ended() -> None:
    envs = make_envs(
        [[10.0, 11.0], [12.0]],
        [[20.0, 21.0, 22.0]],
    )
    obs, _ = envs.reset(seed=0)

    _, _, state, _ = collect_rollout(
        model=make_model(envs, model_type="rnn"),
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=None,
        num_steps=1,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )

    assert isinstance(state, torch.Tensor)
    assert torch.count_nonzero(state[:, 0]) == 0
    assert torch.count_nonzero(state[:, 1]) > 0


def test_collect_rollout_tensors_carry_no_graph() -> None:
    envs = make_envs(
        [[1.0, 2.0, 3.0]],
        [[1.0, 2.0, 3.0]],
    )
    obs, _ = envs.reset(seed=0)

    rollout, _, _, _ = collect_rollout(
        model=make_model(envs),
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=None,
        num_steps=1,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )

    assert not rollout.log_probs.requires_grad
    assert not rollout.values.requires_grad
    assert not rollout.rewards.requires_grad
    assert not rollout.dones.requires_grad
    assert not rollout.obs.requires_grad
    assert not rollout.actions.requires_grad


def test_collect_rollout_obs_are_the_inputs_each_action_came_from() -> None:
    envs = make_envs(
        [[1.0, 2.0, 3.0, 4.0]],
        [[10.0, 20.0, 30.0, 40.0]],
    )
    obs, _ = envs.reset(seed=0)

    rollout, next_obs, _, _ = collect_rollout(
        model=make_model(envs),
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=None,
        num_steps=2,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )

    assert torch.equal(rollout.obs, torch.tensor([[[1.0], [10.0]], [[2.0], [20.0]]]))
    assert torch.equal(next_obs, torch.tensor([[3.0], [30.0]]))


def test_collect_rollout_initial_state_is_the_state_entering_the_rollout() -> None:
    envs = make_envs(
        [[1.0, 2.0, 3.0]],
        [[10.0, 20.0, 30.0]],
    )
    obs, _ = envs.reset(seed=0)

    rollout, _, _, _ = collect_rollout(
        model=make_model(envs, model_type="rnn"),
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=torch.ones(1, 2, 8),
        num_steps=1,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )

    assert isinstance(rollout.initial_state, torch.Tensor)
    assert torch.equal(rollout.initial_state, torch.ones(1, 2, 8))


@pytest.mark.parametrize("model_type", ["rnn", "lstm", "mpn"])
def test_replay_rollout_reproduces_collection_exactly(model_type: str) -> None:
    envs = make_envs(
        [[1.0, 2.0], [3.0, 4.0, 5.0]],
        [[10.0, 11.0, 12.0, 13.0]],
    )
    obs, _ = envs.reset(seed=0)
    model = make_model(envs, model_type=model_type)
    with torch.no_grad():
        _, _, state = model(torch.as_tensor(obs, dtype=torch.float32), None)

    rollout, _, _, _ = collect_rollout(
        model=model,
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=state,
        num_steps=2,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )
    assert torch.equal(rollout.dones, torch.tensor([[1.0, 0.0], [0.0, 0.0]]))

    replay = replay_rollout(model=model, rollout=rollout)

    assert torch.equal(replay.log_probs, rollout.log_probs)
    assert torch.equal(replay.values, rollout.values)


def test_replay_rollout_evaluates_under_current_parameters() -> None:
    envs = make_envs(
        [[1.0, 2.0], [3.0, 4.0, 5.0]],
        [[10.0, 11.0, 12.0, 13.0]],
    )
    obs, _ = envs.reset(seed=0)
    model = make_model(envs)

    rollout, _, _, _ = collect_rollout(
        model=model,
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=None,
        num_steps=2,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    replay = replay_rollout(model=model, rollout=rollout)

    assert not torch.equal(replay.log_probs, rollout.log_probs)
    assert not torch.equal(replay.values, rollout.values)


def test_replay_rollout_tensors_carry_the_graph() -> None:
    envs = make_envs(
        [[1.0, 2.0], [3.0, 4.0, 5.0]],
        [[10.0, 11.0, 12.0, 13.0]],
    )
    obs, _ = envs.reset(seed=0)
    model = make_model(envs)

    rollout, _, _, _ = collect_rollout(
        model=model,
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=None,
        num_steps=2,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )

    replay = replay_rollout(model=model, rollout=rollout)

    assert replay.log_probs.requires_grad
    assert replay.entropies.requires_grad
    assert replay.values.requires_grad


def test_collect_rollout_bootstraps_the_last_advantage_from_the_final_state() -> None:
    envs = make_envs([[0.0, 1.0, 2.0, 3.0, 4.0]], [[5.0, 6.0, 7.0, 8.0, 9.0]])
    obs, _ = envs.reset(seed=0)
    model = make_model(envs)

    rollout, next_obs, next_state, _ = collect_rollout(
        model=model,
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=None,
        num_steps=3,
        gamma=1.0,
        gae_lambda=0.0,
        device=torch.device("cpu"),
    )

    _, bootstrap, _ = model(next_obs, next_state)
    assert torch.equal(rollout.dones[-1], torch.zeros(2))
    assert torch.allclose(
        rollout.advantages[-1],
        rollout.rewards[-1] + bootstrap.squeeze(-1) - rollout.values[-1],
    )


def test_select_rollout_envs_takes_from_every_field() -> None:
    rollout = Rollout(
        initial_state=torch.tensor([[[51.0], [52.0], [53.0]]]),
        obs=torch.tensor([[[1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0]]]),
        actions=torch.tensor([[11, 12, 13], [14, 15, 16]]),
        log_probs=torch.tensor([[21.0, 22.0, 23.0], [24.0, 25.0, 26.0]]),
        values=torch.tensor([[31.0, 32.0, 33.0], [34.0, 35.0, 36.0]]),
        rewards=torch.tensor([[41.0, 42.0, 43.0], [44.0, 45.0, 46.0]]),
        dones=torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
        advantages=torch.tensor([[61.0, 62.0, 63.0], [64.0, 65.0, 66.0]]),
        targets=torch.tensor([[71.0, 72.0, 73.0], [74.0, 75.0, 76.0]]),
    )

    subset = select_rollout_envs(rollout, torch.tensor([2, 1]))

    assert isinstance(subset.initial_state, torch.Tensor)
    assert torch.equal(subset.initial_state, torch.tensor([[[53.0], [52.0]]]))
    assert torch.equal(subset.obs, torch.tensor([[[3.0], [2.0]], [[6.0], [5.0]]]))
    assert torch.equal(subset.actions, torch.tensor([[13, 12], [16, 15]]))
    assert torch.equal(subset.log_probs, torch.tensor([[23.0, 22.0], [26.0, 25.0]]))
    assert torch.equal(subset.values, torch.tensor([[33.0, 32.0], [36.0, 35.0]]))
    assert torch.equal(subset.rewards, torch.tensor([[43.0, 42.0], [46.0, 45.0]]))
    assert torch.equal(subset.dones, torch.tensor([[0.0, 1.0], [0.0, 0.0]]))
    assert torch.equal(subset.advantages, torch.tensor([[63.0, 62.0], [66.0, 65.0]]))
    assert torch.equal(subset.targets, torch.tensor([[73.0, 72.0], [76.0, 75.0]]))


def test_replay_rollout_log_probs_are_the_log_softmax_of_the_model_output() -> None:
    envs = make_envs([[0.0, 1.0, 2.0, 3.0, 4.0]], [[5.0, 6.0, 7.0, 8.0, 9.0]])
    obs, _ = envs.reset(seed=0)
    model = make_model(envs)

    rollout, _, _, _ = collect_rollout(
        model=model,
        envs=envs,
        obs=torch.as_tensor(obs, dtype=torch.float32),
        state=None,
        num_steps=2,
        gamma=0.99,
        gae_lambda=0.95,
        device=torch.device("cpu"),
    )
    replay = replay_rollout(model=model, rollout=rollout)

    logits, _, _ = model(rollout.obs[0], rollout.initial_state)
    expected = torch.log_softmax(logits, dim=-1).gather(
        -1, rollout.actions[0].unsqueeze(-1)
    )
    assert torch.allclose(replay.log_probs[0], expected.squeeze(-1))
