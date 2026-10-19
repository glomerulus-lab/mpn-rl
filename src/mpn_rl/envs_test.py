from typing import Any

import numpy as np
import numpy.typing as npt

import torch

from mpn_rl.envs import (
    load_model_from_config,
    make_a2c_env,
    make_atari_env,
    make_neurogym_env,
)
from mpn_rl.models.supervised import SupervisedNet


def _get_frames(env: Any, actions: list[int]) -> npt.NDArray[Any]:
    frames = []
    for action in actions:
        obs, _, terminated, truncated, _ = env.step(action)
        frames.append(np.asarray(obs).copy())
        if terminated or truncated:
            env.reset()
    return np.array(frames)


def test_make_neurogym_env_seed_makes_trial_sequence_reproducible() -> None:
    for _ in range(128):
        env_a = make_neurogym_env("GoNogo-v0", seed=1)
        env_b = make_neurogym_env("GoNogo-v0", seed=1)
        env_a.reset()
        env_b.reset()
        assert np.array_equal(
            _get_frames(env_a, [0] * 20), _get_frames(env_b, [0] * 20)
        )


def test_make_neurogym_env_different_seed_changes_trial_sequence() -> None:
    for _ in range(128):
        env_a = make_neurogym_env("GoNogo-v0", seed=1)
        env_b = make_neurogym_env("GoNogo-v0", seed=2)
        env_a.reset()
        env_b.reset()
        assert not np.array_equal(
            _get_frames(env_a, [0] * 15), _get_frames(env_b, [0] * 15)
        )


def test_make_neurogym_env_explicit_reset_is_not_required() -> None:
    for _ in range(128):
        env_a = make_neurogym_env("GoNogo-v0", seed=1)
        env_b = make_neurogym_env("GoNogo-v0", seed=1)
        assert np.array_equal(
            _get_frames(env_a, [0] * 30), _get_frames(env_b, [0] * 30)
        )


def test_make_atari_env_produces_grayscale_frame_observations() -> None:
    env = make_atari_env("ALE/Pong-v5", training=True)
    assert env.observation_space.shape == (1, 84, 84)
    obs, _ = env.reset(seed=0)
    assert np.asarray(obs).shape == (1, 84, 84)
    assert np.asarray(obs).dtype == np.uint8
    obs, _, _, _, _ = env.step(env.action_space.sample())
    assert np.asarray(obs).shape == (1, 84, 84)


def test_make_atari_env_seed_makes_trajectory_reproducible() -> None:
    actions = [1, 2, 3, 4, 5]
    env_a = make_atari_env("ALE/Pong-v5", seed=1, training=False)
    env_b = make_atari_env("ALE/Pong-v5", seed=1, training=False)
    env_a.reset()
    env_b.reset()
    assert np.array_equal(_get_frames(env_a, actions), _get_frames(env_b, actions))


def test_make_atari_env_different_seed_changes_trajectory() -> None:
    actions = [5, 4, 3, 2, 1]
    env_a = make_atari_env("ALE/Pong-v5", seed=1, training=False)
    env_b = make_atari_env("ALE/Pong-v5", seed=2, training=False)
    env_a.reset()
    env_b.reset()
    assert not np.array_equal(_get_frames(env_a, actions), _get_frames(env_b, actions))


def test_make_atari_env_explicit_reset_is_not_required() -> None:
    actions = [1, 2, 3, 4, 5]
    env_a = make_atari_env("ALE/Pong-v5", seed=1, training=False)
    env_b = make_atari_env("ALE/Pong-v5", seed=1, training=False)
    assert np.array_equal(_get_frames(env_a, actions), _get_frames(env_b, actions))


def test_make_atari_env_training_records_unclipped_episode_return() -> None:
    # Assault's raw rewards exceed 1, so the recorded return only beats the sum of the
    # sign-clipped step rewards if RecordEpisodeStatistics sits inside the clip.
    env = make_atari_env("ALE/Assault-v5", seed=0, training=True)
    env.reset(seed=0)
    clipped_sum = 0.0
    for _ in range(5000):
        _, reward, _, _, info = env.step(1)
        clipped_sum += float(reward)
        if "episode" in info:
            assert info["episode"]["r"][0] > clipped_sum
            return
    raise AssertionError("training env never recorded episode stats")


def test_make_atari_env_eval_reward_is_unclipped() -> None:
    # Assault scores a raw reward > 1 within a few FIRE steps (Pong's ±1 would hide
    # the clip), so this confirms the eval env passes rewards through unclipped.
    env = make_atari_env("ALE/Assault-v5", seed=0, training=False)
    env.reset(seed=0)
    rewards = [float(env.step(1)[1]) for _ in range(10)]
    assert max(abs(r) for r in rewards) > 1


def test_make_atari_env_training_clips_reward_to_sign() -> None:
    env = make_atari_env("ALE/Assault-v5", seed=0, training=True)
    env.reset(seed=0)
    rewards = [float(env.step(1)[1]) for _ in range(10)]
    assert any(r != 0 for r in rewards)  # a >1 raw reward occurred (see eval test)
    assert all(r in (-1.0, 0.0, 1.0) for r in rewards)


def test_make_atari_env_skips_fire_reset_on_non_fire_game() -> None:
    # Freeway's actions are NOOP/UP/DOWN (no FIRE), so FireResetEnv must be skipped —
    # else its `meanings[1] == "FIRE"` assert would crash construction.
    env = make_atari_env("ALE/Freeway-v5", seed=0, training=True)
    assert env.observation_space.shape == (1, 84, 84)
    env.step(0)


def _first_episode_info(
    env: Any, action: int = 0, max_steps: int = 200
) -> dict[str, Any]:
    for _ in range(max_steps):
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            assert isinstance(info, dict)
            return info
    raise AssertionError("env did not terminate an episode")


def test_make_a2c_env_neurogym_training_records_episode_stats() -> None:
    env = make_a2c_env("GoNogo-v0", seed=0, training=True, env_kwargs={})
    env.reset(seed=0)
    assert "episode" in _first_episode_info(env)


def test_make_a2c_env_neurogym_eval_omits_episode_stats() -> None:
    env = make_a2c_env("GoNogo-v0", seed=0, training=False, env_kwargs={})
    env.reset(seed=0)
    assert "episode" not in _first_episode_info(env)


def test_make_a2c_env_dispatches_atari_by_name() -> None:
    env = make_a2c_env("ALE/Pong-v5", seed=0, training=False, env_kwargs={})
    assert env.observation_space.shape == (1, 84, 84)


def test_make_a2c_env_dispatches_neurogym_by_name() -> None:
    env = make_a2c_env("GoNogo-v0", seed=0, training=False, env_kwargs={})
    shape = env.observation_space.shape
    assert shape is not None and len(shape) == 1


def test_load_model_from_config_builds_the_requested_head() -> None:
    model = load_model_from_config(  # type: ignore[no-untyped-call]
        {"env_name": "GoNogo-v0", "hidden_dim": 8, "head_type": "shallow"},
        torch.device("cpu"),
    )

    assert model.actor.state_dict()["weight"].shape[1] == 8


def test_load_model_from_config_defaults_to_the_deep_head() -> None:
    model = load_model_from_config(  # type: ignore[no-untyped-call]
        {"env_name": "GoNogo-v0", "hidden_dim": 8}, torch.device("cpu")
    )

    assert model.actor.state_dict()["0.weight"].shape[1] == 64


def test_load_model_from_config_builds_a_supervised_model() -> None:
    model = load_model_from_config(  # type: ignore[no-untyped-call]
        {"env_name": "GoNogo-v0", "hidden_dim": 8, "algorithm": "supervised"},
        torch.device("cpu"),
    )

    assert isinstance(model, SupervisedNet)
