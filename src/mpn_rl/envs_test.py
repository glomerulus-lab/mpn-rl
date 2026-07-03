from typing import Any, cast

import numpy as np
import numpy.typing as npt

from mpn_rl.envs import TrialEndWrapper, make_neurogym_a2c_env


def _get_frames(env: TrialEndWrapper, n_steps: int) -> npt.NDArray[Any]:
    frames = []
    for _ in range(n_steps):
        obs, _, terminated, truncated, _ = cast(Any, env).step(0)
        frames.append(obs.copy())
        if terminated or truncated:
            env.reset()
    return np.array(frames)


def test_make_neurogym_a2c_env_seed_makes_trial_sequence_reproducible() -> None:
    for _ in range(128):
        env_a = make_neurogym_a2c_env("GoNogo-v0", {}, seed=1)
        env_b = make_neurogym_a2c_env("GoNogo-v0", {}, seed=1)
        env_a.reset()
        env_b.reset()
        assert np.array_equal(_get_frames(env_a, 20), _get_frames(env_b, 20))


def test_make_neurogym_a2c_env_different_seed_changes_trial_sequence() -> None:
    for _ in range(128):
        env_a = make_neurogym_a2c_env("GoNogo-v0", {}, seed=1)
        env_b = make_neurogym_a2c_env("GoNogo-v0", {}, seed=2)
        env_a.reset()
        env_b.reset()
        assert not np.array_equal(_get_frames(env_a, 15), _get_frames(env_b, 15))


def test_make_neurogym_a2c_env_explicit_reset_is_not_required() -> None:
    for _ in range(128):
        env_a = make_neurogym_a2c_env("GoNogo-v0", {}, seed=1)
        env_b = make_neurogym_a2c_env("GoNogo-v0", {}, seed=1)
        assert np.array_equal(_get_frames(env_a, 30), _get_frames(env_b, 30))
