from typing import Any

import numpy as np
import numpy.typing as npt

from mpn_rl.envs import make_neurogym_env


def _get_frames(env: Any, n_steps: int) -> npt.NDArray[Any]:
    frames = []
    for _ in range(n_steps):
        obs, _, terminated, truncated, _ = env.step(0)
        frames.append(obs.copy())
        if terminated or truncated:
            env.reset()
    return np.array(frames)


def test_make_neurogym_env_seed_makes_trial_sequence_reproducible() -> None:
    for _ in range(128):
        env_a = make_neurogym_env("GoNogo-v0", seed=1)
        env_b = make_neurogym_env("GoNogo-v0", seed=1)
        env_a.reset()
        env_b.reset()
        assert np.array_equal(_get_frames(env_a, 20), _get_frames(env_b, 20))


def test_make_neurogym_env_different_seed_changes_trial_sequence() -> None:
    for _ in range(128):
        env_a = make_neurogym_env("GoNogo-v0", seed=1)
        env_b = make_neurogym_env("GoNogo-v0", seed=2)
        env_a.reset()
        env_b.reset()
        assert not np.array_equal(_get_frames(env_a, 15), _get_frames(env_b, 15))


def test_make_neurogym_env_explicit_reset_is_not_required() -> None:
    for _ in range(128):
        env_a = make_neurogym_env("GoNogo-v0", seed=1)
        env_b = make_neurogym_env("GoNogo-v0", seed=1)
        assert np.array_equal(_get_frames(env_a, 30), _get_frames(env_b, 30))
