from typing import Any

import gymnasium
import numpy as np
import numpy.typing as npt
import torch

from mpn_rl.envs import make_neurogym_a2c_env
from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.train.a2c_common import NeurogymEvaluator, normalize_advantages


def test_normalize_advantages_is_zero_mean_unit_std() -> None:
    adv = torch.tensor([1.0, 2.0, 3.0, 4.0, 10.0])
    out = normalize_advantages(adv)
    assert torch.allclose(out.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(out.std(), torch.tensor(1.0), atol=1e-6)


def test_normalize_advantages_constant_maps_to_zero() -> None:
    adv = torch.full((5,), 3.0)
    out = normalize_advantages(adv)
    assert torch.allclose(out, torch.zeros_like(out))


def test_normalize_advantages_single_element_maps_to_zero() -> None:
    assert torch.allclose(normalize_advantages(torch.tensor([3.0])), torch.zeros(1))


class _TrialSpy(gymnasium.Wrapper[Any, Any, Any, Any]):
    def __init__(
        self, env: gymnasium.Env[Any, Any], log: list[npt.NDArray[Any]]
    ) -> None:
        super().__init__(env)
        self._log = log

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        unwrapped: Any = self.env.unwrapped
        self._log.append(np.asarray(unwrapped.ob).copy())
        return obs, info


def test_neurogym_evaluator_rolls_model_and_oracle_on_same_trials() -> None:
    task = "PerceptualDecisionMaking-v0"
    logs: list[list[npt.NDArray[Any]]] = []

    def make_env(seed: int | None = None) -> _TrialSpy:
        log: list[npt.NDArray[Any]] = []
        logs.append(log)
        return _TrialSpy(make_neurogym_a2c_env(task, {}, seed=seed), log)

    probe = make_neurogym_a2c_env(task, {})
    assert isinstance(probe.action_space, gymnasium.spaces.Discrete)
    assert probe.observation_space.shape is not None
    model = ActorCriticNet(
        obs_shape=probe.observation_space.shape,
        output_dim=int(probe.action_space.n),
        hidden_dim=8,
    )
    probe.close()

    evaluator = NeurogymEvaluator(
        make_env,  # type: ignore[arg-type]
        task,
        num_episodes=5,
        max_episode_steps=200,
        device=torch.device("cpu"),
        seed=42,
    )
    evaluator.evaluate(model)

    model_trials, oracle_trials = logs
    assert len(model_trials) == len(oracle_trials) == 5
    assert all(np.array_equal(m, o) for m, o in zip(model_trials, oracle_trials))
