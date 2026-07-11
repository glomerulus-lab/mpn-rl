"""
Oracle agents for NeuroGym environments.

Each oracle reads env.gt_now (the ground-truth action supplied by the
neurogym task) at every step.  This gives optimal behaviour for all 15
paper environments:

  - Choice tasks (GoNogo, PDM, DMS, etc.): gt_now = correct action during the
    decision window, 0 (fixate) elsewhere.
  - Timing tasks (ReadySetGo, MotorTiming, OneTwoThreeGo): gt_now = 1 at the
    single step that maximises reward, 0 at every other step.
  - Multi-decision tasks (DualDelayMatchSample, DMSD1D): gt_now is correct for
    each test window.

Usage
-----
    env = make_a2c_env("GoNogo-v0", seed=0, training=False, env_kwargs={})
    rewards, _ = evaluate_actorcritic(GTOracle(env), env, 100, 500, device)
    pct = eval_reward / float(np.mean(rewards)) * 100
"""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np
import torch


class GTOracle(torch.nn.Module):
    """Optimal policy for neurogym TrialEnvs: plays env.gt_now every step.

    Bound to the env it rolls on so it can be passed to evaluate_actorcritic like
    any learned policy. It ignores the observation and reads the ground-truth
    action from ``env.gt_now`` (0 = fixate/hold outside the response window, the
    correct discrete action inside it).
    """

    def __init__(self, env: gymnasium.Env[Any, Any]) -> None:
        super().__init__()
        self._env = env
        assert isinstance(env.action_space, gymnasium.spaces.Discrete)
        self._num_actions = int(env.action_space.n)

    def forward(
        self, obs_t: torch.Tensor, state: Any
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        assert obs_t.shape[0] == 1, "GTOracle is bound to one env; batch must be 1"
        action = int(self._env.unwrapped.gt_now)  # type: ignore[attr-defined]
        dist = torch.zeros(1, self._num_actions, device=obs_t.device)
        dist[0, action] = 1.0
        return dist, torch.zeros(1, 1, device=obs_t.device), None


if __name__ == "__main__":
    # Quick sanity check across all paper environments.
    from mpn_rl.envs import make_a2c_env
    from mpn_rl.evaluation import evaluate_actorcritic

    PAPER_ENVS = [
        "ContextDecisionMaking-v0",
        "DelayComparison-v0",
        "DelayMatchSample-v0",
        "DelayMatchSampleDistractor1D-v0",
        "DelayPairedAssociation-v0",
        "DualDelayMatchSample-v0",
        "GoNogo-v0",
        "IntervalDiscrimination-v0",
        "MotorTiming-v0",
        "MultiSensoryIntegration-v0",
        "OneTwoThreeGo-v0",
        "PerceptualDecisionMaking-v0",
        "PerceptualDecisionMakingDelayResponse-v0",
        "ProbabilisticReasoning-v0",
        "ReadySetGo-v0",
    ]

    print(f"{'Environment':<45} {'Oracle Reward':>14}")
    print("-" * 62)
    for env_name in PAPER_ENVS:
        env = make_a2c_env(env_name, seed=42, training=False, env_kwargs={})
        rewards, _ = evaluate_actorcritic(
            GTOracle(env), env, 200, 10_000, torch.device("cpu")
        )
        env.close()
        print(f"{env_name:<45} {float(np.mean(rewards)):>14.3f}")
