import numpy as np
import pytest
import torch

from mpn_rl.envs import make_a2c_env
from mpn_rl.evaluation.actor_critic import evaluate_actorcritic
from mpn_rl.models.neurogym_oracle import GTOracle

# Min mean reward a correctly-playing oracle clears (10 episodes, seed 0). Most
# tasks give exactly 1.0; DualDelayMatchSample scores once per test window;
# the timing tasks are graded below 1.0 (best discrete step != continuous target).
ORACLE_CEILINGS = {
    "ContextDecisionMaking-v0": 1.0,
    "DelayComparison-v0": 1.0,
    "DelayMatchSample-v0": 1.0,
    "DelayMatchSampleDistractor1D-v0": 1.0,
    "DelayPairedAssociation-v0": 1.0,
    "DualDelayMatchSample-v0": 6.0,
    "GoNogo-v0": 1.0,
    "IntervalDiscrimination-v0": 1.0,
    "MotorTiming-v0": 0.8,
    "MultiSensoryIntegration-v0": 1.0,
    "OneTwoThreeGo-v0": 1.0,
    "PerceptualDecisionMaking-v0": 1.0,
    "PerceptualDecisionMakingDelayResponse-v0": 1.0,
    "ProbabilisticReasoning-v0": 1.0,
    "ReadySetGo-v0": 0.45,
}


@pytest.mark.parametrize("task,min_reward", list(ORACLE_CEILINGS.items()))
def test_oracle_clears_ceiling(task: str, min_reward: float) -> None:
    env = make_a2c_env(task, seed=0, training=False, env_kwargs={})
    rewards, _ = evaluate_actorcritic(GTOracle(env), env, 10, 500, torch.device("cpu"))
    env.close()  # type: ignore[no-untyped-call]
    assert float(np.mean(rewards)) >= min_reward - 1e-6


def test_gt_oracle_gives_the_ground_truth_action_a_zero_logit() -> None:
    env = make_a2c_env("GoNogo-v0", seed=0, training=False, env_kwargs={})
    obs, _ = env.reset(seed=0)
    oracle = GTOracle(env)
    ground_truth = int(env.unwrapped.gt_now)  # type: ignore[attr-defined]

    logits, _, _ = oracle(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), None)
    env.close()  # type: ignore[no-untyped-call]

    assert logits[0, ground_truth].item() == 0.0


def test_gt_oracle_gives_every_other_action_an_infinite_negative_logit() -> None:
    env = make_a2c_env("GoNogo-v0", seed=0, training=False, env_kwargs={})
    obs, _ = env.reset(seed=0)
    oracle = GTOracle(env)
    ground_truth = int(env.unwrapped.gt_now)  # type: ignore[attr-defined]

    logits, _, _ = oracle(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), None)
    env.close()  # type: ignore[no-untyped-call]

    others = [v for i, v in enumerate(logits[0].tolist()) if i != ground_truth]
    assert others == [-float("inf")] * len(others)
