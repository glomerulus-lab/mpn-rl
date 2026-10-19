from typing import Any

import gymnasium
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
        logits = torch.full((1, self._num_actions), -torch.inf, device=obs_t.device)
        logits[0, action] = 0.0
        return logits, torch.zeros(1, 1, device=obs_t.device), None
