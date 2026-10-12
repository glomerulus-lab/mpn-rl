import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation.

    gae_lambda=1.0 gives the Monte-Carlo advantage.
    gae_lambda=0.0 gives the one-step TD error.
    """
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(next_value)
    not_done = 1.0 - dones
    for t in reversed(range(rewards.shape[0])):
        delta = rewards[t] + (gamma * next_value * not_done[t]) - values[t]
        gae = (gamma * gae_lambda * not_done[t] * gae) + delta
        advantages[t] = gae
        next_value = values[t]
    critic_targets = advantages + values
    return advantages, critic_targets


def compute_monte_carlo_returns(
    rewards: list[float], dones: list[float], next_value: float, gamma: float
) -> list[float]:
    """List-based return computation matching the reference repo."""
    R = next_value
    returns: list[float] = []
    for t in reversed(range(len(rewards))):
        R = rewards[t] + gamma * R * (1 - dones[t])
        returns.insert(0, R)
    return returns


def normalize_advantages(advantages: torch.Tensor) -> torch.Tensor:
    if advantages.numel() <= 1:
        return torch.zeros_like(advantages)
    return (advantages - advantages.mean()) / (advantages.std() + 1e-8)
