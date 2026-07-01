import numpy as np
import torch
from torch import nn


def _layer_init(
    layer: nn.Conv2d | nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0
) -> nn.Conv2d | nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    assert layer.bias is not None
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


# The DQN "Nature CNN" encoder (Mnih et al., "Human-level control through deep
# reinforcement learning", Nature 2015). Implementation based on cleanrl:
# https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_lstm.py
#
# NB: cleanrl applies this orthogonal init across its whole agent; we currently only
# apply it in this encoder. No other component in this repo uses orthogonal init.
class GrayscaleImageEncoder(nn.Module):
    output_dim = 512

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            _layer_init(nn.Conv2d(1, 32, 8, stride=4)),
            nn.ReLU(),
            _layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            _layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
            _layer_init(nn.Linear(64 * 7 * 7, self.output_dim)),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.network(x / 255.0)
        return out
