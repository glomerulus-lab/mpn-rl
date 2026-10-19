import math

import torch
from torch import nn

from mpn_rl.nn.init import layer_init


# The DQN "Nature CNN" encoder (Mnih et al., "Human-level control through deep
# reinforcement learning", Nature 2015). Implementation based on cleanrl:
# https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_lstm.py
#
# NB: cleanrl applies its orthogonal init unconditionally; here it is opt-in via
# orthogonal_init, which also covers the recurrent core and the actor/critic heads.
class GrayscaleImageEncoder(nn.Module):
    output_dim = 512

    def __init__(self, orthogonal_init: bool = False) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, self.output_dim),
            nn.ReLU(),
        )
        if orthogonal_init:
            for layer in self.network:
                if isinstance(layer, (nn.Conv2d, nn.Linear)):
                    layer_init(layer, math.sqrt(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.network(x / 255.0)
        return out
