"""Actor-critic network for episode-based A2C training."""

from typing import Literal

import torch
import torch.nn as nn

from mpn_rl.nn.init import layer_init
from mpn_rl.nn.recurrent_core import RecurrentCore


class ActorCriticNet(nn.Module):
    """Actor-critic network matching the reference A2C architecture.

    Structure:
        RecurrentCore (optional input projection → RNN / LSTM / MPN)
          → postprocessor: Linear(hidden_dim, 64) + ReLU
          → actor:  Linear(64, 64) → Linear(64, output_dim)
          → critic: Linear(64, 64) → Linear(64, 1)

    forward(x, state) → (logits, value, new_state)
        x:     (batch, input_dim) for vector obs, (batch, 1, 84, 84) for images
        state: core recurrent state (None to reset). For rnn it is the hidden
               tensor, for lstm the (h, c) tuple, for mpn a list of M matrices.
    """

    def __init__(
        self,
        obs_shape: tuple[int, ...],
        output_dim: int,
        hidden_dim: int = 128,
        model_type: str = "lstm",
        activation: str = "tanh",
        lambda_max: float = 0.99,
        eta_init: float | None = 0.01,
        eta_frozen: bool = False,
        lambda_init: float = 0.99,
        lambda_frozen: bool = False,
        num_layers: int = 1,
        mpn_bias: bool = True,
        m_detach: Literal["none", "update", "all"] = "none",
        random_proj_dim: int | None = None,
        input_noise_scale: float = 0.0,
        head_type: Literal["deep", "shallow"] = "deep",
        orthogonal_init: bool = False,
    ):
        super().__init__()
        if orthogonal_init and head_type != "shallow":
            raise ValueError(
                f"orthogonal_init requires head_type='shallow', got {head_type!r}"
            )
        self.core = RecurrentCore(
            obs_shape=obs_shape,
            hidden_dim=hidden_dim,
            model_type=model_type,
            activation=activation,
            lambda_max=lambda_max,
            eta_init=eta_init,
            eta_frozen=eta_frozen,
            lambda_init=lambda_init,
            lambda_frozen=lambda_frozen,
            num_layers=num_layers,
            mpn_bias=mpn_bias,
            m_detach=m_detach,
            random_proj_dim=random_proj_dim,
            input_noise_scale=input_noise_scale,
            orthogonal_init=orthogonal_init,
        )
        self.postprocessor: nn.Module
        self.actor: nn.Module
        self.critic: nn.Module
        if head_type == "deep":
            self.postprocessor = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ReLU())
            self.actor = nn.Sequential(
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, output_dim),
            )
            self.critic = nn.Sequential(
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, 1),
            )
        else:
            self.postprocessor = nn.Identity()
            actor = nn.Linear(hidden_dim, output_dim)
            critic = nn.Linear(hidden_dim, 1)
            if orthogonal_init:
                layer_init(actor, 0.01)
                layer_init(critic, 1.0)
            self.actor = actor
            self.critic = critic

    def forward(self, x: torch.Tensor, state: torch.Tensor | tuple | list | None):
        out, state = self.core(x, state)
        out = self.postprocessor(out)
        return self.actor(out), self.critic(out), state
