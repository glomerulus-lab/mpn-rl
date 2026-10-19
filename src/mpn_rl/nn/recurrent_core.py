"""Recurrent core shared by the A2C and supervised models."""

import math
from typing import Literal, overload

import torch
import torch.nn as nn

from mpn_rl.nn.conv import GrayscaleImageEncoder
from mpn_rl.nn.mpn import MPN, RandomInputProjection

RecurrentState = (
    torch.Tensor | tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor] | None
)


@overload
def reset_recurrent_state(state: None, done: torch.Tensor) -> None: ...


@overload
def reset_recurrent_state(state: torch.Tensor, done: torch.Tensor) -> torch.Tensor: ...


@overload
def reset_recurrent_state(
    state: tuple[torch.Tensor, torch.Tensor], done: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def reset_recurrent_state(
    state: list[torch.Tensor], done: torch.Tensor
) -> list[torch.Tensor]: ...


def reset_recurrent_state(state: RecurrentState, done: torch.Tensor) -> RecurrentState:
    """Zero the state slice of each environment that just ended an episode.

    done is (num_envs,) with 1.0 where an env reset; only those envs' slices are
    cleared.
    """
    if state is None:
        return None
    keep = 1.0 - done
    (num_envs,) = done.shape
    if isinstance(state, tuple):  # LSTM: (num_layers, num_envs, hidden)
        h, c = state
        mask = keep.view(1, num_envs, 1)
        return mask * h, mask * c
    if isinstance(state, list):  # MPN: (num_envs, hidden, input)
        return [keep.view(num_envs, 1, 1) * m for m in state]
    return keep.view(1, num_envs, 1) * state  # RNN: (num_layers, num_envs, hidden)


@overload
def detach_recurrent_state(state: None) -> None: ...


@overload
def detach_recurrent_state(state: torch.Tensor) -> torch.Tensor: ...


@overload
def detach_recurrent_state(
    state: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def detach_recurrent_state(state: list[torch.Tensor]) -> list[torch.Tensor]: ...


def detach_recurrent_state(state: RecurrentState) -> RecurrentState:
    """Detach the recurrent state to cut the gradient graph between updates."""
    if state is None:
        return None
    if isinstance(state, tuple):
        h, c = state
        return h.detach(), c.detach()
    if isinstance(state, list):
        return [s.detach() for s in state]
    return state.detach()


@overload
def select_recurrent_state_envs(state: None, env_indices: torch.Tensor) -> None: ...


@overload
def select_recurrent_state_envs(
    state: torch.Tensor, env_indices: torch.Tensor
) -> torch.Tensor: ...


@overload
def select_recurrent_state_envs(
    state: tuple[torch.Tensor, torch.Tensor], env_indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def select_recurrent_state_envs(
    state: list[torch.Tensor], env_indices: torch.Tensor
) -> list[torch.Tensor]: ...


def select_recurrent_state_envs(
    state: RecurrentState, env_indices: torch.Tensor
) -> RecurrentState:
    if state is None:
        return None
    if isinstance(state, tuple):
        h, c = state
        return h[:, env_indices], c[:, env_indices]
    if isinstance(state, list):
        return [m[env_indices] for m in state]
    return state[:, env_indices]


class RecurrentCore(nn.Module):
    """Optional input encoder (conv for images, fixed random projection for
    vectors) feeding an RNN / LSTM / MPN core.

    forward(x, state) → (hidden, new_state)
        x:      (batch, input_dim) for vector obs, (batch, 1, 84, 84) for images
        hidden: (batch, hidden_dim)
        state:  core recurrent state (None to reset). For rnn it is the hidden
                tensor, for lstm the (h, c) tuple, for mpn a list of M matrices.
    """

    def __init__(
        self,
        obs_shape: tuple[int, ...],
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
        orthogonal_init: bool = False,
    ):
        super().__init__()
        self.model_type = model_type
        self.input_noise_scale = input_noise_scale

        self.encoder: nn.Module
        if len(obs_shape) == 3:
            expected_shape = (1, 84, 84)
            assert obs_shape == expected_shape, (
                f"GrayscaleImageEncoder expects {expected_shape} observations, "
                f"got {obs_shape}"
            )
            self.encoder = GrayscaleImageEncoder(orthogonal_init=orthogonal_init)
            core_input_dim = self.encoder.output_dim
        elif random_proj_dim is None:
            (input_dim,) = obs_shape
            self.encoder = nn.Identity()
            core_input_dim = input_dim
        else:
            (input_dim,) = obs_shape
            self.encoder = RandomInputProjection(input_dim, random_proj_dim)
            core_input_dim = random_proj_dim
        self.core_input_dim = core_input_dim

        self.core: nn.Module
        if model_type == "rnn":
            self.core = nn.RNN(
                core_input_dim, hidden_dim, num_layers=num_layers, batch_first=True
            )
        elif model_type == "lstm":
            self.core = nn.LSTM(
                core_input_dim, hidden_dim, num_layers=num_layers, batch_first=True
            )
        elif model_type in ("mpn", "mpn-frozen"):
            self.core = MPN(
                core_input_dim,
                hidden_dim,
                num_layers=num_layers,
                activation=activation,
                lambda_max=lambda_max,
                eta_init=eta_init,
                eta_frozen=eta_frozen,
                lambda_init=lambda_init,
                lambda_frozen=lambda_frozen,
                freeze_plasticity=(model_type == "mpn-frozen"),
                bias=mpn_bias,
                m_detach=m_detach,
                orthogonal_init=orthogonal_init,
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type!r}")

        if orthogonal_init and isinstance(self.core, (nn.RNN, nn.LSTM)):
            for name, parameter in self.core.named_parameters():
                if "bias" in name:
                    nn.init.constant_(parameter, 0.0)
                else:
                    nn.init.orthogonal_(parameter, 1.0)

    def forward(
        self, x: torch.Tensor, state: RecurrentState
    ) -> tuple[torch.Tensor, RecurrentState]:
        x = self.encoder(x)
        if self.input_noise_scale > 0:
            # Add noise to the input, matching the reference implementation:
            # https://github.com/kaitken17/mpn/blob/6147f2b/networks.py#L334-L339
            std = self.input_noise_scale / math.sqrt(self.core_input_dim)
            x = x + std * torch.randn_like(x)
        if self.model_type in ("rnn", "lstm"):
            out, state = self.core(x.unsqueeze(1), state)  # (batch, 1, hidden)
            out = out.squeeze(1)  # (batch, hidden)
        else:  # MPN / MPN-frozen — state is a list of per-layer M matrices
            out, state = self.core(x, state)
        return out, state
