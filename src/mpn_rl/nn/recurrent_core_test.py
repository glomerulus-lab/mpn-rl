import pytest
import torch

from mpn_rl.nn.recurrent_core import (
    RecurrentCore,
    detach_recurrent_state,
    reset_recurrent_state,
    select_recurrent_state_envs,
)


def test_recurrent_core_maps_vector_obs_to_hidden_dim() -> None:
    core = RecurrentCore(obs_shape=(4,), hidden_dim=8)
    hidden, _ = core(torch.zeros(3, 4), None)
    assert hidden.shape == (3, 8)


def test_recurrent_core_maps_image_obs_to_hidden_dim() -> None:
    core = RecurrentCore(obs_shape=(1, 84, 84), hidden_dim=8)
    hidden, _ = core(torch.zeros(3, 1, 84, 84), None)
    assert hidden.shape == (3, 8)


def test_recurrent_core_rejects_unexpected_image_resolution() -> None:
    with pytest.raises(AssertionError):
        RecurrentCore(obs_shape=(1, 80, 80))


def test_reset_recurrent_state_rnn_clears_only_done_envs() -> None:
    h = torch.ones(2, 4, 3)  # (num_layers, N, hidden)
    done = torch.tensor([0.0, 1.0, 0.0, 1.0])
    h_out = reset_recurrent_state(h, done)
    assert (h_out[:, 0, :] == 1).all()
    assert (h_out[:, 1, :] == 0).all()
    assert (h_out[:, 2, :] == 1).all()
    assert (h_out[:, 3, :] == 0).all()


def test_reset_recurrent_state_lstm_clears_only_done_envs() -> None:
    h = torch.ones(2, 4, 3)  # (num_layers, N, hidden)
    c = torch.full((2, 4, 3), 2.0)
    done = torch.tensor([0.0, 1.0, 0.0, 0.0])
    h_out, c_out = reset_recurrent_state((h, c), done)
    assert (h_out[:, 0, :] == 1).all()
    assert (c_out[:, 0, :] == 2).all()
    assert (h_out[:, 1, :] == 0).all()
    assert (c_out[:, 1, :] == 0).all()


def test_reset_recurrent_state_mpn_clears_only_done_envs() -> None:
    M = [torch.ones(4, 5, 3), torch.ones(4, 5, 3)]  # per-layer (N, hidden, input)
    done = torch.tensor([1.0, 0.0, 0.0, 0.0])
    M_out = reset_recurrent_state(M, done)
    for m in M_out:
        assert (m[0] == 0).all()
        assert (m[1:] == 1).all()


def test_reset_recurrent_state_none_is_none() -> None:
    done = torch.tensor([1.0])
    assert reset_recurrent_state(None, done) is None


def test_detach_recurrent_state_rnn_detaches_gradient() -> None:
    h = torch.ones(1, 2, 3, requires_grad=True)
    assert not detach_recurrent_state(h).requires_grad


def test_detach_recurrent_state_lstm_detaches_gradient() -> None:
    lstm = (
        torch.ones(1, 2, 3, requires_grad=True),
        torch.ones(1, 2, 3, requires_grad=True),
    )
    assert all(not s.requires_grad for s in detach_recurrent_state(lstm))


def test_detach_recurrent_state_mpn_detaches_gradient() -> None:
    mpn = [torch.ones(2, 3, 4, requires_grad=True)]
    assert all(not m.requires_grad for m in detach_recurrent_state(mpn))


def test_detach_recurrent_state_none_is_none() -> None:
    assert detach_recurrent_state(None) is None


def test_select_recurrent_state_envs_rnn_returns_the_requested_envs() -> None:
    h = [  # (2 layers, 3 envs, 1 hidden)
        [[0.0], [1.0], [2.0]],
        [[10.0], [11.0], [12.0]],
    ]

    out = select_recurrent_state_envs(torch.tensor(h), torch.tensor([2, 0]))

    expected = [
        [[2.0], [0.0]],
        [[12.0], [10.0]],
    ]
    assert torch.equal(out, torch.tensor(expected))


def test_select_recurrent_state_envs_lstm_returns_the_requested_envs() -> None:
    h = torch.tensor([[[0.0], [1.0], [2.0]]])  # (1 layer, 3 envs, 1 hidden)
    c = torch.tensor([[[20.0], [21.0], [22.0]]])

    h_out, c_out = select_recurrent_state_envs((h, c), torch.tensor([2, 0]))

    assert torch.equal(h_out, torch.tensor([[[2.0], [0.0]]]))
    assert torch.equal(c_out, torch.tensor([[[22.0], [20.0]]]))


def test_select_recurrent_state_envs_mpn_returns_the_requested_envs() -> None:
    first = torch.tensor([[[0.0]], [[1.0]], [[2.0]]])  # (3 envs, 1 hidden, 1 input)
    second = torch.tensor([[[30.0]], [[31.0]], [[32.0]]])

    out = select_recurrent_state_envs([first, second], torch.tensor([2, 0]))

    assert torch.equal(out[0], torch.tensor([[[2.0]], [[0.0]]]))
    assert torch.equal(out[1], torch.tensor([[[32.0]], [[30.0]]]))


def test_select_recurrent_state_envs_none_is_none() -> None:
    assert select_recurrent_state_envs(None, torch.tensor([0])) is None
