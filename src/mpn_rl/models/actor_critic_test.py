import pytest
import torch

from mpn_rl.configs import LSTMConfig, MPNConfig, MPNFrozenConfig, RNNConfig
from mpn_rl.models.actor_critic import ActorCriticNet


def test_actor_critic_net_builds_from_each_model_config() -> None:
    for config in (LSTMConfig(), RNNConfig(), MPNConfig(), MPNFrozenConfig()):
        net = ActorCriticNet(
            obs_shape=(4,), output_dim=2, hidden_dim=8, **config.model_dump()
        )
        assert net.core.model_type == config.model_type


def test_actor_critic_net_actor_does_not_normalize_its_output() -> None:
    torch.manual_seed(0)
    net = ActorCriticNet(obs_shape=(4,), output_dim=3, hidden_dim=8)

    logits, _, _ = net(torch.zeros(2, 4), None)

    assert not torch.allclose(logits.sum(-1), torch.ones(2))


def test_actor_critic_net_rejects_orthogonal_init_with_the_deep_head() -> None:
    with pytest.raises(ValueError, match="head_type='shallow'"):
        ActorCriticNet(obs_shape=(4,), output_dim=3, hidden_dim=8, orthogonal_init=True)
