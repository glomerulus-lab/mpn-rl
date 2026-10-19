import torch
from torch import nn

from mpn_rl.nn.init import layer_init


def test_layer_init_scales_the_weight_by_the_gain() -> None:
    layer = nn.Linear(8, 8)

    layer_init(layer, 3.0)

    weight = layer.weight.detach()
    assert torch.allclose(weight @ weight.T, 9.0 * torch.eye(8), atol=1e-5)


def test_layer_init_zeroes_the_bias() -> None:
    layer = nn.Linear(8, 8)
    nn.init.constant_(layer.bias, 5.0)

    layer_init(layer, 1.0)

    assert torch.equal(layer.bias.detach(), torch.zeros(8))
