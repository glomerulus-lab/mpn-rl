import torch
from torch import nn


def layer_init(layer: nn.Conv2d | nn.Linear, gain: float) -> None:
    torch.nn.init.orthogonal_(layer.weight, gain)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, 0.0)
