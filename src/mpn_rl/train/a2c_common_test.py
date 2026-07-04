import torch

from mpn_rl.train.a2c_common import normalize_advantages


def test_normalize_advantages_is_zero_mean_unit_std() -> None:
    adv = torch.tensor([1.0, 2.0, 3.0, 4.0, 10.0])
    out = normalize_advantages(adv)
    assert torch.allclose(out.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(out.std(), torch.tensor(1.0), atol=1e-6)


def test_normalize_advantages_constant_maps_to_zero() -> None:
    adv = torch.full((5,), 3.0)
    out = normalize_advantages(adv)
    assert torch.allclose(out, torch.zeros_like(out))


def test_normalize_advantages_single_element_maps_to_zero() -> None:
    assert torch.allclose(normalize_advantages(torch.tensor([3.0])), torch.zeros(1))
