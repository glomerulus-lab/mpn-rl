import torch

from mpn_rl.models.supervised import SupervisedNet
from mpn_rl.supervised_data import MaskedSequenceSampler


def evaluate_supervised(
    model: SupervisedNet,
    sampler: MaskedSequenceSampler,
    num_sequences: int,
    device: torch.device,
) -> float:
    """Masked accuracy over num_sequences freshly sampled sequences."""
    model.eval()
    correct = total = 0
    seen = 0
    with torch.no_grad():
        while seen < num_sequences:
            inputs_np, targets_np, mask_np = sampler.sample()
            inputs = torch.as_tensor(inputs_np, dtype=torch.float32, device=device)
            targets = torch.as_tensor(targets_np, dtype=torch.long, device=device)
            mask = torch.as_tensor(mask_np, device=device)
            pred = model(inputs).argmax(-1)
            correct += int((pred == targets)[mask].sum())
            total += int(mask.sum())
            seen += inputs.shape[0]
    model.train()
    return correct / total if total else 0.0
