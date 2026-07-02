import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import tqdm

import mpn_rl
from mpn_rl.configs import SupervisedConfig, TrainConfig
from mpn_rl.device import get_device
from mpn_rl.evaluation import evaluate_supervised
from mpn_rl.experiment import EvalMetricRow, ExperimentManager, TrainMetricRow
from mpn_rl.models.supervised import SupervisedNet
from mpn_rl.seeding import seed_rngs
from mpn_rl.supervised_data import MaskedSequenceSampler


class _SupervisedTrainMetricRow(TrainMetricRow):
    frame: int
    iteration: int
    loss: float


class _SupervisedEvalMetricRow(EvalMetricRow):
    accuracy: float


def _masked_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy averaged over the True positions of a (batch, time) mask."""
    flat = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
    )
    return flat[mask.reshape(-1)].mean()


def _l1_penalty(model: torch.nn.Module) -> torch.Tensor:
    # Only multi-element params (weight matrices, biases); excludes the scalar
    # plasticity params eta/lambda, matching the reference implementation:
    # https://github.com/kaitken17/mpn/blob/6147f2b/net_utils.py#L189-L204
    penalty = sum(
        p.abs().sum() for p in model.parameters() if p.requires_grad and p.numel() > 1
    )
    assert isinstance(penalty, torch.Tensor)
    return penalty


def train_supervised(
    args: TrainConfig, exp_manager: ExperimentManager, env_kwargs: dict[str, Any]
) -> None:
    """Train on a NeuroGym env with per-timestep supervised cross-entropy.

    Assembles fixed-length sequences, rolls recurrent state across trials within a
    sequence, and scores cross-entropy / accuracy over each env's response-period
    mask (the steps where a response is judged; fixation holding is not scored).
    """
    algorithm = args.algorithm
    assert isinstance(algorithm, SupervisedConfig)
    seed_rngs(args.seed)
    torch.set_num_threads(1)
    print("=" * 60)
    print("Training with supervised cross-entropy on NeuroGym")
    print("=" * 60)
    print(f"Code:       {Path(mpn_rl.__file__).parent}")
    print(f"Experiment: {exp_manager.experiment_name}")
    print(f"Directory:  {exp_manager.exp_dir}\n")

    device = get_device(args.device)
    print()

    train_sampler = MaskedSequenceSampler(
        args.env_name,
        env_kwargs,
        algorithm.batch_size,
        algorithm.sequence_len,
        seed=args.seed,
    )
    eval_sampler = MaskedSequenceSampler(
        args.env_name,
        env_kwargs,
        algorithm.batch_size,
        algorithm.sequence_len,
        seed=args.seed + 10_000,
    )

    input_dim = train_sampler.input_dim
    num_classes = train_sampler.num_classes

    print(f"Environment:  {args.env_name}")
    print(f"Obs dim: {input_dim}, Classes: {num_classes}")
    print(f"Model: {args.model.model_type.upper()}, hidden_dim={args.hidden_dim}")
    print(f"lr={args.learning_rate}, l1_coef={algorithm.l1_coef}")
    print(f"max_iters={algorithm.max_iters}\n")

    model = SupervisedNet(
        input_dim=input_dim,
        output_dim=num_classes,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        random_proj_dim=args.random_proj_dim,
        input_noise_scale=args.input_noise_scale,
        **args.model.model_dump(),
    ).to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    print("Starting training...")
    print("-" * 60)

    best_accuracy = -float("inf")
    samples_per_iter = algorithm.batch_size * algorithm.sequence_len
    pbar = tqdm.tqdm(
        total=algorithm.max_iters,
        desc="Iters",
        unit="it",
        disable=not sys.stderr.isatty(),
    )

    for iteration in range(1, algorithm.max_iters + 1):
        inputs_np, targets_np, mask_np = train_sampler.sample()
        inputs = torch.as_tensor(inputs_np, dtype=torch.float32, device=device)
        targets = torch.as_tensor(targets_np, dtype=torch.long, device=device)
        mask = torch.as_tensor(mask_np, device=device)

        logits = model(inputs)
        loss = _masked_cross_entropy(logits, targets, mask)
        loss = loss + algorithm.l1_coef * _l1_penalty(model)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        pbar.update(1)

        if iteration % algorithm.eval_every_n_iters == 0:
            accuracy = evaluate_supervised(
                model, eval_sampler, algorithm.num_eval_sequences, device
            )
            exp_manager.append_metrics(
                _SupervisedTrainMetricRow(
                    frame=iteration * samples_per_iter,
                    iteration=iteration,
                    loss=loss.item(),
                ),
                _SupervisedEvalMetricRow(accuracy=accuracy),
            )

            tqdm.tqdm.write(
                f"Iter {iteration:7d} | loss {loss.item():.4f} | acc {accuracy:.4f}"
            )

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                exp_manager.save_model(
                    model,
                    optimizer=optimizer,
                    checkpoint_name="best_model.pt",
                    metadata={"iteration": iteration, "accuracy": accuracy},
                )

            stop_early = (
                algorithm.target_accuracy is not None
                and iteration >= algorithm.min_iters
                and accuracy >= algorithm.target_accuracy
            )
            if stop_early:
                tqdm.tqdm.write(
                    f"Reached target accuracy {algorithm.target_accuracy} "
                    f"(eval {accuracy:.4f}); stopping early."
                )
                break

    pbar.close()

    exp_manager.save_model(
        model,
        optimizer=optimizer,
        checkpoint_name="final_model.pt",
        metadata={"iteration": iteration, "final": True},
    )

    print("\n" + "=" * 60)
    print("Training complete")
    print(f"Best eval accuracy: {best_accuracy:.4f}")
    print(f"Results saved to: {exp_manager.exp_dir}")
    print("=" * 60)
