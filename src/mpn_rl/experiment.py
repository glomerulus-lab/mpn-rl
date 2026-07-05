"""
Experiment management for MPN-RL

Handles:
- Saving/loading model weights and optimizer states
- Experiment directory structure
- Configuration management
- Training history tracking
"""

import contextlib
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import chain
from pathlib import Path
from types import TracebackType
from typing import Any, Dict, Optional

import pandas as pd
import torch
import torch.nn as nn
import uuid6
from pydantic import BaseModel

from mpn_rl.git import git_revision

SCHEMA_VERSION = 1


class TrainMetricRow(BaseModel, extra="forbid"):
    pass


class EvalMetricRow(BaseModel, extra="forbid"):
    pass


class MetricsSink(ABC):
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def __enter__(self) -> "MetricsSink":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        pass

    @abstractmethod
    def append_metrics(
        self, train_row: TrainMetricRow, eval_row: EvalMetricRow
    ) -> None: ...


class JsonlMetricsSink(MetricsSink):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.path = (
            Path(config["experiments_dir"])
            / config["experiment_name"]
            / "metrics.jsonl"
        )

    def __enter__(self) -> "JsonlMetricsSink":
        # Start a fresh file per attempt: a Condor eviction re-runs the job from
        # scratch against the same experiment dir, and append mode would otherwise
        # concatenate the aborted attempt's rows onto the successful run.
        open(self.path, "w").close()
        return self

    def append_metrics(
        self, train_row: TrainMetricRow, eval_row: EvalMetricRow
    ) -> None:
        train_fields = train_row.model_dump(mode="json")
        eval_fields = eval_row.model_dump(mode="json")
        assert train_fields.keys().isdisjoint(eval_fields), (
            "train/eval metric field name collision"
        )
        line = {
            "experiment_name": self.config["experiment_name"],
            **train_fields,
            **eval_fields,
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(line) + "\n")


class WandbMetricsSink(MetricsSink):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.run: Any = None

    def __enter__(self) -> "WandbMetricsSink":
        import wandb

        self.run = wandb.init(
            project=self.config["wandb_project"],
            entity=self.config["wandb_entity"] or None,
            name=self.config["experiment_name"],
            group=self.config.get("sweep_name"),
            config=self.config,
            tags=[self.config["tag"]] if self.config.get("tag") else [],
            dir=str(
                Path(self.config["experiments_dir"]) / self.config["experiment_name"]
            ),
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self.run is not None:
            self.run.finish(exit_code=0 if exc_type is None else 1)
            self.run = None

    def append_metrics(
        self, train_row: TrainMetricRow, eval_row: EvalMetricRow
    ) -> None:
        train_fields = train_row.model_dump(mode="json")
        eval_fields = eval_row.model_dump(mode="json")
        self.run.log(
            {f"train/{k}": v for k, v in train_fields.items()}
            | {f"eval/{k}": v for k, v in eval_fields.items()}
        )


MetricsSinkFactory = Callable[[Dict[str, Any]], MetricsSink]


class ExperimentManager:
    """
    Manages experiment directory structure and file I/O.

    Directory structure (root set by experiments_dir, default experiments/):
        {experiments_dir}/{experiment_name}/
        ├── config.json
        ├── training_history.json
        ├── checkpoints/
        │   ├── best_model.pt
        │   ├── checkpoint_100.pt
        │   └── final_model.pt
        └── plots/
            └── training_curves.png
    """

    def __init__(
        self,
        experiments_dir: str | Path,
        experiment_name: str,
        experiment_id: str,
        config: Dict[str, Any],
        sinks: list[MetricsSink],
    ):
        """
        Args:
            experiments_dir: Root directory for all experiments
            experiment_name: Experiment directory name
            experiment_id: The experiment's generated id
            config: Experiment configuration
            sinks: Destinations for metric rows
        """
        self.experiment_id = experiment_id
        self.experiment_name = experiment_name
        self.exp_dir = Path(experiments_dir) / experiment_name

        self.checkpoint_dir = self.exp_dir / "checkpoints"
        self.plot_dir = self.exp_dir / "plots"

        self.config_path = self.exp_dir / "config.json"
        self._config = config
        self.sinks = sinks
        self._stack: contextlib.ExitStack | None = None

    @classmethod
    def create(
        cls,
        config: Dict[str, Any],
        sink_factories: Sequence[MetricsSinkFactory],
        experiments_dir: str | Path = "experiments",
        experiment_name: str | None = None,
    ) -> "ExperimentManager":
        """Create a new experiment: generate an id, its directory structure, and
        write config.json.

        Args:
            config: Experiment configuration
            sink_factories: Constructors for the metric sinks, each called with config
            experiments_dir: Root directory for all experiments (default: experiments/)
            experiment_name: Experiment directory name (defaults to the generated id)
        """
        experiment_id = str(uuid6.uuid7())
        if experiment_name is None:
            experiment_name = experiment_id

        config = {
            **config,
            "experiment_name": experiment_name,
            "experiment_id": experiment_id,
            "experiments_dir": str(experiments_dir),  # Path -> str for JSON + wandb
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now().isoformat(),
            "git": git_revision(),
        }
        sinks = [factory(config) for factory in sink_factories]
        manager = cls(experiments_dir, experiment_name, experiment_id, config, sinks)

        # Create directory structure
        for dir_path in [manager.checkpoint_dir, manager.plot_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        with open(manager.config_path, "w") as f:
            json.dump(config, f, indent=2, default=str)
        print(f"Saved config to {manager.config_path}")
        return manager

    @classmethod
    def load(
        cls,
        experiments_dir: str | Path,
        experiment_name: str,
    ) -> "ExperimentManager":
        """Attach to an existing experiment on disk, reading its config.json."""
        config_path = Path(experiments_dir) / experiment_name / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")
        config = json.loads(config_path.read_text())
        return cls(
            experiments_dir, experiment_name, config["experiment_id"], config, []
        )

    @property
    def config(self) -> Dict[str, Any]:
        """The experiment configuration (set by `create` or `load`)."""
        return self._config

    def __enter__(self) -> "ExperimentManager":
        self._stack = contextlib.ExitStack()
        for sink in self.sinks:
            self._stack.enter_context(sink)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        assert self._stack is not None
        return self._stack.__exit__(exc_type, exc_value, traceback)

    def save_model(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        checkpoint_name: str = "model.pt",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Save model checkpoint.

        Args:
            model: Model to save (nn.Module)
            optimizer: Optimizer to save (optional, for resuming training)
            checkpoint_name: Name of checkpoint file
            metadata: Additional metadata (episode, reward, etc.)
        """
        checkpoint_path = self.checkpoint_dir / checkpoint_name

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "metadata": metadata or {},
        }

        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()

        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

    def load_model(
        self,
        model: nn.Module,
        checkpoint_name: str = "best_model.pt",
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """
        Load model checkpoint.

        Args:
            model: Model to load weights into
            checkpoint_name: Name of checkpoint file
            optimizer: Optimizer to load state into (if resuming training)
            device: Device to load model onto

        Returns:
            metadata: Dictionary with episode, reward, etc.
        """
        checkpoint_path = self.checkpoint_dir / checkpoint_name

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        print(f"Loaded checkpoint from {checkpoint_path}")
        metadata: Dict[str, Any] = checkpoint.get("metadata", {})
        return metadata

    def append_metrics(
        self, train_row: TrainMetricRow, eval_row: EvalMetricRow
    ) -> None:
        for sink in self.sinks:
            sink.append_metrics(train_row, eval_row)

    def log_training_start(self, title: str) -> None:
        header_keys = {"experiment_name", "experiments_dir"}
        print()
        print("=" * 60)
        print(title)
        print("=" * 60)
        print()
        print(f"Code:       {Path(__file__).parent}")
        print(f"Experiment: {self.experiment_name}")
        print(f"Directory:  {self.exp_dir}")
        print("Config:")
        for key, value in self._config.items():
            if key not in header_keys:
                print(f"  {key}: {value}")
        print()
        print("Starting training...")
        print("-" * 60)

    def log_training_completion(self, summary: str) -> None:
        print()
        print("=" * 60)
        print("Training complete")
        print(summary)
        print(f"Results saved to: {self.exp_dir}")
        print("=" * 60)

    def __repr__(self) -> str:
        return f"ExperimentManager('{self.experiment_name}', dir='{self.exp_dir}')"


def find_experiment_files(
    filename: str, experiments_dir: Path | None, root: Path = Path()
) -> list[Path]:
    """Return `filename` (config.json/metrics.jsonl) for every experiment.

    With experiments_dir given, scan that flat directory directly (a single
    sweep's experiments/, or an arbitrary tree). Otherwise scan the default
    layout under root: ad-hoc experiments in experiments/, sweep experiments in
    results/<name>/experiments/.
    """
    if experiments_dir is not None:
        return list(experiments_dir.glob(f"*/{filename}"))
    return [
        *(root / "experiments").glob(f"*/{filename}"),
        *(root / "results").glob(f"*/experiments/*/{filename}"),
    ]


def load_experiments(root: Path = Path()) -> pd.DataFrame:
    """One row per experiment: the flat config fields plus a `path` column."""
    records = []
    for p in find_experiment_files("config.json", None, root=root):
        config = json.loads(p.read_text())
        config["path"] = str(p.parent)
        records.append(config)
    return pd.DataFrame(records)


def load_metrics(*sweeps: str, results: Path = Path("results")) -> pd.DataFrame:
    """One row per eval across the named sweeps, joined to their config columns."""

    def load_sweep(sweep: str) -> pd.DataFrame:
        config = load_experiments(results / sweep)
        if config.empty:
            raise FileNotFoundError(
                f"no experiments found for sweep {sweep!r} under {results}"
            )
        return config

    configs = pd.concat([load_sweep(sweep) for sweep in sweeps], ignore_index=True)

    def read_rows(path: str) -> list[dict[str, Any]]:
        metrics_file = Path(path) / "metrics.jsonl"
        if not metrics_file.exists():
            return []
        return [
            {**json.loads(line), "path": path}
            for line in metrics_file.read_text().splitlines()
            if line
        ]

    with ThreadPoolExecutor() as pool:
        metrics = list(chain.from_iterable(pool.map(read_rows, configs["path"])))
    df = pd.DataFrame(metrics)

    overlap = [c for c in df.columns if c != "path" and c in configs.columns]
    return df.drop(columns=overlap).merge(configs, on="path").drop(columns="path")
