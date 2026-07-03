import json

import neurogym  # noqa: F401 — registers NeuroGym environments

import mpn_rl.temporal_order_env  # noqa: F401 — registers TemporalOrder-v0 / TemporalOrder10-v0 / TemporalOrder20-v0
from mpn_rl.configs import A2CVectorizedConfig, SupervisedConfig, TrainConfig
from mpn_rl.experiment import (
    ExperimentManager,
    JsonlMetricsSink,
    MetricsSinkFactory,
    WandbMetricsSink,
)
from mpn_rl.train.a2c_episodic import train_a2c_episodic
from mpn_rl.train.a2c_vectorized import train_a2c_vectorized
from mpn_rl.train.supervised import train_supervised


def train_neurogym(args: TrainConfig) -> None:
    env_kwargs = {}
    if args.env_config:
        with open(args.env_config) as f:
            env_kwargs = json.load(f)

    config = args.model_dump()
    # Keep config.json flat: readers still expect top-level model/algorithm fields.
    config.update(config.pop("model"))
    config.update(config.pop("algorithm"))
    config["command"] = "train-neurogym"
    config["env_kwargs"] = env_kwargs

    sink_factories: list[MetricsSinkFactory] = [JsonlMetricsSink]
    if args.wandb:
        sink_factories.append(WandbMetricsSink)

    with ExperimentManager.create(
        config, sink_factories, args.experiments_dir, args.experiment_name
    ) as exp_manager:
        if isinstance(args.algorithm, SupervisedConfig):
            train_supervised(args, exp_manager, env_kwargs)
        elif isinstance(args.algorithm, A2CVectorizedConfig):
            train_a2c_vectorized(args, exp_manager, env_kwargs)
        else:
            train_a2c_episodic(args, exp_manager, env_kwargs)
