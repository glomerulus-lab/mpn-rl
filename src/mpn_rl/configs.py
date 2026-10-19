from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, Self, Union

import tyro
import yaml
from pydantic import (
    BaseModel,
    Field,
    ModelWrapValidatorHandler,
    ValidationError,
    model_validator,
)
from pydantic_core import ErrorDetails, PydanticCustomError


# protected_namespaces=() silences pydantic's warning about the `model_type`
# field colliding with its `model_` protected namespace, which we don't use.
class ModelConfig(BaseModel, protected_namespaces=(), extra="forbid"):
    pass


class LSTMConfig(ModelConfig):
    model_type: Literal["lstm"] = "lstm"


class RNNConfig(ModelConfig):
    model_type: Literal["rnn"] = "rnn"


class MPNConfig(ModelConfig):
    model_type: Literal["mpn"] = "mpn"
    eta_init: Annotated[
        float | None,
        tyro.conf.arg(help="Initial Hebbian write strength (eta); None = Xavier init"),
    ] = 0.01
    eta_frozen: Annotated[
        bool,
        tyro.conf.arg(help="Hold eta fixed at its init instead of learning it"),
    ] = False
    lambda_init: float = Field(0.99, ge=0, le=1)
    lambda_max: float = Field(0.99, ge=0, le=1)
    lambda_frozen: Annotated[
        bool,
        tyro.conf.arg(help="Hold lambda fixed at its init instead of learning it"),
    ] = False
    activation: Literal["relu", "tanh", "sigmoid"] = "tanh"
    mpn_bias: bool = True
    m_detach: Annotated[
        Literal["none", "update", "all"],
        tyro.conf.arg(
            help="Detach the memory matrix M from the gradient: 'none' = full "
            "BPTT through M; 'update' = detach M in the Hebbian update only "
            "(gradient still flows through M's use in the forward); 'all' = "
            "detach M in the update and the forward (no gradient through M)"
        ),
    ] = "none"

    @model_validator(mode="after")
    def _lambda_init_within_max(self) -> "MPNConfig":
        if self.lambda_init > self.lambda_max:
            raise ValueError(
                f"lambda_init ({self.lambda_init}) must be <= lambda_max "
                f"({self.lambda_max})."
            )
        return self

    @model_validator(mode="after")
    def _frozen_required_when_m_detach_all(self) -> "MPNConfig":
        if self.m_detach == "all" and not (self.eta_frozen and self.lambda_frozen):
            raise ValueError(
                "m_detach='all' detaches M in both the forward and the update, so "
                "eta and lambda receive no gradient and cannot be learned; set "
                "--eta-frozen and --lambda-frozen to make that explicit."
            )
        return self


class MPNFrozenConfig(ModelConfig):
    model_type: Literal["mpn-frozen"] = "mpn-frozen"
    activation: Literal["relu", "tanh", "sigmoid"] = "tanh"
    mpn_bias: bool = True


_MODEL_TAGS = ["lstm", "rnn", "mpn", "mpn-frozen"]


Model = Annotated[
    Union[
        Annotated[LSTMConfig, tyro.conf.subcommand("lstm")],
        Annotated[RNNConfig, tyro.conf.subcommand("rnn")],
        Annotated[MPNConfig, tyro.conf.subcommand("mpn")],
        Annotated[MPNFrozenConfig, tyro.conf.subcommand("mpn-frozen")],
    ],
    Field(discriminator="model_type"),
]


class AlgorithmConfig(BaseModel, extra="forbid"):
    pass


class A2CEpisodicConfig(AlgorithmConfig):
    algorithm: Literal["a2c-episodic"] = "a2c-episodic"

    max_episode_steps: int = Field(500, ge=1)
    tbptt_len: Annotated[
        int,
        tyro.conf.arg(help="Truncated BPTT chunk length (0 = full episode)"),
        Field(ge=0),
    ] = 50
    total_frames: int = Field(500000, ge=1)
    num_episodes: Annotated[
        int,
        tyro.conf.arg(help="Stop after N episodes (0 = use total_frames)"),
        Field(ge=0),
    ] = 0

    gamma: float = Field(0.98, ge=0, le=1)
    entropy_coef: float = Field(0.01, ge=0)
    value_coef: Annotated[
        float,
        tyro.conf.arg(help="Weight on half the critic's mean squared error"),
        Field(ge=0),
    ] = 2.0
    normalize_advantages: bool = False

    eval_every_n_episodes: Annotated[
        int,
        tyro.conf.arg(help="Evaluate/log/checkpoint every N episodes"),
        Field(ge=1),
    ] = 50
    num_eval_episodes: int = Field(10, ge=1)
    best_model_eval_window: Annotated[
        int,
        tyro.conf.arg(help="Number of recent evals averaged to select best_model.pt"),
        Field(ge=1),
    ] = 30


class A2CVectorizedConfig(AlgorithmConfig):
    algorithm: Literal["a2c-vectorized"] = "a2c-vectorized"

    num_envs: int = Field(8, ge=1)
    num_steps: Annotated[
        int,
        tyro.conf.arg(help="Steps per env per rollout (the truncated-BPTT window)"),
        Field(ge=1),
    ] = 128
    total_frames: int = Field(500000, ge=1)

    gamma: float = Field(0.98, ge=0, le=1)
    gae_lambda: float = Field(0.95, ge=0, le=1)
    entropy_coef: float = Field(0.01, ge=0)
    value_coef: Annotated[
        float,
        tyro.conf.arg(help="Weight on half the critic's mean squared error"),
        Field(ge=0),
    ] = 1.0
    normalize_advantages: bool = False
    anneal_lr: Annotated[
        bool,
        tyro.conf.arg(
            help="Decay the learning rate linearly toward zero over training"
        ),
    ] = True

    eval_max_episode_steps: Annotated[
        int,
        tyro.conf.arg(help="Max steps per episode during evaluation rollouts"),
        Field(ge=1),
    ] = 500
    eval_every_n_iters: Annotated[
        int,
        tyro.conf.arg(
            help="Evaluate/log/checkpoint every N training iterations (rollouts)"
        ),
        Field(ge=1),
    ] = 25
    num_eval_episodes: int = Field(10, ge=1)
    best_model_eval_window: Annotated[
        int,
        tyro.conf.arg(help="Number of recent evals averaged to select best_model.pt"),
        Field(ge=1),
    ] = 30

    @model_validator(mode="after")
    def _budget_covers_a_rollout(self) -> "A2CVectorizedConfig":
        batch = self.num_envs * self.num_steps
        if self.total_frames < batch:
            raise ValueError(
                f"total_frames ({self.total_frames}) must be >= num_envs*num_steps "
                f"({batch}) so at least one rollout runs (num_iterations would be 0)."
            )
        return self


class PPOConfig(A2CVectorizedConfig):
    algorithm: Literal["ppo"] = "ppo"  # type: ignore[assignment]

    update_epochs: Annotated[
        int,
        tyro.conf.arg(help="Times every collected sequence is trained on"),
        Field(ge=1),
    ] = 4
    num_minibatches: Annotated[
        int,
        tyro.conf.arg(
            help=(
                "Minibatches the envs are split into, one gradient step each "
                "per update epoch"
            )
        ),
        Field(ge=1),
    ] = 4
    policy_clip_coef: Annotated[
        float,
        tyro.conf.arg(help="Half-width of the band the importance ratio is held to"),
        Field(gt=0),
    ] = 0.1
    # Value-function clipping bounds how far the critic may move per update. cleanrl
    # defaults it on; ablations have not found it to help -- Engstrom et al. 2020
    # ("Implementation Matters in Deep Policy Gradients", ICLR) and Andrychowicz et al.
    # 2021 ("What Matters in On-Policy Reinforcement Learning?", ICLR) both report no
    # benefit -- and cleanrl reuses its policy clip for it, equating a bound on a
    # probability ratio with one in return units.
    value_clip_coef: Annotated[
        float | None,
        tyro.conf.arg(
            help="Bound on the critic's per-update change (None = unbounded)"
        ),
        Field(gt=0),
    ] = None
    normalize_advantages: bool = True

    @model_validator(mode="after")
    def _validate_num_minibatches(self) -> "PPOConfig":
        if self.num_envs % self.num_minibatches != 0:
            raise ValueError(
                f"num_envs ({self.num_envs}) must be divisible by num_minibatches "
                f"({self.num_minibatches}) so every minibatch holds the same "
                f"number of envs."
            )
        return self

    @classmethod
    def from_a2c_vectorized_config(cls, config: A2CVectorizedConfig) -> "PPOConfig":
        return cls(
            **config.model_dump(exclude={"algorithm"}),
            update_epochs=1,
            num_minibatches=1,
        )


class SupervisedConfig(AlgorithmConfig):
    algorithm: Literal["supervised"] = "supervised"

    sequence_len: int = Field(100, ge=1)
    batch_size: int = Field(32, ge=1)

    max_iters: int = Field(100000, ge=1)
    min_iters: Annotated[
        int,
        tyro.conf.arg(
            help="Minimum iterations before target_accuracy can stop training"
        ),
        Field(ge=0),
    ] = 2000
    target_accuracy: Annotated[
        float | None,
        tyro.conf.arg(
            help="Stop once eval accuracy reaches this (None = run to max_iters)"
        ),
        Field(gt=0, le=1),
    ] = 0.99

    l1_coef: float = Field(1e-4, ge=0)

    eval_every_n_iters: Annotated[
        int,
        tyro.conf.arg(help="Evaluate/log/checkpoint every N iterations"),
        Field(ge=1),
    ] = 250
    num_eval_sequences: int = Field(1000, ge=1)


_ALGORITHM_TAGS = ["a2c-episodic", "a2c-vectorized", "ppo", "supervised"]


Algorithm = Annotated[
    Union[
        Annotated[A2CEpisodicConfig, tyro.conf.subcommand("a2c-episodic")],
        Annotated[A2CVectorizedConfig, tyro.conf.subcommand("a2c-vectorized")],
        Annotated[PPOConfig, tyro.conf.subcommand("ppo")],
        Annotated[SupervisedConfig, tyro.conf.subcommand("supervised")],
    ],
    Field(discriminator="algorithm"),
]


_UNION_TAGS = {"model_type": _MODEL_TAGS, "algorithm": _ALGORITHM_TAGS}


def _friendly_error(error: ErrorDetails) -> str:
    field = ".".join(str(part) for part in error["loc"]) or "(config)"
    match error["type"]:
        case "union_tag_not_found":
            discriminator = error["ctx"]["discriminator"].strip("'")
            tags = ", ".join(_UNION_TAGS[discriminator])
            return f"{field}: no {field} selected — set {discriminator!r} to one of: {tags}."
        case "union_tag_invalid":
            discriminator = error["ctx"]["discriminator"].strip("'")
            tags = ", ".join(_UNION_TAGS[discriminator])
            tag = error["ctx"]["tag"]
            return f"{field}: unknown {field} {tag!r} — choose one of: {tags}."
        case "extra_forbidden":
            return f"{field}: unrecognized field."
        case _:
            return f"{field}: {error['msg']}."


class TrainConfig(BaseModel, extra="forbid"):
    """Train on a NeuroGym environment with episode-based A2C and full BPTT."""

    sweep_name: str | None = None
    experiment_name: str | None = None
    experiments_dir: Annotated[
        Path,
        tyro.conf.arg(
            help="Root dir for all experiment output "
            "(config, metrics, checkpoints, plots)"
        ),
    ] = Path("experiments")

    env_name: str = "GoNogo-v0"
    env_config: Annotated[
        str | None,
        tyro.conf.arg(help="Path to JSON file of kwargs passed to neurogym.make()"),
    ] = None

    hidden_dim: int = Field(128, ge=1)
    num_layers: int = Field(1, ge=1)
    head_type: Annotated[
        Literal["deep", "shallow"],
        tyro.conf.arg(
            help="Actor/critic head depth; shallow reads the core output directly"
        ),
    ] = "deep"
    orthogonal_init: Annotated[
        bool,
        tyro.conf.arg(help="Initialize every weight matrix orthogonally"),
    ] = False
    random_proj_dim: Annotated[
        int | None,
        tyro.conf.arg(
            help="Project observations through a fixed, untrained random linear "
            "layer of this dimension before the core (the MPN paper uses 10). "
            "None = feed raw observations."
        ),
        Field(ge=1),
    ] = None
    input_noise_scale: Annotated[
        float,
        tyro.conf.arg(
            help="Desired L2 magnitude of Gaussian noise added to the input "
            "(the MPN paper uses 0.1)."
        ),
        Field(ge=0),
    ] = 0.0
    model: Model = Field(default_factory=LSTMConfig)

    algorithm: Algorithm = Field(default_factory=A2CEpisodicConfig)

    learning_rate: float = Field(1e-4, gt=0)
    weight_decay: float = Field(0.0, ge=0)
    adam_eps: float = Field(1e-8, gt=0)
    grad_clip: float = Field(10.0, gt=0)

    seed: int = Field(42, ge=0, lt=2**32)
    device: Literal["cpu", "gpu"] = "cpu"

    tag: str | None = None
    wandb: bool = False
    wandb_project: str = "mpn-rl"
    wandb_entity: str | None = None

    @model_validator(mode="wrap")
    @classmethod
    def _friendly_errors(
        cls, data: Any, handler: ModelWrapValidatorHandler[Self]
    ) -> Self:
        try:
            return handler(data)
        except ValidationError as exc:
            lines = "\n".join(f"  - {_friendly_error(e)}" for e in exc.errors())
            summary = f"Invalid configuration:\n{lines}"
            raise PydanticCustomError(
                "invalid_config", "{summary}", {"summary": summary}
            ) from None

    @model_validator(mode="after")
    def _validate_atari(self) -> "TrainConfig":
        if not self.env_name.startswith("ALE/"):
            return self
        if not isinstance(self.algorithm, A2CVectorizedConfig):
            raise ValueError("ALE/ (Atari) envs require the a2c-vectorized algorithm.")
        if self.random_proj_dim is not None:
            raise ValueError(
                "random_proj_dim is unsupported for image (ALE/) envs; the conv "
                "encoder replaces the random projection."
            )
        if self.input_noise_scale != 0.0:
            raise ValueError(
                "input_noise_scale is undefined for image (ALE/) envs; set it to 0."
            )
        if self.env_config is not None:
            raise ValueError(
                "env_config is unsupported for image (ALE/) envs; make_atari_env uses "
                "a fixed DeepMind preprocessing pipeline and ignores neurogym kwargs."
            )
        return self

    @model_validator(mode="after")
    def _validate_orthogonal_init(self) -> "TrainConfig":
        if self.orthogonal_init and self.head_type != "shallow":
            raise ValueError(
                "orthogonal_init requires head_type='shallow'; the deep head's "
                "intermediate layers have no counterpart in the reference, so their "
                "gains would be invented."
            )
        return self

    @model_validator(mode="after")
    def _validate_input_noise(self) -> "TrainConfig":
        if self.input_noise_scale == 0.0:
            return self
        if isinstance(self.algorithm, A2CVectorizedConfig):
            raise ValueError(
                "input_noise_scale is unsupported for the a2c-vectorized and ppo "
                "algorithms; the update replays each rollout, drawing fresh noise, "
                "so the replayed policy is not the one that acted. Set it to 0."
            )
        return self


@dataclass
class TrainCommand:
    config: Annotated[
        Path | None,
        tyro.conf.arg(
            help="YAML file of TrainConfig fields; CLI flags override its values"
        ),
    ] = None
    train_config: tyro.conf.OmitSubcommandPrefixes[
        tyro.conf.OmitArgPrefixes[TrainConfig]
    ] = field(default_factory=TrainConfig)


def load_train_config(config_path: Path | None) -> TrainConfig:
    if config_path is None:
        return TrainConfig()
    with open(config_path) as f:
        return TrainConfig(**yaml.safe_load(f))


def resolve_train_config(args: list[str]) -> TrainConfig:
    first = tyro.cli(TrainCommand, args=args)
    default = TrainCommand(
        config=first.config, train_config=load_train_config(first.config)
    )
    return tyro.cli(TrainCommand, args=args, default=default).train_config
