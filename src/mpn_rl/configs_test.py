import tempfile
from pathlib import Path
from textwrap import dedent

import pytest
from pydantic import ValidationError

from mpn_rl.configs import (
    A2CEpisodicConfig,
    A2CVectorizedConfig,
    MPNConfig,
    PPOConfig,
    TrainConfig,
    resolve_train_config,
)


def test_resolve_train_config_uses_defaults_without_config() -> None:
    assert resolve_train_config([]).model.model_type == "lstm"


def test_resolve_train_config_applies_config_file() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "config.yaml"
        path.write_text("model:\n  model_type: mpn\n  eta_init: 0.5")
        cfg = resolve_train_config(["--config", str(path)])
    assert isinstance(cfg.model, MPNConfig)
    assert cfg.model.eta_init == 0.5


def test_resolve_train_config_cli_overrides_config_file() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "config.yaml"
        path.write_text("model:\n  model_type: mpn\n  eta_init: 0.5")
        cfg = resolve_train_config(["--config", str(path), "mpn", "--eta-init", "0.7"])
    assert isinstance(cfg.model, MPNConfig)
    assert cfg.model.eta_init == 0.7


def test_m_detach_all_accepts_frozen_eta_and_lambda() -> None:
    MPNConfig(m_detach="all", eta_frozen=True, lambda_frozen=True)


def test_m_detach_all_rejects_unfrozen_eta_or_lambda() -> None:
    for eta_frozen, lambda_frozen in [(False, False), (True, False), (False, True)]:
        with pytest.raises(ValidationError):
            MPNConfig(
                m_detach="all", eta_frozen=eta_frozen, lambda_frozen=lambda_frozen
            )


def test_m_detach_update_allows_learned_eta_and_lambda() -> None:
    MPNConfig(m_detach="update")


def test_lambda_init_at_max_is_allowed() -> None:
    MPNConfig(lambda_init=0.9, lambda_max=0.9)


def test_lambda_init_above_max_is_rejected() -> None:
    with pytest.raises(ValidationError):
        MPNConfig(lambda_init=0.999, lambda_max=0.99)


def test_vectorized_budget_accepts_exactly_one_rollout() -> None:
    A2CVectorizedConfig(num_envs=8, num_steps=128, total_frames=1024)


def test_vectorized_budget_rejects_below_one_rollout() -> None:
    with pytest.raises(ValidationError):
        A2CVectorizedConfig(num_envs=8, num_steps=128, total_frames=1023)


def test_missing_discriminator_is_explained() -> None:
    with pytest.raises(ValidationError) as exc:
        TrainConfig(algorithm={"gamma": 0.9})
    (error,) = exc.value.errors()
    assert error["type"] == "invalid_config"
    assert (
        error["msg"]
        == dedent("""\
        Invalid configuration:
          - algorithm: no algorithm selected — set 'algorithm' to one of: a2c-episodic, a2c-vectorized, ppo, supervised.""")
    )


def test_missing_model_discriminator_is_explained() -> None:
    with pytest.raises(ValidationError) as exc:
        TrainConfig(model={"eta_init": 0.5})
    (error,) = exc.value.errors()
    assert (
        error["msg"]
        == dedent("""\
        Invalid configuration:
          - model: no model selected — set 'model_type' to one of: lstm, rnn, mpn, mpn-frozen.""")
    )


def test_unknown_algorithm_is_explained() -> None:
    with pytest.raises(ValidationError) as exc:
        TrainConfig(algorithm={"algorithm": "a3c"})
    (error,) = exc.value.errors()
    assert (
        error["msg"]
        == dedent("""\
        Invalid configuration:
          - algorithm: unknown algorithm 'a3c' — choose one of: a2c-episodic, a2c-vectorized, ppo, supervised.""")
    )


def test_unknown_model_is_explained() -> None:
    with pytest.raises(ValidationError) as exc:
        TrainConfig(model={"model_type": "gru"})
    (error,) = exc.value.errors()
    assert error["msg"] == dedent("""\
        Invalid configuration:
          - model: unknown model 'gru' — choose one of: lstm, rnn, mpn, mpn-frozen.""")


def test_unrecognized_field_reports_its_dotted_path() -> None:
    with pytest.raises(ValidationError) as exc:
        TrainConfig(algorithm={"algorithm": "supervised", "gamma": 0.9})
    (error,) = exc.value.errors()
    assert error["msg"] == dedent("""\
        Invalid configuration:
          - algorithm.supervised.gamma: unrecognized field.""")


def test_multiple_errors_are_listed_together() -> None:
    with pytest.raises(ValidationError) as exc:
        TrainConfig(hidden_dim=0, seed=-1)
    (error,) = exc.value.errors()
    assert error["msg"] == dedent("""\
        Invalid configuration:
          - hidden_dim: Input should be greater than or equal to 1.
          - seed: Input should be greater than or equal to 0.""")


def test_other_errors_fall_back_to_pydantic_wording() -> None:
    with pytest.raises(ValidationError) as exc:
        TrainConfig(learning_rate=0)
    (error,) = exc.value.errors()
    assert error["msg"] == dedent("""\
        Invalid configuration:
          - learning_rate: Input should be greater than 0.""")


def test_atari_env_accepts_vectorized_pixel_config() -> None:
    TrainConfig(env_name="ALE/Pong-v5", algorithm=A2CVectorizedConfig())


def test_atari_env_rejects_non_vectorized_algorithm() -> None:
    with pytest.raises(ValidationError):
        TrainConfig(env_name="ALE/Pong-v5")


def test_atari_env_rejects_random_proj_dim() -> None:
    with pytest.raises(ValidationError):
        TrainConfig(
            env_name="ALE/Pong-v5", algorithm=A2CVectorizedConfig(), random_proj_dim=10
        )


def test_atari_env_rejects_input_noise() -> None:
    with pytest.raises(ValidationError):
        TrainConfig(
            env_name="ALE/Pong-v5",
            algorithm=A2CVectorizedConfig(),
            input_noise_scale=0.1,
        )


def test_atari_env_rejects_env_config() -> None:
    with pytest.raises(ValidationError):
        TrainConfig(
            env_name="ALE/Pong-v5",
            algorithm=A2CVectorizedConfig(),
            env_config="kwargs.json",
        )


def test_input_noise_rejected_for_a2c_vectorized() -> None:
    with pytest.raises(ValidationError):
        TrainConfig(algorithm=A2CVectorizedConfig(), input_noise_scale=0.1)


def test_input_noise_rejected_for_ppo() -> None:
    with pytest.raises(ValidationError):
        TrainConfig(algorithm=PPOConfig(), input_noise_scale=0.1)


def test_input_noise_accepted_for_a2c_episodic() -> None:
    TrainConfig(algorithm=A2CEpisodicConfig(), input_noise_scale=0.1)


def test_from_a2c_vectorized_config_carries_the_shared_fields() -> None:
    ppo = PPOConfig.from_a2c_vectorized_config(
        A2CVectorizedConfig(
            num_envs=4,
            num_steps=32,
            total_frames=2048,
            gamma=0.9,
            gae_lambda=0.8,
            entropy_coef=0.02,
            value_coef=0.25,
            normalize_advantages=False,
            anneal_lr=False,
            eval_max_episode_steps=200,
            eval_every_n_iters=5,
            num_eval_episodes=3,
            best_model_eval_window=7,
        )
    )

    assert ppo.num_envs == 4
    assert ppo.num_steps == 32
    assert ppo.total_frames == 2048
    assert ppo.gamma == 0.9
    assert ppo.gae_lambda == 0.8
    assert ppo.entropy_coef == 0.02
    assert ppo.value_coef == 0.25
    assert ppo.normalize_advantages is False
    assert ppo.anneal_lr is False
    assert ppo.eval_max_episode_steps == 200
    assert ppo.eval_every_n_iters == 5
    assert ppo.num_eval_episodes == 3
    assert ppo.best_model_eval_window == 7


def test_from_a2c_vectorized_config_selects_the_ppo_algorithm() -> None:
    ppo = PPOConfig.from_a2c_vectorized_config(A2CVectorizedConfig())

    assert ppo.algorithm == "ppo"


def test_from_a2c_vectorized_config_takes_one_update_epoch() -> None:
    ppo = PPOConfig.from_a2c_vectorized_config(A2CVectorizedConfig())

    assert ppo.update_epochs == 1


def test_from_a2c_vectorized_config_takes_one_minibatch() -> None:
    ppo = PPOConfig.from_a2c_vectorized_config(A2CVectorizedConfig())

    assert ppo.num_minibatches == 1


def test_ppo_config_accepts_num_minibatches_dividing_num_envs() -> None:
    config = PPOConfig(num_envs=8, num_minibatches=2)

    assert config.num_minibatches == 2


def test_ppo_config_rejects_num_minibatches_not_dividing_num_envs() -> None:
    with pytest.raises(ValidationError, match="must be divisible by num_minibatches"):
        PPOConfig(num_envs=8, num_minibatches=3)


def test_orthogonal_init_rejected_with_the_deep_head() -> None:
    with pytest.raises(ValidationError, match="head_type='shallow'"):
        TrainConfig(orthogonal_init=True, head_type="deep")


def test_orthogonal_init_accepted_with_the_shallow_head() -> None:
    config = TrainConfig(orthogonal_init=True, head_type="shallow")

    assert config.orthogonal_init is True
