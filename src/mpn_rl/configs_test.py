import tempfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from mpn_rl.configs import MPNConfig, resolve_train_config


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
