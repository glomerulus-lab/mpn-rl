"""Environment construction and model reconstruction from saved experiment configs."""

import warnings
from typing import Any

import gymnasium
import neurogym

import mpn_rl.temporal_order_env  # noqa: F401 — registers TemporalOrder-v0 / TemporalOrder10-v0 / TemporalOrder20-v0
from mpn_rl.models.actor_critic import ActorCriticNet
from mpn_rl.models.supervised import SupervisedNet


def make_neurogym_env(env_name: str, seed: int | None = None, **env_kwargs: Any) -> Any:
    """`neurogym.make` with the cosmetic `render_modes` metadata warning filtered.

    NeuroGym's built-in env classes declare `metadata` without a `render_modes`
    key, so gymnasium warns on every construction. We don't use gymnasium
    rendering, so the warning is noise.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*metadata doesn't include `render_modes`",
            category=UserWarning,
        )
        env = neurogym.make(env_name, **env_kwargs)
    if seed is not None:
        # reset(seed=) seeds gymnasium's RNG, not NeuroGym's trial RNG — seed
        # that too so trial generation is reproducible.
        env.unwrapped.seed(seed)
        env.reset(seed=seed)
    return env


class TrialEndWrapper(gymnasium.Wrapper):
    """End the episode when a new trial starts; normalize correct-withhold reward to +1."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if info.get("new_trial", False):
            terminated = True
            # Correct No-go (withheld correctly) gives 0 reward by default; normalize to +1
            if info.get("performance") == 1 and reward == 0.0:
                reward = 1.0
        return obs, reward, terminated, truncated, info


def make_neurogym_a2c_env(
    env_name: str, env_kwargs: dict[str, Any], seed: int | None = None
) -> TrialEndWrapper:
    """neurogym env with A2C reward shaping (fail/miss = -1) and per-trial episode ends."""
    env = make_neurogym_env(env_name, seed=seed, **env_kwargs)
    for key in ("fail", "miss"):
        if key in env.unwrapped.rewards:
            env.unwrapped.rewards[key] = -1.0
    return TrialEndWrapper(env)


def create_env_from_config(config, device="cpu", max_episode_steps=500):
    """Rebuild the environment used during training from a saved config dict."""
    return make_neurogym_a2c_env(config["env_name"], config.get("env_kwargs", {}))


def load_model_from_config(config, device):
    """Reconstruct the trained model (ActorCriticNet or SupervisedNet) from config."""
    env = create_env_from_config(config, device)
    input_dim = env.observation_space.shape[0]
    output_dim = env.action_space.n
    env.close()
    algorithm = config.get("algorithm", "a2c-episodic")
    model_kwargs: dict[str, Any] = dict(
        output_dim=output_dim,
        hidden_dim=config.get("hidden_dim", 128),
        model_type=config.get("model_type", "lstm"),
        activation=config.get("activation", "tanh"),
        lambda_max=config.get("lambda_max", 0.99),
        eta_init=config.get("eta_init", 0.01),
        eta_frozen=config.get("eta_frozen", False),
        lambda_init=config.get("lambda_init", 0.99),
        lambda_frozen=config.get("lambda_frozen", False),
        num_layers=config.get("num_layers", 1),
        mpn_bias=config.get("mpn_bias", True),
        m_detach=config.get("m_detach", "none"),
        random_proj_dim=config.get("random_proj_dim"),
        input_noise_scale=config.get("input_noise_scale", 0.0),
    )
    if algorithm == "supervised":
        model = SupervisedNet(input_dim=input_dim, **model_kwargs).to(device)
    else:
        model = ActorCriticNet(obs_shape=(input_dim,), **model_kwargs).to(device)
    return model
