"""Environment construction and model reconstruction from saved experiment configs."""

import warnings
from typing import Any

import gymnasium
import neurogym
import numpy as np
from gymnasium.wrappers import (  # type: ignore[attr-defined]
    AtariPreprocessing,
    FrameStack,
    RecordEpisodeStatistics,
    TransformReward,
)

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


class FireResetEnv(gymnasium.Wrapper):
    """Press FIRE on reset for games frozen until fired (vendored from cleanrl/SB3, MIT)."""

    def __init__(self, env):
        super().__init__(env)
        assert env.unwrapped.get_action_meanings()[1] == "FIRE"
        assert len(env.unwrapped.get_action_meanings()) >= 3

    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        _, _, terminated, truncated, _ = self.env.step(1)
        if terminated or truncated:
            self.env.reset(**kwargs)
        obs, _, terminated, truncated, _ = self.env.step(2)
        if terminated or truncated:
            self.env.reset(**kwargs)
        return obs, {}


def make_atari_env(
    env_name: str, seed: int | None = None, *, training: bool
) -> gymnasium.Env[Any, Any]:
    """Build an ALE env with DeepMind preprocessing -> (1, 84, 84) uint8 observations.

    The wrapper stack and its hyperparameters (84x84 grayscale, frame-skip 4,
    30 no-op starts, reward-sign clipping, frame stacking) follow the canonical
    DQN recipe from Mnih et al. 2015 (Nature) with the evaluation-protocol fixes
    from Machado et al. 2018 (JAIR, section 3.1). Wrapper choice/order mirrors
    CleanRL's and SB3's atari_wrappers.

    training=True adds the two train-only wrappers: RecordEpisodeStatistics innermost
    (so the logged episode reward is the true unclipped score, not a clipped per-step
    sum) and reward sign-clipping. Eval omits both to report true game scores.
    """

    # frameskip=1: AtariPreprocessing does its own frame-skip; v5's built-in would double it.
    env: gymnasium.Env[Any, Any] = gymnasium.make(env_name, frameskip=1)
    if training:
        env = RecordEpisodeStatistics(env)
    # terminal_on_life_loss=False (Machado et al. 2018, section 3.1: terminate only on game
    # over, not on life loss). It also has to be False mechanically -- the vector env
    # auto-resets an env on termination, and AtariPreprocessing.reset() starts a fresh game,
    # so terminating on each life loss would discard the game's remaining lives.
    # scale_obs=False: keep uint8; GrayscaleImageEncoder divides by 255 itself.
    env = AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=False,
        grayscale_obs=True,
        scale_obs=False,
    )
    if "FIRE" in env.unwrapped.get_action_meanings():  # type: ignore[attr-defined]
        env = FireResetEnv(env)
    if training:
        # Sign-clip rewards (training only): keeps gradients scale-stable across games.
        env = TransformReward(env, lambda r: float(np.sign(r)))
    # FrameStack(1) adds the (1, 84, 84) channel axis; to stack, bump n and the encoder's in_channels.
    env = FrameStack(env, 1)
    if seed is not None:
        env.reset(seed=seed)
    return env


def is_atari(env_name: str) -> bool:
    return env_name.startswith("ALE/")


def make_a2c_env(
    env_name: str,
    seed: int | None = None,
    *,
    training: bool,
    env_kwargs: dict[str, Any],
) -> gymnasium.Env[Any, Any]:
    """Construct the A2C env for either family, dispatching on the env name.

    `training` selects the train-only wrappers: for Atari that is
    RecordEpisodeStatistics + reward sign-clipping (inside make_atari_env); for
    NeuroGym it is the outer RecordEpisodeStatistics that lets the training loop
    read episode stats. Eval (training=False) omits them.
    """
    if is_atari(env_name):
        assert not env_kwargs, f"env_kwargs unsupported for ALE env {env_name!r}"
        return make_atari_env(env_name, seed=seed, training=training)
    env: gymnasium.Env[Any, Any] = make_neurogym_a2c_env(
        env_name, env_kwargs, seed=seed
    )
    if training:
        env = RecordEpisodeStatistics(env)
    return env


def create_env_from_config(config, device="cpu", max_episode_steps=500):
    """Rebuild the environment used during training from a saved config dict."""
    return make_a2c_env(
        config["env_name"],
        training=False,
        env_kwargs=config.get("env_kwargs", {}),
    )


def load_model_from_config(config, device):
    """Reconstruct the trained model (ActorCriticNet or SupervisedNet) from config."""
    env = create_env_from_config(config, device)
    obs_shape = env.observation_space.shape  # (dim,) neurogym; (1, 84, 84) atari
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
        model = SupervisedNet(input_dim=obs_shape[0], **model_kwargs).to(device)
    else:
        model = ActorCriticNet(
            obs_shape=obs_shape,
            head_type=config.get("head_type", "deep"),
            orthogonal_init=config.get("orthogonal_init", False),
            **model_kwargs,
        ).to(device)
    return model
