"""
PPO agent wrapper using stable-baselines3.

WHY PPO (Paper Section 5.4):
"PPO is a policy gradient method known for its stability and sample efficiency,
making it well-suited for financial applications where data is sequential and
policy improvements must be carefully constrained to avoid overfitting."

PPO's clipped objective prevents large policy updates — critical in finance
where a single bad update could learn catastrophic behavior.

This module wraps SB3's PPO with:
- Custom MLP policy architecture matching paper's DNN description
- Configurable hyperparameters from YAML
- TensorBoard logging for monitoring training
- Model save/load for checkpointing
"""

import logging
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
)

from portfolio_optimizer.environment.portfolio_env import PortfolioEnv

logger = logging.getLogger(__name__)


class PortfolioMetricsCallback(BaseCallback):
    """Log portfolio-specific metrics to TensorBoard during training."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_values = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "portfolio_value" in info:
                self.logger.record("portfolio/value", info["portfolio_value"])
            if "transaction_cost" in info:
                self.logger.record("portfolio/txn_cost", info["transaction_cost"])
        return True


def create_agent(
    env: PortfolioEnv,
    config: dict,
) -> PPO:
    """
    Create PPO agent with architecture from paper.

    Policy network: state → hidden layers → n_assets (softmax in env)
    Value network: state → hidden layers → 1

    Paper doesn't specify exact sizes, we use [256, 128] as reasonable
    defaults for a 70-dim state space with 5-dim actions.
    """
    ppo_config = config["ppo"]
    training_config = config["training"]

    policy_kwargs = {
        "net_arch": {
            "pi": ppo_config["policy_net"],   # policy network layers
            "vf": ppo_config["policy_net"],   # value network layers (same arch)
        },
    }

    device = training_config["device"]
    if device == "auto":
        device = "auto"

    agent = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=ppo_config["learning_rate"],
        n_steps=ppo_config["n_steps"],
        batch_size=ppo_config["batch_size"],
        n_epochs=ppo_config["n_epochs"],
        gamma=ppo_config["gamma"],
        gae_lambda=ppo_config["gae_lambda"],
        clip_range=ppo_config["clip_range"],
        ent_coef=ppo_config["ent_coef"],
        vf_coef=ppo_config["vf_coef"],
        max_grad_norm=ppo_config["max_grad_norm"],
        policy_kwargs=policy_kwargs,
        tensorboard_log=training_config["tensorboard_log"],
        seed=training_config["seed"],
        device=device,
        verbose=1,
    )

    logger.info(
        f"Created PPO agent: lr={ppo_config['learning_rate']}, "
        f"clip={ppo_config['clip_range']}, ent_coef={ppo_config['ent_coef']}, "
        f"arch={ppo_config['policy_net']}"
    )

    return agent


def train_agent(
    agent: PPO,
    config: dict,
) -> PPO:
    """Train PPO agent with callbacks for logging and checkpointing."""
    ppo_config = config["ppo"]
    training_config = config["training"]

    save_dir = Path(training_config["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        PortfolioMetricsCallback(),
        CheckpointCallback(
            save_freq=training_config["checkpoint_freq"],
            save_path=str(save_dir / "checkpoints"),
            name_prefix="ppo_portfolio",
        ),
    ]

    logger.info(f"Training for {ppo_config['total_timesteps']} timesteps...")

    agent.learn(
        total_timesteps=ppo_config["total_timesteps"],
        callback=callbacks,
        log_interval=ppo_config["log_interval"],
        progress_bar=True,
    )

    model_path = save_dir / "ppo_portfolio_final"
    agent.save(str(model_path))
    logger.info(f"Model saved to {model_path}")

    return agent


def load_agent(model_path: str, env: PortfolioEnv) -> PPO:
    """Load a previously trained agent."""
    agent = PPO.load(model_path, env=env)
    logger.info(f"Loaded model from {model_path}")
    return agent


def evaluate_agent(agent: PPO, env: PortfolioEnv) -> dict:
    """
    Run agent through environment once, collect full trajectory.
    Returns portfolio history and metrics.
    """
    obs, _ = env.reset()
    total_reward = 0.0
    steps = 0
    weight_history = []

    while True:
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        weight_history.append(info["weights"].copy())

        if terminated or truncated:
            break

    history = env.get_portfolio_history()
    returns = history["returns"]

    annualized_return = (1 + np.mean(returns)) ** 252 - 1
    annualized_vol = np.std(returns) * np.sqrt(252)
    sharpe = annualized_return / annualized_vol if annualized_vol > 0 else 0

    peak = np.maximum.accumulate(history["values"])
    drawdown = (peak - history["values"]) / np.where(peak > 0, peak, 1)
    max_drawdown = float(np.max(drawdown))

    winning_days = np.sum(returns > 0) / len(returns) if len(returns) > 0 else 0

    metrics = {
        "total_reward": total_reward,
        "steps": steps,
        "final_portfolio_value": history["values"][-1],
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
        "winning_days_ratio": winning_days,
        "portfolio_values": history["values"],
        "portfolio_returns": returns,
        "weight_history": np.array(weight_history),
    }

    return metrics
