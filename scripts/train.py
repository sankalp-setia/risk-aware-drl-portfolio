"""
Training script — full pipeline from data to trained PPO agent.

Usage:
    uv run python scripts/train.py
    uv run python scripts/train.py --config config/custom.yaml
    uv run python scripts/train.py --timesteps 100000
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from portfolio_optimizer.agent.ppo_agent import create_agent, evaluate_agent, train_agent
from portfolio_optimizer.data.loader import load_dataset
from portfolio_optimizer.features.technical import build_features
from portfolio_optimizer.environment.portfolio_env import create_env
from portfolio_optimizer.frontier.efficient import run_frontier_analysis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train PPO portfolio agent")
    parser.add_argument("--config", default="config/default.yaml", help="Config file path")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total_timesteps")
    parser.add_argument("--skip-frontier", action="store_true", help="Skip asset selection, use all assets")
    args = parser.parse_args()

    # --- Step 1: Load data ---
    logger.info("=" * 60)
    logger.info("STEP 1: Loading data")
    logger.info("=" * 60)
    data = load_dataset(args.config)
    config = data["config"]

    if args.timesteps:
        config["ppo"]["total_timesteps"] = args.timesteps

    # --- Step 2: Asset selection via efficient frontier ---
    if not args.skip_frontier:
        logger.info("=" * 60)
        logger.info("STEP 2: Running efficient frontier analysis")
        logger.info("=" * 60)
        frontier_result = run_frontier_analysis(config, data["train_prices"])
        selected_assets = frontier_result.selected_assets
        logger.info(f"Selected assets: {selected_assets}")
        logger.info(f"Frontier Sharpe: {frontier_result.sharpe_ratio:.3f}")
    else:
        selected_assets = config["assets"]["universe"]
        logger.info(f"Skipping frontier, using all {len(selected_assets)} assets")

    # --- Step 3: Build features for selected assets ---
    logger.info("=" * 60)
    logger.info("STEP 3: Building features")
    logger.info("=" * 60)
    train_prices = data["train_prices"][selected_assets]
    train_returns = train_prices.pct_change().dropna()
    features = build_features(train_prices, train_returns, config)

    # Align returns to features
    aligned_returns = train_returns.loc[features.index]
    logger.info(f"Feature matrix: {features.shape}, Returns: {aligned_returns.shape}")

    # --- Step 4: Create environment ---
    logger.info("=" * 60)
    logger.info("STEP 4: Creating environment")
    logger.info("=" * 60)
    env = create_env(
        features=features.values,
        returns=aligned_returns.values,
        n_assets=len(selected_assets),
        config=config,
    )
    logger.info(f"Observation space: {env.observation_space.shape}")
    logger.info(f"Action space: {env.action_space.shape}")

    # --- Step 5: Create and train agent ---
    logger.info("=" * 60)
    logger.info("STEP 5: Training PPO agent")
    logger.info("=" * 60)
    agent = create_agent(env, config)
    agent = train_agent(agent, config)

    # --- Step 6: Evaluate on training data ---
    logger.info("=" * 60)
    logger.info("STEP 6: Training set evaluation")
    logger.info("=" * 60)
    metrics = evaluate_agent(agent, env)

    logger.info(f"Final portfolio value: {metrics['final_portfolio_value']:.4f}")
    logger.info(f"Annualized return: {metrics['annualized_return']:.2%}")
    logger.info(f"Annualized volatility: {metrics['annualized_volatility']:.2%}")
    logger.info(f"Sharpe ratio: {metrics['sharpe_ratio']:.3f}")
    logger.info(f"Max drawdown: {metrics['max_drawdown']:.2%}")
    logger.info(f"Winning days: {metrics['winning_days_ratio']:.2%}")

    # Save selected assets for backtest/evaluate scripts
    np.save("models/selected_assets.npy", np.array(selected_assets))
    logger.info("Training complete. Run scripts/backtest.py next.")


if __name__ == "__main__":
    main()


