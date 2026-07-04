"""
Backtesting script — evaluate trained agent on test data against benchmarks.

Usage:
    uv run python scripts/backtest.py
    uv run python scripts/backtest.py --model models/ppo_portfolio_final.zip
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from portfolio_optimizer.agent.ppo_agent import evaluate_agent, load_agent
from portfolio_optimizer.backtesting.engine import run_backtest
from portfolio_optimizer.data.loader import load_dataset
from portfolio_optimizer.environment.portfolio_env import create_env
from portfolio_optimizer.features.technical import build_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Backtest trained PPO agent")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--model", default="models/ppo_portfolio_final.zip")
    args = parser.parse_args()

    # Load data
    data = load_dataset(args.config)
    config = data["config"]

    # Load selected assets from training
    assets_path = Path("models/selected_assets.npy")
    if assets_path.exists():
        selected_assets = list(np.load(str(assets_path), allow_pickle=True))
    else:
        logger.warning("No selected_assets.npy found, using first 5 from universe")
        selected_assets = config["assets"]["universe"][:5]

    logger.info(f"Assets: {selected_assets}")

    # Build test features
    test_prices = data["test_prices"][selected_assets]
    test_returns = test_prices.pct_change().dropna()
    test_features = build_features(test_prices, test_returns, config)
    aligned_test_returns = test_returns.loc[test_features.index]

    logger.info(f"Test features: {test_features.shape}, Returns: {aligned_test_returns.shape}")

    # Create test environment
    test_env = create_env(
        features=test_features.values,
        returns=aligned_test_returns.values,
        n_assets=len(selected_assets),
        config=config,
    )

    # Load and evaluate agent
    agent = load_agent(args.model, test_env)
    metrics = evaluate_agent(agent, test_env)

    # Run benchmarks
    table, results = run_backtest(
        drl_returns=metrics["portfolio_returns"],
        test_returns=aligned_test_returns.values,
        train_prices=data["train_prices"],
        tickers=selected_assets,
    )

    # Print comparison table
    print("\n" + "=" * 80)
    print("BACKTEST RESULTS")
    print("=" * 80)
    print(table.to_string(index=False))
    print("=" * 80)

    # Save results
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "backtest_results.csv", index=False)

    # Save metrics for evaluation script
    np.savez(
        output_dir / "backtest_data.npz",
        drl_values=metrics["portfolio_values"],
        drl_returns=metrics["portfolio_returns"],
        weight_history=metrics["weight_history"],
        allow_pickle=True,
    )

    # Save benchmark results (exclude DRL — already saved in backtest_data.npz)
    benchmark_values = {}
    for r in results:
        if r["name"] != "DRL (PPO)":
            benchmark_values[r["name"]] = r["portfolio_values"]
    np.savez(output_dir / "benchmark_data.npz", **{k.replace(" ", "_"): v for k, v in benchmark_values.items()})

    logger.info(f"Results saved to {output_dir}/")


if __name__ == "__main__":
    main()
