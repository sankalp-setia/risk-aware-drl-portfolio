"""
Evaluation script — generate all plots and visualizations.

Usage:
    uv run python scripts/evaluate.py
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from portfolio_optimizer.data.loader import load_dataset
from portfolio_optimizer.frontier.efficient import generate_frontier_points
from portfolio_optimizer.visualization.plots import (
    plot_drawdown,
    plot_efficient_frontier,
    plot_equity_curves,
    plot_metrics_comparison,
    plot_weight_allocation,
    plot_weight_pie,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Generate evaluation plots")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    data = load_dataset(args.config)
    config = data["config"]

    output_dir = Path("outputs")
    backtest_file = output_dir / "backtest_data.npz"
    benchmark_file = output_dir / "benchmark_data.npz"

    if not backtest_file.exists():
        logger.error("No backtest data found. Run scripts/backtest.py first.")
        sys.exit(1)

    # Load backtest results
    bt_data = np.load(str(backtest_file), allow_pickle=True)
    drl_values = bt_data["drl_values"]
    weight_history = bt_data["weight_history"]

    # Load benchmark results
    bm_data = dict(np.load(str(benchmark_file), allow_pickle=True))

    # Load selected assets
    assets_path = Path("models/selected_assets.npy")
    selected_assets = list(np.load(str(assets_path), allow_pickle=True)) if assets_path.exists() else config["assets"]["universe"][:5]

    # --- Plot 1: Equity curves ---
    logger.info("Generating equity curves...")
    results_for_plot = [{"name": "DRL (PPO)", "portfolio_values": drl_values}]
    for key, values in bm_data.items():
        name = key.replace("_", " ").replace("&", "&")
        results_for_plot.append({"name": name, "portfolio_values": values})
    plot_equity_curves(results_for_plot, config)

    # --- Plot 2: Weight allocation over time ---
    logger.info("Generating weight allocation plot...")
    plot_weight_allocation(weight_history, selected_assets, config)

    # --- Plot 3: Weight pie chart (average weights) ---
    avg_weights = dict(zip(selected_assets, weight_history.mean(axis=0)))
    plot_weight_pie(avg_weights, config, title="Average DRL Weight Allocation")

    # --- Plot 4: DRL drawdown ---
    logger.info("Generating drawdown plot...")
    plot_drawdown(drl_values, config)

    # --- Plot 5: Efficient frontier ---
    # WHY: Skip re-running 3003-combo frontier selection — use assets already
    # selected during training. compute_efficient_frontier on subset is fast (~1s).
    logger.info("Generating efficient frontier plot...")
    subset_prices = data["train_prices"][selected_assets]
    from pypfopt import EfficientFrontier, expected_returns, risk_models
    mu = expected_returns.mean_historical_return(subset_prices)
    cov = risk_models.sample_cov(subset_prices)
    ef = EfficientFrontier(mu, cov)
    ef.max_sharpe()
    opt_ret, opt_vol, _ = ef.portfolio_performance()
    risks, returns = generate_frontier_points(subset_prices, n_points=50)
    plot_efficient_frontier(risks, returns, opt_vol, opt_ret, config)

    # --- Plot 6: Metrics comparison bar chart ---
    logger.info("Generating metrics comparison...")
    drl_returns = bt_data["drl_returns"]
    ann_ret = (1 + np.mean(drl_returns)) ** 252 - 1
    ann_vol = np.std(drl_returns) * np.sqrt(252)

    peak = np.maximum.accumulate(drl_values)
    dd = (peak - drl_values) / np.where(peak > 0, peak, 1)

    comparison_results = [{
        "name": "DRL (PPO)",
        "annualized_return": ann_ret,
        "sharpe_ratio": ann_ret / ann_vol if ann_vol > 1e-8 else 0,
        "max_drawdown": float(np.max(dd)),
    }]

    for key, values in bm_data.items():
        rets = np.diff(values) / values[:-1]
        ar = (1 + np.mean(rets)) ** 252 - 1
        av = np.std(rets) * np.sqrt(252)
        p = np.maximum.accumulate(values)
        d = (p - values) / np.where(p > 0, p, 1)
        comparison_results.append({
            "name": key.replace("_", " "),
            "annualized_return": ar,
            "sharpe_ratio": ar / av if av > 1e-8 else 0,
            "max_drawdown": float(np.max(d)),
        })

    plot_metrics_comparison(comparison_results, config)

    logger.info(f"All plots saved to {config['visualization']['output_dir']}/")


if __name__ == "__main__":
    main()
