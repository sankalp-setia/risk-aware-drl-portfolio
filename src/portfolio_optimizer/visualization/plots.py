"""
Visualization module for portfolio analysis.

Generates all plots needed to evaluate and compare strategies:
- Equity curves (portfolio value over time)
- Weight allocation pie chart and over-time area chart
- Efficient frontier scatter
- Training reward curve
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def _setup_style(config: dict):
    try:
        plt.style.use(config["visualization"]["style"])
    except Exception:
        plt.style.use("seaborn-v0_8-darkgrid")


def _save_fig(fig, name: str, config: dict):
    output_dir = Path(config["visualization"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.png"
    fig.savefig(path, dpi=config["visualization"]["dpi"], bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {path}")


def plot_equity_curves(
    results: list[dict],
    config: dict,
    title: str = "Portfolio Equity Curves",
):
    """
    Compare portfolio value over time across strategies.
    WHY: Primary visual for comparing DRL vs benchmarks (Paper Figure 4).
    """
    _setup_style(config)
    fig, ax = plt.subplots(figsize=tuple(config["visualization"]["figsize"]))

    for r in results:
        ax.plot(r["portfolio_values"], label=r["name"], linewidth=1.5)

    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Portfolio Value (normalized)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    _save_fig(fig, "equity_curves", config)


def plot_weight_allocation(
    weight_history: np.ndarray,
    asset_names: list[str],
    config: dict,
):
    """
    Area chart showing portfolio weight allocation over time.
    WHY: Shows how DRL agent shifts allocation across market regimes.
    """
    _setup_style(config)
    fig, ax = plt.subplots(figsize=tuple(config["visualization"]["figsize"]))

    ax.stackplot(
        range(len(weight_history)),
        weight_history.T,
        labels=asset_names,
        alpha=0.8,
    )

    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Portfolio Weight")
    ax.set_title("DRL Agent Weight Allocation Over Time")
    ax.legend(loc="upper left")
    ax.set_ylim(0, 1)

    _save_fig(fig, "weight_allocation", config)


def plot_weight_pie(
    weights: dict[str, float],
    config: dict,
    title: str = "Portfolio Weight Allocation",
):
    """Pie chart of final/average weights."""
    _setup_style(config)
    fig, ax = plt.subplots(figsize=(8, 8))

    labels = list(weights.keys())
    sizes = list(weights.values())

    ax.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90)
    ax.set_title(title)

    _save_fig(fig, "weight_pie", config)


def plot_efficient_frontier(
    risks: list[float],
    returns: list[float],
    optimal_risk: float,
    optimal_return: float,
    config: dict,
):
    """
    Efficient frontier with optimal portfolio marked.
    WHY: Paper Section 5.2 / Figure 1.
    """
    _setup_style(config)
    fig, ax = plt.subplots(figsize=tuple(config["visualization"]["figsize"]))

    ax.plot(risks, returns, "b-", linewidth=2, label="Efficient Frontier")
    ax.scatter(
        [optimal_risk], [optimal_return],
        color="red", marker="*", s=200, zorder=5,
        label=f"Max Sharpe (ret={optimal_return:.1%}, risk={optimal_risk:.1%})",
    )

    ax.set_xlabel("Risk (Volatility)")
    ax.set_ylabel("Expected Return")
    ax.set_title("Efficient Frontier")
    ax.legend()
    ax.grid(True, alpha=0.3)

    _save_fig(fig, "efficient_frontier", config)


def plot_drawdown(
    portfolio_values: np.ndarray,
    config: dict,
    name: str = "DRL Agent",
):
    """Plot drawdown over time."""
    _setup_style(config)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(portfolio_values, linewidth=1.5)
    ax1.set_ylabel("Portfolio Value")
    ax1.set_title(f"{name} — Portfolio Value & Drawdown")

    peak = np.maximum.accumulate(portfolio_values)
    drawdown = (peak - portfolio_values) / np.where(peak > 0, peak, 1)

    ax2.fill_between(range(len(drawdown)), drawdown, alpha=0.4, color="red")
    ax2.set_ylabel("Drawdown")
    ax2.set_xlabel("Trading Days")
    ax2.invert_yaxis()

    _save_fig(fig, "drawdown", config)


def plot_metrics_comparison(
    results: list[dict],
    config: dict,
):
    """Bar chart comparing key metrics across strategies."""
    _setup_style(config)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    names = [r["name"] for r in results]
    sharpes = [r["sharpe_ratio"] for r in results]
    returns_ = [r["annualized_return"] * 100 for r in results]
    drawdowns = [r["max_drawdown"] * 100 for r in results]

    colors = plt.cm.Set2(np.linspace(0, 1, len(names)))

    axes[0].bar(names, sharpes, color=colors)
    axes[0].set_title("Sharpe Ratio")
    axes[0].tick_params(axis="x", rotation=45)

    axes[1].bar(names, returns_, color=colors)
    axes[1].set_title("Annualized Return (%)")
    axes[1].tick_params(axis="x", rotation=45)

    axes[2].bar(names, drawdowns, color=colors)
    axes[2].set_title("Max Drawdown (%)")
    axes[2].tick_params(axis="x", rotation=45)

    fig.suptitle("Strategy Comparison", fontsize=14)
    fig.tight_layout()

    _save_fig(fig, "metrics_comparison", config)
