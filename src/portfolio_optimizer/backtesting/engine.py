"""
Backtesting engine for evaluating portfolio strategies.

WHY (Paper Section 8):
"The performance of our DRL model against traditional benchmark strategies
was evaluated, including mean-variance optimized portfolios and equal-weighted
portfolios."

This module:
1. Runs the DRL agent on out-of-sample test data
2. Runs benchmark strategies on the same data
3. Computes standard financial metrics for comparison
"""

import logging

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, expected_returns, risk_models

logger = logging.getLogger(__name__)


def equal_weight_strategy(returns: np.ndarray) -> np.ndarray:
    """
    1/N portfolio: equal allocation across all assets.
    WHY: Simplest benchmark. Surprisingly hard to beat in practice.
    """
    n_assets = returns.shape[1]
    weights = np.ones(n_assets) / n_assets
    portfolio_returns = returns @ weights
    return portfolio_returns


def buy_and_hold_strategy(returns: np.ndarray) -> np.ndarray:
    """
    Buy equal weight at start, never rebalance.
    WHY: Tests whether active rebalancing adds value over passive holding.
    Weights drift with price changes (no turnover cost).
    """
    n_assets = returns.shape[1]
    weights = np.ones(n_assets) / n_assets

    portfolio_returns = np.zeros(len(returns))
    for t in range(len(returns)):
        portfolio_returns[t] = np.dot(weights, returns[t])
        # Weights drift with returns (no rebalancing)
        weights = weights * (1 + returns[t])
        weights = weights / weights.sum()

    return portfolio_returns


def mean_variance_strategy(
    train_prices: pd.DataFrame,
    test_returns: np.ndarray,
    tickers: list[str],
) -> np.ndarray:
    """
    Static mean-variance optimal weights computed on training data, applied to test.
    WHY: Classical Markowitz benchmark from Paper Section 5.2.
    """
    mu = expected_returns.mean_historical_return(train_prices[tickers])
    cov = risk_models.sample_cov(train_prices[tickers])

    ef = EfficientFrontier(mu, cov)
    ef.max_sharpe()
    weights = ef.clean_weights()

    weight_array = np.array([weights.get(t, 0.0) for t in tickers])
    portfolio_returns = test_returns @ weight_array

    logger.info(f"Mean-variance weights: {dict(zip(tickers, weight_array.round(3)))}")
    return portfolio_returns


def compute_metrics(
    returns: np.ndarray,
    name: str,
    initial_value: float = 1.0,
) -> dict:
    """
    Compute standard portfolio metrics.
    Paper Table 6 metrics: annualized return, volatility, Sharpe, winning days ratio.
    """
    values = initial_value * np.cumprod(1 + returns)
    values = np.insert(values, 0, initial_value)

    ann_return = (1 + np.mean(returns)) ** 252 - 1
    ann_vol = np.std(returns) * np.sqrt(252)
    sharpe = ann_return / ann_vol if ann_vol > 1e-8 else 0.0

    peak = np.maximum.accumulate(values)
    drawdown = (peak - values) / np.where(peak > 0, peak, 1)
    max_dd = float(np.max(drawdown))

    winning_days = float(np.sum(returns > 0)) / len(returns)

    # Information ratio (excess return / tracking error vs equal weight)
    excess = returns - np.mean(returns)
    tracking_error = np.std(excess)
    info_ratio = np.mean(excess) / tracking_error if tracking_error > 1e-8 else 0.0

    cumulative_return = float(values[-1] / values[0] - 1)

    return {
        "name": name,
        "annualized_return": ann_return,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "winning_days_ratio": winning_days,
        "information_ratio": info_ratio,
        "cumulative_return": cumulative_return,
        "portfolio_values": values,
    }


def run_backtest(
    drl_returns: np.ndarray,
    test_returns: np.ndarray,
    train_prices: pd.DataFrame,
    tickers: list[str],
) -> pd.DataFrame:
    """
    Run all strategies on test data, return comparison table.
    """
    results = []

    # DRL agent
    results.append(compute_metrics(drl_returns, "DRL (PPO)"))

    # Equal weight
    ew_returns = equal_weight_strategy(test_returns)
    results.append(compute_metrics(ew_returns, "Equal Weight"))

    # Buy and hold
    bh_returns = buy_and_hold_strategy(test_returns)
    results.append(compute_metrics(bh_returns, "Buy & Hold"))

    # Mean-variance
    try:
        mv_returns = mean_variance_strategy(train_prices, test_returns, tickers)
        results.append(compute_metrics(mv_returns, "Mean-Variance"))
    except Exception as e:
        logger.warning(f"Mean-variance strategy failed: {e}")

    # Build comparison table
    rows = []
    for r in results:
        rows.append({
            "Strategy": r["name"],
            "Ann. Return": f"{r['annualized_return']:.2%}",
            "Ann. Volatility": f"{r['annualized_volatility']:.2%}",
            "Sharpe Ratio": f"{r['sharpe_ratio']:.3f}",
            "Max Drawdown": f"{r['max_drawdown']:.2%}",
            "Winning Days": f"{r['winning_days_ratio']:.2%}",
            "Cumulative Return": f"{r['cumulative_return']:.2%}",
        })

    table = pd.DataFrame(rows)
    logger.info(f"\n{table.to_string(index=False)}")

    return table, results
