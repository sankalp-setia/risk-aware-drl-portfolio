"""
Efficient frontier analysis and asset selection.

WHY (Paper Section 5.2, 9.1):
The paper uses the efficient frontier to select the optimal subset of assets
from a larger universe. They iterate all N-choose-K combinations and pick
the set with the highest Sharpe ratio. The selected assets (MA, UNH, INTC,
NVDA, HD) are then used for the RL portfolio allocation.

This module:
1. Computes expected returns and covariance matrix
2. Runs mean-variance optimization (max Sharpe portfolio)
3. Generates efficient frontier curve
4. Selects best K-asset subset from N candidates
5. Computes discrete allocation for a given budget
"""

import itertools
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, expected_returns, risk_models
from pypfopt.discrete_allocation import DiscreteAllocation, get_latest_prices

logger = logging.getLogger(__name__)


@dataclass
class FrontierResult:
    selected_assets: list[str]
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float
    discrete_allocation: dict[str, int] | None = None
    leftover: float = 0.0


def compute_efficient_frontier(
    prices: pd.DataFrame,
    risk_free_rate: float = 0.0,
) -> tuple[EfficientFrontier, dict]:
    """Run mean-variance optimization on given prices. Returns max Sharpe portfolio."""
    mu = expected_returns.mean_historical_return(prices)
    cov = risk_models.sample_cov(prices)

    ef = EfficientFrontier(mu, cov)
    weights = ef.max_sharpe(risk_free_rate=risk_free_rate)
    cleaned_weights = ef.clean_weights()
    performance = ef.portfolio_performance(risk_free_rate=risk_free_rate)

    return ef, {
        "weights": dict(cleaned_weights),
        "expected_return": performance[0],
        "volatility": performance[1],
        "sharpe_ratio": performance[2],
    }


def select_best_subset(
    prices: pd.DataFrame,
    n_select: int = 5,
    risk_free_rate: float = 0.0,
    max_combinations: int = 5000,
) -> FrontierResult:
    """
    Iterate N-choose-K asset combinations, find highest Sharpe ratio subset.

    WHY: Paper Section 9.1 — "All possible combinations of five assets were
    iterated by the model in order to identify the optimal asset mix through
    comparisons of expected returns, risk, and Sharpe ratios."

    For 15-choose-5 = 3003 combinations, this is tractable.
    We cap at max_combinations for larger universes.
    """
    all_tickers = list(prices.columns)
    n_total = len(all_tickers)

    if n_select >= n_total:
        logger.warning(f"n_select ({n_select}) >= n_assets ({n_total}), using all assets")
        _, result = compute_efficient_frontier(prices, risk_free_rate)
        return FrontierResult(
            selected_assets=all_tickers,
            weights=result["weights"],
            expected_return=result["expected_return"],
            volatility=result["volatility"],
            sharpe_ratio=result["sharpe_ratio"],
        )

    combos = list(itertools.combinations(all_tickers, n_select))
    if len(combos) > max_combinations:
        logger.warning(
            f"Too many combos ({len(combos)}), sampling {max_combinations}"
        )
        rng = np.random.default_rng(42)
        indices = rng.choice(len(combos), size=max_combinations, replace=False)
        combos = [combos[i] for i in indices]

    logger.info(f"Evaluating {len(combos)} combinations of {n_select} assets from {n_total}")

    best_sharpe = -np.inf
    best_result = None
    best_assets = None
    failures = 0

    for combo in combos:
        subset_prices = prices[list(combo)]
        try:
            _, result = compute_efficient_frontier(subset_prices, risk_free_rate)
            if result["sharpe_ratio"] > best_sharpe:
                best_sharpe = result["sharpe_ratio"]
                best_result = result
                best_assets = list(combo)
        except Exception:
            failures += 1
            continue

    if best_result is None:
        raise RuntimeError("No valid portfolio found across all combinations")

    if failures > 0:
        logger.warning(f"{failures} combinations failed optimization")

    logger.info(
        f"Best subset: {best_assets} | "
        f"Sharpe: {best_result['sharpe_ratio']:.3f} | "
        f"Return: {best_result['expected_return']:.1%} | "
        f"Vol: {best_result['volatility']:.1%}"
    )

    return FrontierResult(
        selected_assets=best_assets,
        weights=best_result["weights"],
        expected_return=best_result["expected_return"],
        volatility=best_result["volatility"],
        sharpe_ratio=best_result["sharpe_ratio"],
    )


def compute_discrete_allocation(
    prices: pd.DataFrame,
    weights: dict[str, float],
    budget: float = 10000,
) -> tuple[dict[str, int], float]:
    """
    Convert continuous weights to discrete share counts given a budget.
    WHY: Paper Table 5 shows discrete allocation (e.g., INTC=12, MA=7, UNH=4).
    """
    latest_prices = get_latest_prices(prices)
    da = DiscreteAllocation(weights, latest_prices, total_portfolio_value=budget)
    allocation, leftover = da.greedy_portfolio()
    return allocation, leftover


def generate_frontier_points(
    prices: pd.DataFrame,
    n_points: int = 100,
    risk_free_rate: float = 0.0,
) -> tuple[list[float], list[float]]:
    """Generate (risk, return) points along the efficient frontier for plotting."""
    mu = expected_returns.mean_historical_return(prices)
    cov = risk_models.sample_cov(prices)

    risks = []
    returns = []

    for target_return in np.linspace(mu.min(), mu.max(), n_points):
        try:
            ef = EfficientFrontier(mu, cov)
            ef.efficient_return(target_return)
            ret, risk, _ = ef.portfolio_performance(risk_free_rate=risk_free_rate)
            risks.append(risk)
            returns.append(ret)
        except Exception:
            continue

    return risks, returns


def run_frontier_analysis(config: dict, prices: pd.DataFrame) -> FrontierResult:
    """Full frontier pipeline: select assets, compute allocation."""
    result = select_best_subset(
        prices=prices,
        n_select=config["assets"]["n_select"],
    )

    subset_prices = prices[result.selected_assets]
    allocation, leftover = compute_discrete_allocation(
        prices=subset_prices,
        weights=result.weights,
        budget=config["assets"]["budget"],
    )

    result.discrete_allocation = allocation
    result.leftover = leftover

    logger.info(f"Discrete allocation: {allocation} | Leftover: ${leftover:.2f}")

    return result
