"""
Risk control mechanisms for portfolio optimization.

WHY (Paper Section 2.1, Goal 3):
"Integrate risk management techniques directly into the DRL framework,
including constraints on maximum drawdown, portfolio volatility, and
other relevant risk measures."

These functions compute penalties that get added to the reward signal,
steering the agent away from excessive risk without hard-clipping actions.
"""

import numpy as np


def compute_max_drawdown(portfolio_values: np.ndarray) -> float:
    """
    Maximum peak-to-trough decline.
    Returns value between 0 and 1 (0 = no drawdown, 1 = total loss).
    """
    peak = np.maximum.accumulate(portfolio_values)
    drawdown = (peak - portfolio_values) / np.where(peak > 0, peak, 1)
    return float(np.max(drawdown))


def compute_current_drawdown(portfolio_values: np.ndarray) -> float:
    """Current drawdown from most recent peak."""
    peak = np.maximum.accumulate(portfolio_values)
    if peak[-1] <= 0:
        return 0.0
    return float((peak[-1] - portfolio_values[-1]) / peak[-1])


def drawdown_penalty(
    portfolio_values: np.ndarray,
    threshold: float = 0.15,
    weight: float = 2.0,
) -> float:
    """
    Penalty when drawdown exceeds threshold.
    WHY: Paper mentions max drawdown constraint. Soft penalty > hard constraint
    because hard constraints cause gradient issues in RL.
    Returns negative value (penalty) or 0.
    """
    dd = compute_current_drawdown(portfolio_values)
    if dd > threshold:
        return -weight * (dd - threshold)
    return 0.0


def compute_rolling_volatility(
    returns: np.ndarray,
    window: int = 21,
) -> float:
    """Annualized rolling volatility from recent returns."""
    if len(returns) < window:
        return 0.0
    recent = returns[-window:]
    return float(np.std(recent) * np.sqrt(252))


def volatility_penalty(
    returns: np.ndarray,
    cap: float = 0.25,
    window: int = 21,
    weight: float = 1.0,
) -> float:
    """
    Penalty when annualized volatility exceeds cap.
    WHY: Paper integrates volatility constraints into reward.
    """
    vol = compute_rolling_volatility(returns, window)
    if vol > cap:
        return -weight * (vol - cap)
    return 0.0


def transaction_cost(
    old_weights: np.ndarray,
    new_weights: np.ndarray,
    cost_rate: float = 0.001,
) -> float:
    """
    Transaction cost from rebalancing.
    Paper Eq. 9: μ * Σ|A_i - W_i|
    WHY: Penalizes excessive trading (turnover).
    """
    return cost_rate * float(np.sum(np.abs(new_weights - old_weights)))


def compute_sharpe_reward(
    returns: np.ndarray,
    lookback: int = 30,
    weight: float = 1.0,
) -> float:
    """
    Rolling Sharpe ratio as reward component.
    WHY: Paper's core objective (Eq. 1-2). Direct Sharpe optimization
    in reward signal addresses the over-conservative convergence problem.
    """
    if len(returns) < lookback:
        return 0.0
    recent = returns[-lookback:]
    mean_ret = np.mean(recent)
    std_ret = np.std(recent)
    if std_ret < 1e-8:
        return 0.0
    sharpe = mean_ret / std_ret * np.sqrt(252)
    return weight * sharpe
