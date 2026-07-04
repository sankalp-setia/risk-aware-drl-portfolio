"""
Gymnasium environment for portfolio optimization.

WHY this design (Paper Section 5.4, 5.5, 6.2):
- State: market features + current portfolio weights (agent needs to know its position)
- Action: continuous weight vector, softmax-normalized (long-only, sum-to-1)
- Reward: log portfolio return minus transaction costs plus risk penalties (Eq. 9)
- Episode: one pass through the trading data

The environment simulates a portfolio manager who:
1. Observes market state at time t
2. Decides new portfolio weights
3. Holds those weights until next rebalancing
4. Receives reward = risk-adjusted return
"""

import logging

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from portfolio_optimizer.risk.constraints import (
    compute_sharpe_reward,
    drawdown_penalty,
    transaction_cost,
    volatility_penalty,
)

logger = logging.getLogger(__name__)


class PortfolioEnv(gym.Env):
    """
    Portfolio optimization environment.

    State: [market_features, current_weights]
    Action: raw weight logits → softmax → portfolio weights
    Reward: ln(portfolio_return - txn_cost) + sharpe_bonus + risk_penalties
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        features: np.ndarray,
        returns: np.ndarray,
        n_assets: int,
        config: dict,
        render_mode: str | None = None,
    ):
        super().__init__()

        self.features = features
        self.returns = returns
        self.n_assets = n_assets
        self.risk_config = config["risk"]
        self.render_mode = render_mode

        n_features = features.shape[1]
        # State = market features + current portfolio weights
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(n_features + n_assets,),
            dtype=np.float32,
        )

        # Action = raw logits for each asset (softmax applied internally)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(n_assets,),
            dtype=np.float32,
        )

        self._reset_state()

    def _reset_state(self):
        self.current_step = 0
        # Start with equal weights (Paper Eq. 6 — softmax of zeros = uniform)
        self.current_weights = np.ones(self.n_assets, dtype=np.float32) / self.n_assets
        self.portfolio_value = 1.0
        self.portfolio_values = [1.0]
        self.portfolio_returns = []

    def _get_obs(self) -> np.ndarray:
        market_features = self.features[self.current_step].astype(np.float32)
        return np.concatenate([market_features, self.current_weights])

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """Paper Eq. 6: w_i = exp(w̄_i) / Σexp(w̄_j). Enforces long-only + sum-to-1."""
        exp_logits = np.exp(logits - np.max(logits))  # numerical stability
        return exp_logits / exp_logits.sum()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        new_weights = self._softmax(action)

        # Portfolio return at this step (Paper Eq. 4)
        step_returns = self.returns[self.current_step]
        portfolio_return = np.dot(self.current_weights, step_returns)

        # Transaction cost (Paper Eq. 9: μ * Σ|A_i - W_i|)
        txn_cost = transaction_cost(
            self.current_weights,
            new_weights,
            cost_rate=self.risk_config["transaction_cost"],
        )

        # Update portfolio value
        net_return = portfolio_return - txn_cost
        self.portfolio_value *= (1 + net_return)
        self.portfolio_values.append(self.portfolio_value)
        self.portfolio_returns.append(net_return)

        # --- Reward computation ---
        # Base: log portfolio value change (Paper Eq. 9)
        if (1 + net_return) > 0:
            reward = np.log(1 + net_return)
        else:
            reward = -10.0  # catastrophic loss penalty

        # Sharpe-based reward bonus
        if len(self.portfolio_returns) >= self.risk_config["sharpe_lookback"]:
            reward += compute_sharpe_reward(
                np.array(self.portfolio_returns),
                lookback=self.risk_config["sharpe_lookback"],
                weight=self.risk_config["sharpe_reward_weight"],
            )

        # Drawdown penalty
        reward += drawdown_penalty(
            np.array(self.portfolio_values),
            threshold=self.risk_config["max_drawdown_threshold"],
            weight=self.risk_config["drawdown_penalty_weight"],
        )

        # Volatility penalty
        if len(self.portfolio_returns) >= 21:
            reward += volatility_penalty(
                np.array(self.portfolio_returns),
                cap=self.risk_config["volatility_cap"],
                weight=self.risk_config["volatility_penalty_weight"],
            )

        # Update state
        self.current_weights = new_weights.astype(np.float32)
        self.current_step += 1

        terminated = self.current_step >= len(self.features) - 1
        truncated = False

        info = {
            "portfolio_value": self.portfolio_value,
            "portfolio_return": portfolio_return,
            "transaction_cost": txn_cost,
            "weights": self.current_weights.copy(),
        }

        return self._get_obs(), float(reward), terminated, truncated, info

    def get_portfolio_history(self) -> dict:
        """Return full history for analysis after episode."""
        return {
            "values": np.array(self.portfolio_values),
            "returns": np.array(self.portfolio_returns),
        }


def create_env(
    features: np.ndarray,
    returns: np.ndarray,
    n_assets: int,
    config: dict,
) -> PortfolioEnv:
    """Factory function for creating portfolio environment."""
    return PortfolioEnv(
        features=features,
        returns=returns,
        n_assets=n_assets,
        config=config,
    )
