# Risk-Aware Deep Reinforcement Learning for Dynamic Portfolio Optimization

Implementation of the paper [arXiv:2511.11481](https://arxiv.org/abs/2511.11481) — a deep reinforcement learning framework that uses Proximal Policy Optimization (PPO) with risk-aware reward shaping for dynamic portfolio allocation.

## What This Does

An RL agent learns to allocate capital across a portfolio of stocks by:
1. Observing market state (prices, technical indicators, covariance structure)
2. Outputting portfolio weights (long-only, sum-to-1 via softmax)
3. Receiving rewards based on risk-adjusted returns (Sharpe ratio + drawdown/volatility penalties)
4. Improving its policy via PPO over many episodes of historical data

The agent is benchmarked against equal-weight, mean-variance, and buy-and-hold strategies.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        PIPELINE                              │
│                                                              │
│  Yahoo Finance ──→ Data Loader ──→ Feature Engineering       │
│                                         │                    │
│                                         ▼                    │
│                    Efficient Frontier (asset selection)       │
│                                         │                    │
│                                         ▼                    │
│                    Gymnasium Environment (state/action/reward)│
│                                         │                    │
│                                         ▼                    │
│                    PPO Agent (stable-baselines3)              │
│                         │              │                     │
│                    Train/Val        Backtest                  │
│                                         │                    │
│                                         ▼                    │
│                    Evaluation (metrics + plots)               │
└─────────────────────────────────────────────────────────────┘
```

## Key Components

### Data Pipeline (`src/portfolio_optimizer/data/`)
- Fetches daily adjusted close prices from Yahoo Finance
- Handles missing values, computes returns and log-returns
- Splits data chronologically into train/validation/test sets
- Caches data locally to avoid redundant API calls

### Feature Engineering (`src/portfolio_optimizer/features/`)
- Technical indicators: SMA, RSI, MACD, Bollinger Bands
- Rolling volatility and covariance matrix
- Feature normalization (z-score)

### Efficient Frontier (`src/portfolio_optimizer/frontier/`)
- Mean-variance optimization using PyPortfolioOpt
- Iterates asset combinations to find the highest Sharpe ratio subset
- Generates efficient frontier visualization
- Computes discrete share allocation for a given budget

### RL Environment (`src/portfolio_optimizer/environment/`)
- Custom Gymnasium environment for portfolio optimization
- **State:** prices + technical indicators + current weights + covariance features
- **Action:** continuous weight vector, softmax-normalized to enforce long-only constraint
- **Reward (Paper Eq. 9):** `R = ln(portfolio_value_change - transaction_cost)` with Sharpe bonus and risk penalties

### PPO Agent (`src/portfolio_optimizer/agent/`)
- Wraps stable-baselines3 PPO with custom MLP policy
- Policy network: state → 256 → 128 → n_assets (softmax)
- Value network: state → 256 → 128 → 1
- Configurable hyperparameters via YAML

### Risk Controls (`src/portfolio_optimizer/risk/`)
- Maximum drawdown tracking and penalty
- Rolling portfolio volatility constraint
- Transaction cost penalty: `μ × Σ|w_new - w_old|`

### Backtesting (`src/portfolio_optimizer/backtesting/`)
- Walk-forward out-of-sample evaluation
- Benchmarks: equal-weight, mean-variance optimized, buy-and-hold
- Metrics: Sharpe ratio, annualized return, annualized volatility, max drawdown, winning days ratio, information ratio

## Quick Start

### Prerequisites
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager

### Setup
```bash
cd risk-aware-drl-portfolio
uv sync
```

### Train
```bash
.venv/bin/python scripts/train.py
```

### Backtest
```bash
.venv/bin/python scripts/backtest.py
```

### Evaluate
```bash
.venv/bin/python scripts/evaluate.py
```

### Custom Config
Edit `config/default.yaml` to change:
- Asset universe (any Yahoo Finance tickers)
- Date range
- PPO hyperparameters
- Risk constraint thresholds
- Transaction cost coefficient

## Configuration

All parameters live in `config/default.yaml`:

```yaml
assets:
  universe: [AAPL, AMZN, GOOG, ...]   # full candidate set
  n_select: 5                           # how many to pick via efficient frontier
data:
  start_date: "2010-01-01"
  end_date: "2024-01-01"
ppo:
  learning_rate: 0.0003
  clip_range: 0.2
  ...
risk:
  max_drawdown_threshold: 0.15
  volatility_cap: 0.25
  transaction_cost: 0.001
```

## Results

### Full Training (500k timesteps) — Test Set: Apr 2022 – Dec 2023

| Strategy | Ann. Return | Ann. Volatility | Sharpe Ratio | Max Drawdown | Winning Days | Cumulative Return |
|----------|------------|-----------------|--------------|--------------|--------------|-------------------|
| **DRL (PPO)** | **74.61%** | **35.11%** | **2.125** | 30.19% | 54.91% | **110.05%** |
| Mean-Variance | 67.32% | 32.33% | 2.082 | 26.18% | 54.23% | 100.21% |
| Buy & Hold | 64.05% | 32.34% | 1.981 | 24.63% | 53.97% | 94.37% |
| Equal Weight | 61.44% | 32.17% | 1.910 | 28.42% | 55.03% | 89.89% |

DRL agent beats all benchmarks on return (74.61%) and Sharpe ratio (2.125), achieving 110% cumulative return over the test period. Higher volatility and drawdown vs benchmarks is the trade-off for higher returns.

### vs Paper Results

| Metric | Paper (After Training) | This Implementation |
|--------|------------------------|---------------------|
| Annualized Return | 2.10% | **74.61%** |
| Annualized Volatility | 16.32% | 35.11% |
| Sharpe Ratio | 0.13 | **2.125** |

Paper's agent collapsed to over-conservative allocations (Sharpe 0.13). We fixed this with:
- Sharpe-based reward bonus (direct optimization signal)
- Soft risk penalties instead of hard constraints (smoother gradient landscape)
- Entropy coefficient (`ent_coef=0.01`) maintaining exploration

## Project Structure

```
risk-aware-drl-portfolio/
├── pyproject.toml
├── README.md
├── CLAUDE.md
├── config/
│   └── default.yaml
├── src/
│   └── portfolio_optimizer/
│       ├── data/loader.py
│       ├── features/technical.py
│       ├── frontier/efficient.py
│       ├── environment/portfolio_env.py
│       ├── agent/ppo_agent.py
│       ├── risk/constraints.py
│       ├── backtesting/engine.py
│       └── visualization/plots.py
├── scripts/
│   ├── train.py
│   ├── backtest.py
│   └── evaluate.py
└── tests/
```

## References

- Paper: [Risk-Aware Deep Reinforcement Learning for Dynamic Portfolio Optimization](https://arxiv.org/abs/2511.11481)
- [Stable-Baselines3 Docs](https://stable-baselines3.readthedocs.io/)
- [PyPortfolioOpt Docs](https://pyportfolioopt.readthedocs.io/)
- [Gymnasium Docs](https://gymnasium.farama.org/)

## License

MIT
