# Project: Risk-Aware DRL Portfolio Optimizer

## Paper Reference
arXiv:2511.11481 — "Risk-Aware Deep Reinforcement Learning for Dynamic Portfolio Optimization"

## Architecture
- `src/portfolio_optimizer/` — all source code
- `config/default.yaml` — all configurable params (assets, hyperparams, dates)
- `scripts/` — CLI entry points: train.py, backtest.py, evaluate.py

## Key Formulas (from paper)
- **Reward (Eq. 9):** `R(s,a) = ln(A · Y - μ · Σ|A_i - W_i|)` where Y = price change vector, μ = transaction cost
- **Sharpe (Eq. 1):** `L = E(Rp) / Std(Rp)`
- **Weights:** softmax output enforces long-only constraint: `w_i = exp(w̄_i) / Σexp(w̄_j)`

## Dev Commands
```bash
uv sync                          # install deps
uv run python scripts/train.py   # train PPO agent
uv run python scripts/backtest.py # run backtesting
uv run python scripts/evaluate.py # generate plots + metrics
uv run pytest                    # run tests
```

## Conventions
- Config-driven: all hyperparams, asset lists, date ranges live in `config/default.yaml`
- Type hints on all function signatures
- No docstrings longer than one line
- Keep modules focused: one responsibility per file
- Use `logging` not `print` for status messages

## Data Flow
1. `data/loader.py` fetches from Yahoo Finance → cached locally in `data/cache/`
2. `features/technical.py` computes indicators on raw prices
3. `frontier/efficient.py` selects optimal asset subset via mean-variance
4. `environment/portfolio_env.py` wraps data as Gymnasium env
5. `agent/ppo_agent.py` trains PPO on environment
6. `backtesting/engine.py` evaluates on test set vs benchmarks
7. `visualization/plots.py` generates all charts
