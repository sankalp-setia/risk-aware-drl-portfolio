"""
Data loader for fetching and preprocessing financial data from Yahoo Finance.

WHY this module exists:
- Paper uses daily adjusted close prices from Yahoo Finance (Section 9.1)
- Need reproducible train/val/test splits by date (no look-ahead bias)
- Cache locally to avoid hitting Yahoo API repeatedly during development
"""

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/default.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def _cache_path(tickers: list[str], start: str, end: str, cache_dir: str) -> Path:
    key = hashlib.md5(f"{'_'.join(sorted(tickers))}_{start}_{end}".encode()).hexdigest()
    return Path(cache_dir) / f"prices_{key}.parquet"


def fetch_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
    cache_dir: str = "data/cache",
) -> pd.DataFrame:
    """Fetch daily adjusted close prices. Cache locally as parquet."""
    cache_file = _cache_path(tickers, start_date, end_date, cache_dir)

    if cache_file.exists():
        logger.info(f"Loading cached prices from {cache_file}")
        return pd.read_parquet(cache_file)

    logger.info(f"Downloading {len(tickers)} tickers from Yahoo Finance: {start_date} to {end_date}")
    raw = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers

    prices = prices.ffill().dropna()
    prices.index = pd.to_datetime(prices.index)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(cache_file)
    logger.info(f"Cached {len(prices)} rows to {cache_file}")

    return prices


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple returns: (p_t / p_{t-1}) - 1"""
    return prices.pct_change().dropna()


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Log returns: ln(p_t / p_{t-1}). Better for additive aggregation."""
    return np.log(prices / prices.shift(1)).dropna()


def split_by_date(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Chronological split — no shuffling.
    WHY: financial data is time-dependent. Random splits create look-ahead bias.
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]

    logger.info(
        f"Split: train={len(train)} ({train.index[0].date()} to {train.index[-1].date()}), "
        f"val={len(val)} ({val.index[0].date()} to {val.index[-1].date()}), "
        f"test={len(test)} ({test.index[0].date()} to {test.index[-1].date()})"
    )

    return train, val, test


def load_dataset(config_path: str = "config/default.yaml") -> dict:
    """Full pipeline: config → fetch → returns → split. Returns dict with all data."""
    config = load_config(config_path)

    prices = fetch_prices(
        tickers=config["assets"]["universe"],
        start_date=config["data"]["start_date"],
        end_date=config["data"]["end_date"],
        cache_dir=config["data"]["cache_dir"],
    )

    returns = compute_returns(prices)
    log_returns = compute_log_returns(prices)

    train_prices, val_prices, test_prices = split_by_date(
        prices,
        train_ratio=config["data"]["train_ratio"],
        val_ratio=config["data"]["val_ratio"],
    )

    train_returns, val_returns, test_returns = split_by_date(
        returns,
        train_ratio=config["data"]["train_ratio"],
        val_ratio=config["data"]["val_ratio"],
    )

    return {
        "config": config,
        "prices": prices,
        "returns": returns,
        "log_returns": log_returns,
        "train_prices": train_prices,
        "val_prices": val_prices,
        "test_prices": test_prices,
        "train_returns": train_returns,
        "val_returns": val_returns,
        "test_returns": test_returns,
    }
