"""
Technical indicators for feature engineering.

WHY these specific indicators:
- Paper Section 6.2 says state includes "high, low, close prices, covariance matrix,
  and selected market indicators." They don't specify which indicators, so we use
  standard ones from quantitative finance literature.
- SMA: trend direction (fast vs slow crossover)
- RSI: momentum / overbought-oversold signal
- MACD: trend strength and direction changes
- Bollinger Bands: volatility regime and mean-reversion signals
- Rolling volatility: direct input for risk-aware reward
- Rolling covariance: captures inter-asset relationships over time
"""

import numpy as np
import pandas as pd


def compute_sma(prices: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """Simple Moving Average for each window length."""
    frames = {}
    for w in windows:
        sma = prices.rolling(window=w).mean()
        for col in sma.columns:
            frames[f"{col}_sma_{w}"] = sma[col]
    return pd.DataFrame(frames, index=prices.index)


def compute_rsi(prices: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Relative Strength Index. 0-100 scale. >70 overbought, <30 oversold."""
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    rsi.columns = [f"{col}_rsi_{window}" for col in prices.columns]
    return rsi


def compute_macd(
    prices: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD line, signal line, and histogram."""
    frames = {}
    for col in prices.columns:
        ema_fast = prices[col].ewm(span=fast, adjust=False).mean()
        ema_slow = prices[col].ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line

        frames[f"{col}_macd"] = macd_line
        frames[f"{col}_macd_signal"] = signal_line
        frames[f"{col}_macd_hist"] = histogram

    return pd.DataFrame(frames, index=prices.index)


def compute_bollinger_bands(
    prices: pd.DataFrame,
    window: int = 20,
    num_std: int = 2,
) -> pd.DataFrame:
    """Bollinger Bands: upper, lower, and %B (position within bands)."""
    frames = {}
    sma = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()

    for col in prices.columns:
        upper = sma[col] + num_std * std[col]
        lower = sma[col] - num_std * std[col]
        pct_b = (prices[col] - lower) / (upper - lower)

        frames[f"{col}_bb_upper"] = upper
        frames[f"{col}_bb_lower"] = lower
        frames[f"{col}_bb_pctb"] = pct_b

    return pd.DataFrame(frames, index=prices.index)


def compute_rolling_volatility(
    returns: pd.DataFrame,
    window: int = 21,
) -> pd.DataFrame:
    """Annualized rolling volatility (21-day ≈ 1 month)."""
    vol = returns.rolling(window=window).std() * np.sqrt(252)
    vol.columns = [f"{col}_vol_{window}" for col in returns.columns]
    return vol


def compute_rolling_covariance(
    returns: pd.DataFrame,
    window: int = 60,
) -> np.ndarray:
    """
    Rolling covariance matrices. Returns shape (T, n_assets, n_assets).
    WHY: Paper Section 6.2 includes covariance matrix in state.
    We flatten upper triangle for state vector.
    """
    n_assets = returns.shape[1]
    n_rows = len(returns)
    cov_matrices = np.full((n_rows, n_assets, n_assets), np.nan)

    for i in range(window, n_rows):
        window_returns = returns.iloc[i - window : i]
        cov_matrices[i] = window_returns.cov().values

    return cov_matrices


def extract_upper_triangle(cov_matrices: np.ndarray) -> pd.DataFrame:
    """Flatten upper triangle of each covariance matrix into feature columns."""
    n_rows, n_assets, _ = cov_matrices.shape
    indices = np.triu_indices(n_assets)
    n_features = len(indices[0])

    features = np.full((n_rows, n_features), np.nan)
    for i in range(n_rows):
        if not np.isnan(cov_matrices[i, 0, 0]):
            features[i] = cov_matrices[i][indices]

    col_names = [f"cov_{i}_{j}" for i, j in zip(indices[0], indices[1])]
    return pd.DataFrame(features, columns=col_names)


def normalize_features(df: pd.DataFrame, method: str = "zscore") -> pd.DataFrame:
    """
    Normalize features to prevent scale differences from dominating learning.
    WHY: Neural networks train better with normalized inputs.
    """
    if method == "zscore":
        return (df - df.mean()) / df.std().replace(0, 1)
    elif method == "minmax":
        return (df - df.min()) / (df.max() - df.min()).replace(0, 1)
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def build_features(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """
    Build complete feature matrix from prices and returns.
    Combines all technical indicators + covariance features.
    Drops rows with NaN (from rolling windows).
    """
    feat_cfg = config["features"]

    sma = compute_sma(prices, feat_cfg["sma_windows"])
    rsi = compute_rsi(prices, feat_cfg["rsi_window"])
    macd = compute_macd(prices, **feat_cfg["macd"])
    bb = compute_bollinger_bands(prices, **feat_cfg["bollinger"])
    vol = compute_rolling_volatility(returns, feat_cfg["rolling_volatility_window"])

    cov_matrices = compute_rolling_covariance(returns, feat_cfg["rolling_covariance_window"])
    cov_features = extract_upper_triangle(cov_matrices)
    cov_features.index = returns.index

    price_returns = returns.copy()
    price_returns.columns = [f"{col}_return" for col in returns.columns]

    features = pd.concat([price_returns, sma, rsi, macd, bb, vol, cov_features], axis=1)
    features = features.loc[returns.index]
    features = features.dropna()

    features = normalize_features(features, method=feat_cfg["normalization"])

    return features
