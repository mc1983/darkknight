"""
Index Excess Return Features.

Computes stock return relative to benchmark indices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from darkknight.constants import (
    INDEX_SSEC, INDEX_CNT, INDEX_STAR50, INDEX_SZSC, SECTOR_INDEX_MAP
)


def _index_intraday_ret(indices_today: pd.DataFrame, index_name: str) -> float:
    """Compute intraday return for a given index from 09:25 to last bar."""
    idx_rows = indices_today[indices_today["Index"] == index_name].sort_values("time")
    if idx_rows.empty:
        return np.nan
    first_price = idx_rows.iloc[0]["FirstPrice"]
    last_price = idx_rows.iloc[-1]["LastPrice"]
    if first_price and first_price > 0:
        return last_price / first_price - 1
    return np.nan


def _index_ret_30m(indices_today: pd.DataFrame, index_name: str, momentum_bars: int = 6) -> float:
    """30-min return for a given index."""
    idx_rows = indices_today[indices_today["Index"] == index_name].sort_values("time")
    if len(idx_rows) <= momentum_bars:
        return np.nan
    ref_price = idx_rows.iloc[-(momentum_bars + 1)]["LastPrice"]
    last_price = idx_rows.iloc[-1]["LastPrice"]
    return last_price / ref_price - 1 if ref_price > 0 else np.nan


def compute_index_features(
    indices_today: pd.DataFrame,
    intraday_ret: float,
    sym: str,
    momentum_bars: int = 6,
) -> dict:
    """
    Compute index excess return features for one (sym, date) at signal_time.

    Parameters
    ----------
    indices_today : indices rows for today, time <= signal_time
    intraday_ret : stock's own intraday return (from price features)
    sym : symbol string for sector proxy lookup
    momentum_bars : bars for 30-min window
    """
    feats: dict = {}

    if indices_today.empty:
        return _empty_index_features()

    # SSEC excess return
    ssec_ret = _index_intraday_ret(indices_today, INDEX_SSEC)
    feats["excess_ret_ssec"] = intraday_ret - ssec_ret if not np.isnan(ssec_ret) else np.nan

    # CNT excess return
    cnt_ret = _index_intraday_ret(indices_today, INDEX_CNT)
    feats["excess_ret_cnt"] = intraday_ret - cnt_ret if not np.isnan(cnt_ret) else np.nan

    # Sector proxy excess return
    code = sym.split(".")[0]
    prefix3 = code[:3]
    sector_idx = SECTOR_INDEX_MAP.get(prefix3, INDEX_SSEC)
    sector_ret = _index_intraday_ret(indices_today, sector_idx)
    feats["excess_ret_sector"] = intraday_ret - sector_ret if not np.isnan(sector_ret) else np.nan

    # index_momentum: SSEC 30-min return (market regime)
    feats["index_momentum"] = _index_ret_30m(indices_today, INDEX_SSEC, momentum_bars)

    # intraday_beta: rolling OLS slope vs index over last 10 bars
    feats["intraday_beta"] = np.nan  # computed in pipeline (requires stock bar series)

    return feats


def compute_intraday_beta(
    stock_prices: pd.Series,
    index_prices: pd.Series,
    window: int = 10,
) -> float:
    """
    Rolling OLS beta over last `window` bars.
    stock_prices and index_prices must be aligned (same time index).
    """
    if len(stock_prices) < 3 or len(index_prices) < 3:
        return np.nan

    n = min(window, len(stock_prices), len(index_prices))
    s = stock_prices.iloc[-n:].values
    idx = index_prices.iloc[-n:].values

    # Compute returns
    if n < 3:
        return np.nan
    s_ret = np.diff(s) / (s[:-1] + 1e-10)
    i_ret = np.diff(idx) / (idx[:-1] + 1e-10)

    if np.std(i_ret) < 1e-10:
        return np.nan

    # OLS: beta = cov(s, i) / var(i)
    beta = np.cov(s_ret, i_ret)[0, 1] / np.var(i_ret)
    return float(beta)


def _empty_index_features() -> dict:
    return {
        "excess_ret_ssec": np.nan,
        "excess_ret_cnt": np.nan,
        "excess_ret_sector": np.nan,
        "index_momentum": np.nan,
        "intraday_beta": np.nan,
    }
