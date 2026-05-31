"""
Price / Momentum Features.

No-lookahead: all computations use bars up to and including signal_time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from darkknight.constants import BAR_TIMES, BAR_TIME_INDEX
from darkknight.data.universe import get_limit_rule


def compute_price_features(
    market: pd.DataFrame,
    prev_close_adj: float,
    sym: str,
    momentum_bars: int = 6,
) -> dict:
    """
    Compute price/momentum features for one (sym, date) up to signal_time.

    Parameters
    ----------
    market : market.csv rows for this sym+date, time <= signal_time, sorted by time
    prev_close_adj : CA-adjusted prior day close price
    sym : symbol string (for limit rule lookup)
    momentum_bars : number of bars for 30-min return (default=6)
    """
    feats: dict = {}

    if market.empty:
        return _empty_price_features()

    market = market.sort_values("time")

    last_row = market.iloc[-1]
    last_price = last_row["LastPrice"]
    last_vwap = last_row["VwapPrice"]

    # First price of day (09:25 call auction)
    first_row = market.iloc[0]
    first_price = first_row["FirstPrice"] if not pd.isna(first_row["FirstPrice"]) else first_row["LastPrice"]

    # intraday_ret: LastPrice / FirstPrice_09:25 - 1
    if first_price and first_price > 0:
        feats["intraday_ret"] = last_price / first_price - 1
    else:
        feats["intraday_ret"] = np.nan

    # ret_30m: LastPrice / price_at(signal_time - momentum_bars) - 1
    if len(market) > momentum_bars:
        ref_price = market.iloc[-(momentum_bars + 1)]["LastPrice"]
        feats["ret_30m"] = last_price / ref_price - 1 if ref_price > 0 else np.nan
    elif len(market) > 1:
        ref_price = market.iloc[0]["LastPrice"]
        feats["ret_30m"] = last_price / ref_price - 1 if ref_price > 0 else np.nan
    else:
        feats["ret_30m"] = np.nan

    # open_gap: FirstPrice_09:25 / prev_close_adj - 1
    if prev_close_adj and prev_close_adj > 0 and first_price and first_price > 0:
        feats["open_gap"] = first_price / prev_close_adj - 1
    else:
        feats["open_gap"] = np.nan

    # price_above_vwap: LastPrice > VwapPrice (binary)
    feats["price_above_vwap"] = int(last_price > last_vwap) if not pd.isna(last_vwap) else np.nan

    # high_low_range: (HighPrice - LowPrice) / VwapPrice
    high = market["HighPrice"].max()
    low = market["LowPrice"].min()
    if last_vwap and last_vwap > 0:
        feats["high_low_range"] = (high - low) / last_vwap
    else:
        feats["high_low_range"] = np.nan

    # vwap_trend: VwapPrice_current / VwapPrice_30min_ago - 1
    if len(market) > momentum_bars:
        vwap_ref = market.iloc[-(momentum_bars + 1)]["VwapPrice"]
        if vwap_ref and vwap_ref > 0:
            feats["vwap_trend"] = last_vwap / vwap_ref - 1
        else:
            feats["vwap_trend"] = np.nan
    else:
        feats["vwap_trend"] = np.nan

    # Limit proximity
    limit_pct = get_limit_rule(sym)
    if prev_close_adj and prev_close_adj > 0:
        limit_up = prev_close_adj * (1 + limit_pct)
        limit_dn = prev_close_adj * (1 - limit_pct)
        feats["limit_proximity_up"] = (limit_up - last_price) / limit_up if limit_up > 0 else np.nan
        feats["limit_proximity_dn"] = (last_price - limit_dn) / last_price if last_price > 0 else np.nan
    else:
        feats["limit_proximity_up"] = np.nan
        feats["limit_proximity_dn"] = np.nan

    return feats


def _empty_price_features() -> dict:
    return {
        "intraday_ret": np.nan,
        "ret_30m": np.nan,
        "open_gap": np.nan,
        "price_above_vwap": np.nan,
        "high_low_range": np.nan,
        "vwap_trend": np.nan,
        "limit_proximity_up": np.nan,
        "limit_proximity_dn": np.nan,
    }
