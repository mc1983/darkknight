"""
Volume / Abnormal Volume Features.

Rolling baselines are computed from prior N days at the same time of day.
Point-in-time safe: current day is never included in baselines.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_volume_features(
    market_today: pd.DataFrame,
    market_history: pd.DataFrame,
    signal_time: str,
    rolling_days: int = 5,
) -> dict:
    """
    Compute volume features for one (sym, date) up to signal_time.

    Parameters
    ----------
    market_today : market rows for this sym on today, time <= signal_time
    market_history : market rows for this sym on PRIOR days only (point-in-time safe)
    signal_time : cutoff time string (e.g., "10:00")
    rolling_days : number of prior days for rolling baseline
    """
    feats: dict = {}

    if market_today.empty:
        return _empty_volume_features()

    # cum_volume: sum of MktVolume from 09:25 to signal_time
    cum_vol = market_today["MktVolume"].sum()
    feats["cum_volume"] = cum_vol

    # Historical baseline: avg cumulative volume at same time across prior days
    if not market_history.empty:
        # Group by trade_date, sum volume up to signal_time (already filtered)
        hist_cum_vols = (
            market_history[market_history["time"] <= signal_time]
            .groupby("trade_date")["MktVolume"]
            .sum()
        )
        # Take last rolling_days
        if len(hist_cum_vols) > rolling_days:
            hist_cum_vols = hist_cum_vols.iloc[-rolling_days:]
        avg_cum_vol = hist_cum_vols.mean() if len(hist_cum_vols) > 0 else np.nan
    else:
        avg_cum_vol = np.nan

    # abnormal_volume: cum_volume / avg_cum_volume_at_same_time
    feats["abnormal_volume"] = cum_vol / avg_cum_vol if avg_cum_vol and avg_cum_vol > 0 else np.nan

    # volume_accel: current bar volume / avg volume last 5 bars
    today_sorted = market_today.sort_values("time")
    if len(today_sorted) >= 2:
        last_bar_vol = today_sorted.iloc[-1]["MktVolume"]
        prior_bars = today_sorted.iloc[-6:-1] if len(today_sorted) >= 6 else today_sorted.iloc[:-1]
        avg_prior = prior_bars["MktVolume"].mean()
        feats["volume_accel"] = last_bar_vol / avg_prior if avg_prior and avg_prior > 0 else np.nan
    else:
        feats["volume_accel"] = np.nan

    # vol_vs_mkt_cap (turnover proxy): cum_volume / avg_daily_volume_prior5
    if not market_history.empty:
        hist_daily_vols = market_history.groupby("trade_date")["MktVolume"].sum()
        if len(hist_daily_vols) > rolling_days:
            hist_daily_vols = hist_daily_vols.iloc[-rolling_days:]
        avg_daily = hist_daily_vols.mean() if len(hist_daily_vols) > 0 else np.nan
        feats["vol_vs_mkt_cap"] = cum_vol / avg_daily if avg_daily and avg_daily > 0 else np.nan
    else:
        feats["vol_vs_mkt_cap"] = np.nan

    return feats


def _empty_volume_features() -> dict:
    return {
        "cum_volume": np.nan,
        "abnormal_volume": np.nan,
        "volume_accel": np.nan,
        "vol_vs_mkt_cap": np.nan,
    }
