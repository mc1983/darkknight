"""
Fund Manager Flow Features.

All features are cumulative from 09:25 up to signal_time for a single (date, sym).
Input: traded_day_sym_df = traded rows for this (date, sym, time <= signal_time)
Input: market_day_sym_df = market rows for this (date, sym, time <= signal_time)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from darkknight.constants import BAR_TIME_INDEX, MORNING_END


def compute_flow_features(
    traded: pd.DataFrame,
    market: pd.DataFrame,
    alpha_nodes: list[str],
) -> dict:
    """
    Compute fund-manager flow features for one (sym, date) pair up to cutoff.

    Parameters
    ----------
    traded : rows from traded.csv for this sym+date up to signal_time
    market : rows from market.csv for this sym+date up to signal_time
    alpha_nodes : list of high-alpha Node IDs from config

    Returns
    -------
    dict of feature name → scalar value
    """
    feats: dict = {}

    if traded.empty:
        return _empty_flow_features()

    buy = traded[traded["Side"] == "b"]
    sell = traded[traded["Side"] == "s"]

    buy_qty = buy["ExecQuantity"].sum()
    sell_qty = sell["ExecQuantity"].sum()
    total_qty = buy_qty + sell_qty

    # Current market VWAP
    mkt_vwap = market["VwapPrice"].iloc[-1] if not market.empty else np.nan

    # Buy VWAP
    if buy_qty > 0:
        buy_vwap = (buy["AvgExecPrice"] * buy["ExecQuantity"]).sum() / buy_qty
    else:
        buy_vwap = np.nan

    # Sell VWAP
    if sell_qty > 0:
        sell_vwap = (sell["AvgExecPrice"] * sell["ExecQuantity"]).sum() / sell_qty
    else:
        sell_vwap = np.nan

    feats["fm_net_buy_qty"] = buy_qty - sell_qty
    feats["fm_buy_ratio"] = buy_qty / total_qty if total_qty > 0 else np.nan
    feats["fm_buy_vwap"] = buy_vwap
    feats["fm_sell_vwap"] = sell_vwap

    # fm_vwap_vs_mkt: buy aggression proxy
    if not np.isnan(buy_vwap) and not np.isnan(mkt_vwap) and mkt_vwap > 0:
        feats["fm_vwap_vs_mkt"] = buy_vwap / mkt_vwap - 1
    else:
        feats["fm_vwap_vs_mkt"] = np.nan

    # Manager count and concentration
    node_volumes = traded.groupby("Node")["ExecQuantity"].sum()
    feats["fm_manager_count"] = len(node_volumes)

    if total_qty > 0 and len(node_volumes) > 0:
        shares = node_volumes / total_qty
        feats["fm_concentration"] = (shares ** 2).sum()  # Herfindahl index
    else:
        feats["fm_concentration"] = np.nan

    # Alpha-node net buy
    if alpha_nodes:
        alpha_traded = traded[traded["Node"].isin(alpha_nodes)]
        alpha_buy = alpha_traded[alpha_traded["Side"] == "b"]["ExecQuantity"].sum()
        alpha_sell = alpha_traded[alpha_traded["Side"] == "s"]["ExecQuantity"].sum()
        feats["fm_alpha_node_net_buy"] = alpha_buy - alpha_sell
    else:
        feats["fm_alpha_node_net_buy"] = np.nan

    # Morning flow (09:25–11:30)
    morning_mask = traded["time"] <= MORNING_END
    morning_buy = traded[morning_mask & (traded["Side"] == "b")]["ExecQuantity"].sum()
    morning_sell = traded[morning_mask & (traded["Side"] == "s")]["ExecQuantity"].sum()
    feats["fm_morning_flow"] = morning_buy - morning_sell

    # fm_participation: fund volume / market volume
    mkt_volume = market["MktVolume"].sum() if not market.empty else 0
    feats["fm_participation"] = total_qty / mkt_volume if mkt_volume > 0 else np.nan

    # fm_buy_acceleration: net_buy last bar / avg net_buy prior 5 bars
    if not traded.empty and not market.empty:
        bars = sorted(traded["time"].unique())
        if len(bars) >= 2:
            last_bar_time = bars[-1]
            prior_bars = bars[:-1]

            last_buy = traded[(traded["time"] == last_bar_time) & (traded["Side"] == "b")]["ExecQuantity"].sum()
            last_sell = traded[(traded["time"] == last_bar_time) & (traded["Side"] == "s")]["ExecQuantity"].sum()
            last_net = last_buy - last_sell

            # Prior 5 bars net buy per bar
            recent_bars = prior_bars[-5:] if len(prior_bars) >= 5 else prior_bars
            recent_net_buys = []
            for bt in recent_bars:
                b_qty = traded[(traded["time"] == bt) & (traded["Side"] == "b")]["ExecQuantity"].sum()
                s_qty = traded[(traded["time"] == bt) & (traded["Side"] == "s")]["ExecQuantity"].sum()
                recent_net_buys.append(b_qty - s_qty)
            avg_net = np.mean(recent_net_buys) if recent_net_buys else 0
            feats["fm_buy_acceleration"] = last_net / (abs(avg_net) + 1e-6)
        else:
            feats["fm_buy_acceleration"] = np.nan
    else:
        feats["fm_buy_acceleration"] = np.nan

    # fm_reversal_signal: -1 if gap-up + net selling; +1 if gap-down + net buying
    if not market.empty:
        # open_gap proxy: FirstPrice / PrevClose_adj - 1 (handled in pipeline)
        # Here just compute net direction signal vs flow direction
        net_flow = feats["fm_net_buy_qty"]
        # gap requires PrevClose which pipeline injects; set placeholder
        feats["fm_reversal_signal"] = np.nan  # computed in pipeline with gap info
    else:
        feats["fm_reversal_signal"] = np.nan

    return feats


def _empty_flow_features() -> dict:
    return {
        "fm_net_buy_qty": np.nan,
        "fm_buy_ratio": np.nan,
        "fm_buy_vwap": np.nan,
        "fm_sell_vwap": np.nan,
        "fm_vwap_vs_mkt": np.nan,
        "fm_manager_count": 0,
        "fm_concentration": np.nan,
        "fm_alpha_node_net_buy": np.nan,
        "fm_morning_flow": np.nan,
        "fm_participation": np.nan,
        "fm_buy_acceleration": np.nan,
        "fm_reversal_signal": np.nan,
    }
