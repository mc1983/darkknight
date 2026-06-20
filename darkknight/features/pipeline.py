"""
Feature pipeline: build_feature_matrix()

Fully vectorized implementation using pandas groupby + cumsum.
Computes all (sym, signal_time) features for each date in one pass.
No per-symbol Python inner loops.

No-lookahead guarantee: groupby cumsum gives value at time T using only bars ≤ T.
"""
from __future__ import annotations

import gc
import numpy as np
import pandas as pd
from typing import Optional

from darkknight.config import Config
from darkknight.constants import (
    BAR_TIMES, INDEX_SSEC, INDEX_CNT, INDEX_STAR50,
    LIMIT_RULES, DEFAULT_LIMIT, MORNING_END,
)


def _safe_td_concat(dfs: list, **kwargs) -> pd.DataFrame:
    """pd.concat workaround for the pandas DatetimeLike 2-D block bug.

    In some pandas versions DatetimeArray._ndarray has shape (1, n_rows).
    _concat_same_type is called without the axis kwarg so it defaults to
    axis=0, requiring matching sizes along dim-1 → ValueError when row
    counts differ.  Round-tripping trade_date through int64 ns uses the
    standard numpy path which handles 2-D blocks correctly.
    """
    fixed = []
    for df in dfs:
        if df.empty or "trade_date" not in df.columns:
            fixed.append(df)
            continue
        df = df.copy()
        td = df["trade_date"]
        if hasattr(td.dtype, "tz") and td.dtype.tz is not None:
            td = td.dt.tz_convert(None)
        df["trade_date"] = td.astype("datetime64[ns]").view("int64")
        fixed.append(df)
    result = pd.concat(fixed, **kwargs)
    if "trade_date" in result.columns:
        result["trade_date"] = pd.to_datetime(result["trade_date"], unit="ns")
    return result


def _limit_pct(sym: str) -> float:
    return LIMIT_RULES.get(sym.split(".")[0][:3], DEFAULT_LIMIT)


def build_feature_matrix(
    market_df: pd.DataFrame,
    traded_df: pd.DataFrame,
    indices_df: pd.DataFrame,
    ca_table: pd.DataFrame,
    config: Config,
    signal_times: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Build full feature matrix for all (trade_date, signal_time, sym).
    Returns DataFrame with columns: trade_date, signal_time, sym, <features>.
    """
    if signal_times is None:
        signal_times = BAR_TIMES
    signal_time_set = set(signal_times)

    dates = sorted(market_df["trade_date"].unique())
    rolling_days = config.features.rolling_volume_days
    momentum_bars = config.features.momentum_bars
    alpha_nodes = set(config.features.alpha_nodes)

    # Pre-sort once
    market_df = market_df.sort_values(["trade_date", "sym", "time"]).reset_index(drop=True)
    if not traded_df.empty:
        traded_df = traded_df.sort_values(["trade_date", "sym", "time"]).reset_index(drop=True)
    if not indices_df.empty:
        indices_df = indices_df.sort_values(["trade_date", "Index", "time"]).reset_index(drop=True)

    all_frames = []

    for date in dates:
        print(f"[pipeline] {date.date()}...", flush=True)

        mkt = market_df[market_df["trade_date"] == date].copy()
        trd = traded_df[traded_df["trade_date"] == date] if not traded_df.empty else pd.DataFrame()
        idx = indices_df[indices_df["trade_date"] == date] if not indices_df.empty else pd.DataFrame()
        mkt_hist = market_df[market_df["trade_date"] < date]

        if mkt.empty:
            continue

        mkt = mkt.sort_values(["sym", "time"]).reset_index(drop=True)

        # ── Bar index per sym ──────────────────────────────────────────────
        mkt["_bar_idx"] = mkt.groupby("sym").cumcount()

        # ── Cumulative market volume ───────────────────────────────────────
        mkt["cum_volume"] = mkt.groupby("sym")["MktVolume"].cumsum()

        # ── Open price (09:25 first bar) ───────────────────────────────────
        open_px = mkt[mkt["_bar_idx"] == 0].set_index("sym")["FirstPrice"]
        open_px_last = mkt[mkt["_bar_idx"] == 0].set_index("sym")["LastPrice"]
        open_px = open_px.fillna(open_px_last)
        mkt["_open_price"] = mkt["sym"].map(open_px)

        # ── PrevClose (CA-adjusted) ────────────────────────────────────────
        if "PrevClose_adj" in mkt.columns:
            pc = mkt.groupby("sym")["PrevClose_adj"].first()
        elif "PrevClose" in mkt.columns:
            pc = mkt.groupby("sym")["PrevClose"].first()
        else:
            pc = pd.Series(dtype=float, name="PrevClose")
        mkt["_prev_close"] = mkt["sym"].map(pc)

        # ── Price features ─────────────────────────────────────────────────
        mkt["intraday_ret"] = mkt["LastPrice"] / mkt["_open_price"] - 1
        mkt["open_gap"] = mkt["_open_price"] / mkt["_prev_close"] - 1

        # ret_30m and vwap_trend using shift
        mkt["_lag_price"] = mkt.groupby("sym")["LastPrice"].shift(momentum_bars)
        mkt["ret_30m"] = mkt["LastPrice"] / mkt["_lag_price"] - 1
        mkt["_lag_vwap"] = mkt.groupby("sym")["VwapPrice"].shift(momentum_bars)
        mkt["vwap_trend"] = mkt["VwapPrice"] / mkt["_lag_vwap"] - 1

        mkt["price_above_vwap"] = (mkt["LastPrice"] > mkt["VwapPrice"]).astype(float)

        # Running high/low range
        mkt["_cum_high"] = mkt.groupby("sym")["HighPrice"].cummax()
        mkt["_cum_low"] = mkt.groupby("sym")["LowPrice"].cummin()
        mkt["high_low_range"] = (mkt["_cum_high"] - mkt["_cum_low"]) / mkt["VwapPrice"].replace(0, np.nan)

        # Limit proximity
        lim_pct = mkt["sym"].map(_limit_pct)
        lim_up = mkt["_prev_close"] * (1 + lim_pct)
        lim_dn = mkt["_prev_close"] * (1 - lim_pct)
        mkt["limit_proximity_up"] = (lim_up - mkt["LastPrice"]) / lim_up.replace(0, np.nan)
        mkt["limit_proximity_dn"] = (mkt["LastPrice"] - lim_dn) / mkt["LastPrice"].replace(0, np.nan)

        # ── Volume features ────────────────────────────────────────────────
        mkt = _add_volume_features(mkt, mkt_hist, rolling_days)

        # ── Flow features ──────────────────────────────────────────────────
        if not trd.empty:
            mkt = _add_flow_features(mkt, trd, alpha_nodes)
        else:
            for col in _FLOW_COLS:
                mkt[col] = np.nan

        # ── Index features ─────────────────────────────────────────────────
        if not idx.empty:
            mkt = _add_index_features(mkt, idx, momentum_bars)
        else:
            for col in _IDX_COLS:
                mkt[col] = np.nan

        # ── Filter to requested signal times ──────────────────────────────
        result = mkt[mkt["time"].isin(signal_time_set)].copy()
        result = result.rename(columns={"time": "signal_time"})

        # Drop internal columns
        drop = [c for c in result.columns if c.startswith("_")]
        result = result.drop(columns=drop, errors="ignore")

        all_frames.append(result)
        del mkt, trd, idx, mkt_hist
        gc.collect()

    if not all_frames:
        return pd.DataFrame()

    out = _safe_td_concat(all_frames, ignore_index=True)
    out["trade_date"] = pd.to_datetime(out["trade_date"])
    return out


# ─────────────────────────────────────────────────────────────────────────────

_FLOW_COLS = [
    "fm_net_buy_qty", "fm_buy_ratio", "fm_buy_vwap", "fm_sell_vwap",
    "fm_vwap_vs_mkt", "fm_manager_count", "fm_concentration",
    "fm_alpha_node_net_buy", "fm_morning_flow", "fm_participation",
    "fm_buy_acceleration", "fm_reversal_signal",
    "fm_max_node_net_notional", "fm_max_node_rank_pct", "fm_avg_node_rank_pct",
]

_IDX_COLS = [
    "excess_ret_ssec", "excess_ret_cnt", "excess_ret_sector",
    "index_momentum", "intraday_beta",
]


def _add_volume_features(mkt: pd.DataFrame, mkt_hist: pd.DataFrame, rolling_days: int) -> pd.DataFrame:
    """Add abnormal_volume, volume_accel, vol_vs_mkt_cap using prior-day baselines."""
    # volume_accel: current bar / avg of prior 5 bars (intraday, no history needed)
    mkt = mkt.sort_values(["sym", "time"])
    mkt["_roll5_vol"] = mkt.groupby("sym")["MktVolume"].transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean()
    )
    mkt["volume_accel"] = mkt["MktVolume"] / mkt["_roll5_vol"].replace(0, np.nan)

    if mkt_hist.empty:
        # Baselines may have been pre-injected by the signal engine to avoid
        # looping over historical dates at serve time.
        if "_avg_hist_cum_vol" not in mkt.columns or "_avg_daily_vol" not in mkt.columns:
            mkt["abnormal_volume"] = np.nan
            mkt["vol_vs_mkt_cap"] = np.nan
        else:
            mkt["abnormal_volume"] = mkt["cum_volume"] / mkt["_avg_hist_cum_vol"].replace(0, np.nan)
            mkt["vol_vs_mkt_cap"] = mkt["cum_volume"] / mkt["_avg_daily_vol"].replace(0, np.nan)
        return mkt

    # Rolling N prior days
    hist_dates = sorted(mkt_hist["trade_date"].unique())
    if len(hist_dates) > rolling_days:
        hist_dates = hist_dates[-rolling_days:]
    hist = mkt_hist[mkt_hist["trade_date"].isin(hist_dates)].copy()
    hist = hist.sort_values(["sym", "trade_date", "time"])
    hist["_hist_cum_vol"] = hist.groupby(["sym", "trade_date"])["MktVolume"].cumsum()

    # avg cum vol per (sym, time) across historical dates
    avg_cum = (
        hist.groupby(["sym", "time"])["_hist_cum_vol"].mean()
        .reset_index()
        .rename(columns={"_hist_cum_vol": "_avg_hist_cum_vol"})
    )

    # avg total daily vol per sym
    n_hist = len(hist_dates)
    avg_daily = (
        hist.groupby("sym")["MktVolume"].sum() / n_hist
    ).reset_index().rename(columns={"MktVolume": "_avg_daily_vol"})

    mkt = mkt.merge(avg_cum, on=["sym", "time"], how="left")
    mkt = mkt.merge(avg_daily, on="sym", how="left")
    mkt["abnormal_volume"] = mkt["cum_volume"] / mkt["_avg_hist_cum_vol"].replace(0, np.nan)
    mkt["vol_vs_mkt_cap"] = mkt["cum_volume"] / mkt["_avg_daily_vol"].replace(0, np.nan)

    return mkt


def _add_flow_features(mkt: pd.DataFrame, trd: pd.DataFrame, alpha_nodes: set) -> pd.DataFrame:
    """Compute fund-manager flow features, fully vectorized."""
    trd = trd.copy()
    is_buy = trd["Side"] == "b"
    trd["_buy_qty"] = trd["ExecQuantity"].where(is_buy, 0.0)
    trd["_sell_qty"] = trd["ExecQuantity"].where(~is_buy, 0.0)
    trd["_buy_val"] = (trd["AvgExecPrice"] * trd["ExecQuantity"]).where(is_buy, 0.0)
    trd["_sell_val"] = (trd["AvgExecPrice"] * trd["ExecQuantity"]).where(~is_buy, 0.0)
    trd["_is_morning"] = (trd["time"] <= MORNING_END).astype(float)
    trd["_morning_buy"] = trd["_buy_qty"] * trd["_is_morning"]
    trd["_morning_sell"] = trd["_sell_qty"] * trd["_is_morning"]

    if alpha_nodes:
        is_alpha = trd["Node"].isin(alpha_nodes)
        trd["_alpha_buy"] = trd["_buy_qty"].where(is_alpha, 0.0)
        trd["_alpha_sell"] = trd["_sell_qty"].where(is_alpha, 0.0)
    else:
        trd["_alpha_buy"] = 0.0
        trd["_alpha_sell"] = 0.0

    # Aggregate per (sym, time) bar
    bar = trd.groupby(["sym", "time"]).agg(
        _b_buy=("_buy_qty", "sum"),
        _b_sell=("_sell_qty", "sum"),
        _b_buy_val=("_buy_val", "sum"),
        _b_sell_val=("_sell_val", "sum"),
        _b_total=("ExecQuantity", "sum"),
        _b_alpha_buy=("_alpha_buy", "sum"),
        _b_alpha_sell=("_alpha_sell", "sum"),
        _b_morning_buy=("_morning_buy", "sum"),
        _b_morning_sell=("_morning_sell", "sum"),
    ).reset_index()

    bar = bar.sort_values(["sym", "time"]).reset_index(drop=True)

    # Cumulative sums per sym (no-lookahead: cumsum at time T uses bars ≤ T)
    cum_cols = [c for c in bar.columns if c.startswith("_b_")]
    for col in cum_cols:
        bar[col.replace("_b_", "_c_")] = bar.groupby("sym")[col].cumsum()

    # Derived cumulative features
    bar["fm_net_buy_qty"] = bar["_c_buy"] - bar["_c_sell"]
    denom = (bar["_c_buy"] + bar["_c_sell"]).replace(0, np.nan)
    bar["fm_buy_ratio"] = bar["_c_buy"] / denom
    bar["fm_buy_vwap"] = bar["_c_buy_val"] / bar["_c_buy"].replace(0, np.nan)
    bar["fm_sell_vwap"] = bar["_c_sell_val"] / bar["_c_sell"].replace(0, np.nan)
    bar["fm_alpha_node_net_buy"] = bar["_c_alpha_buy"] - bar["_c_alpha_sell"]
    bar["fm_morning_flow"] = bar["_c_morning_buy"] - bar["_c_morning_sell"]

    # fm_buy_acceleration: bar-level net buy / rolling avg of prior 5 bars
    bar["_bar_net"] = bar["_b_buy"] - bar["_b_sell"]
    bar["_roll5_net"] = bar.groupby("sym")["_bar_net"].transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean()
    )
    bar["fm_buy_acceleration"] = bar["_bar_net"] / (bar["_roll5_net"].abs() + 1e-6)

    # Cumulative unique manager count per (sym, time)
    node_first = (
        trd.sort_values(["sym", "time", "Node"])
        .drop_duplicates(["sym", "Node"], keep="first")  # first time each node appeared
        .groupby(["sym", "time"])
        .size()
        .reset_index(name="_new_nodes")
    )
    node_first = node_first.sort_values(["sym", "time"])
    node_first["fm_manager_count"] = node_first.groupby("sym")["_new_nodes"].cumsum()

    # Herfindahl + net notional + rank: needs cumulative per-node volumes and values
    node_cum = (
        trd.groupby(["sym", "time", "Node"])
        .agg(
            ExecQuantity=("ExecQuantity", "sum"),
            _buy_val=("_buy_val", "sum"),
            _sell_val=("_sell_val", "sum"),
        )
        .reset_index()
        .sort_values(["sym", "Node", "time"])
    )
    node_cum["_cum_node_vol"] = node_cum.groupby(["sym", "Node"])["ExecQuantity"].cumsum()

    # Cumulative net notional per (sym, Node, time)
    node_cum["_bar_net_notional"] = node_cum["_buy_val"] - node_cum["_sell_val"]
    node_cum["_cum_net_notional"] = node_cum.groupby(["sym", "Node"])["_bar_net_notional"].cumsum()

    # Percentile rank within (Node, time): tells if this stock is top-buy for this node
    node_cum["_rank_pct"] = node_cum.groupby(["Node", "time"])["_cum_net_notional"].rank(pct=True, ascending=True)

    # Total cum volume per (sym, time)
    total_cum = bar[["sym", "time", "_c_total"]].copy()
    node_cum = node_cum.merge(total_cum, on=["sym", "time"], how="left")
    node_cum["_share"] = node_cum["_cum_node_vol"] / node_cum["_c_total"].replace(0, np.nan)
    node_cum["_share_sq"] = node_cum["_share"] ** 2
    herfindahl = node_cum.groupby(["sym", "time"])["_share_sq"].sum().reset_index()
    herfindahl.columns = ["sym", "time", "fm_concentration"]

    # fm_max_node_net_notional: max cum net notional across nodes — used as large-flow filter
    max_notional = (
        node_cum.groupby(["sym", "time"])["_cum_net_notional"].max()
        .reset_index()
        .rename(columns={"_cum_net_notional": "fm_max_node_net_notional"})
    )

    # fm_max/avg_node_rank_pct: aggregate node-rank percentile per (sym, time)
    rank_aggs = (
        node_cum.groupby(["sym", "time"])["_rank_pct"]
        .agg(fm_max_node_rank_pct="max", fm_avg_node_rank_pct="mean")
        .reset_index()
    )

    # Merge everything into bar df
    bar = bar.merge(node_first[["sym", "time", "fm_manager_count"]], on=["sym", "time"], how="left")
    bar = bar.merge(herfindahl, on=["sym", "time"], how="left")

    # Keep only fm_ columns + keys
    flow_cols = ["sym", "time"] + [c for c in bar.columns if c.startswith("fm_")]
    bar = bar[flow_cols]

    # Merge into market df
    mkt = mkt.merge(bar, on=["sym", "time"], how="left")
    mkt = mkt.merge(max_notional, on=["sym", "time"], how="left")
    mkt = mkt.merge(rank_aggs, on=["sym", "time"], how="left")

    # fm_participation
    mkt["fm_participation"] = (
        mkt["fm_alpha_node_net_buy"].abs() + mkt["fm_net_buy_qty"].abs() * 0
        # use total traded / market volume
    )
    # Recompute properly from bar agg
    total_bar = trd.groupby(["sym", "time"])["ExecQuantity"].sum().reset_index().rename(
        columns={"ExecQuantity": "_b_total_check"}
    ).sort_values(["sym", "time"])
    total_bar["_c_total_check"] = total_bar.groupby("sym")["_b_total_check"].cumsum()
    mkt = mkt.merge(total_bar[["sym", "time", "_c_total_check"]], on=["sym", "time"], how="left")
    mkt["fm_participation"] = mkt["_c_total_check"] / mkt["cum_volume"].replace(0, np.nan)

    # fm_vwap_vs_mkt
    mkt["fm_vwap_vs_mkt"] = mkt["fm_buy_vwap"] / mkt["VwapPrice"].replace(0, np.nan) - 1

    # fm_reversal_signal
    mkt["fm_reversal_signal"] = 0.0
    if "fm_net_buy_qty" in mkt.columns and "open_gap" in mkt.columns:
        mkt.loc[(mkt["open_gap"] > 0.02) & (mkt["fm_net_buy_qty"] < 0), "fm_reversal_signal"] = -1.0
        mkt.loc[(mkt["open_gap"] < -0.02) & (mkt["fm_net_buy_qty"] > 0), "fm_reversal_signal"] = 1.0

    # Ensure all flow columns present
    for col in _FLOW_COLS:
        if col not in mkt.columns:
            mkt[col] = np.nan

    return mkt


def _add_index_features(mkt: pd.DataFrame, idx: pd.DataFrame, momentum_bars: int) -> pd.DataFrame:
    """Compute index excess return features."""
    idx = idx.sort_values(["Index", "time"]).copy()

    # Open price per index (first bar)
    idx_open = idx.groupby("Index").first()[["FirstPrice", "LastPrice"]].copy()
    idx_open["_open"] = idx_open["FirstPrice"].fillna(idx_open["LastPrice"])

    # Intraday return per (Index, time)
    idx["_open"] = idx["Index"].map(idx_open["_open"])
    idx["_idx_ret"] = idx["LastPrice"] / idx["_open"] - 1

    # 30-min momentum per index
    idx["_idx_lag"] = idx.groupby("Index")["LastPrice"].shift(momentum_bars)
    idx["_idx_mom"] = idx["LastPrice"] / idx["_idx_lag"] - 1

    # SSEC
    ssec = idx[idx["Index"] == INDEX_SSEC][["time", "_idx_ret", "_idx_mom"]].rename(
        columns={"_idx_ret": "_ssec_ret", "_idx_mom": "_ssec_mom"}
    )
    # CNT
    cnt = idx[idx["Index"] == INDEX_CNT][["time", "_idx_ret"]].rename(
        columns={"_idx_ret": "_cnt_ret"}
    )
    # STAR50
    star = idx[idx["Index"] == INDEX_STAR50][["time", "_idx_ret"]].rename(
        columns={"_idx_ret": "_star_ret"}
    ) if INDEX_STAR50 in idx["Index"].values else pd.DataFrame(columns=["time", "_star_ret"])
    # SZSC
    szsc = idx[idx["Index"] == ".SZSC"][["time", "_idx_ret"]].rename(
        columns={"_idx_ret": "_szsc_ret"}
    ) if ".SZSC" in idx["Index"].values else pd.DataFrame(columns=["time", "_szsc_ret"])

    for df_idx in [ssec, cnt, star, szsc]:
        if not df_idx.empty:
            mkt = mkt.merge(df_idx, on="time", how="left")
        else:
            col = [c for c in df_idx.columns if c != "time"]
            if col:
                mkt[col[0]] = np.nan

    mkt["excess_ret_ssec"] = mkt["intraday_ret"] - mkt.get("_ssec_ret", pd.Series(np.nan, index=mkt.index))
    mkt["excess_ret_cnt"] = mkt["intraday_ret"] - mkt.get("_cnt_ret", pd.Series(np.nan, index=mkt.index))
    mkt["index_momentum"] = mkt.get("_ssec_mom", pd.Series(np.nan, index=mkt.index))

    # Sector excess return
    code3 = mkt["sym"].str.split(".").str[0].str[:3]
    sector_map = {"300": "_cnt_ret", "301": "_cnt_ret", "688": "_star_ret",
                  "600": "_ssec_ret", "603": "_ssec_ret", "000": "_szsc_ret", "002": "_szsc_ret"}
    sector_col = code3.map(sector_map).fillna("_ssec_ret")

    # Vectorized pick
    available = {c: mkt[c] if c in mkt.columns else pd.Series(np.nan, index=mkt.index)
                 for c in ["_ssec_ret", "_cnt_ret", "_star_ret", "_szsc_ret"]}
    sector_ret = np.select(
        [sector_col == "_cnt_ret", sector_col == "_star_ret", sector_col == "_szsc_ret"],
        [available["_cnt_ret"], available["_star_ret"], available["_szsc_ret"]],
        default=available["_ssec_ret"],
    )
    mkt["excess_ret_sector"] = mkt["intraday_ret"] - sector_ret

    # Intraday beta: rolling 10-bar OLS vs SSEC (per sym)
    if "_ssec_ret" in mkt.columns:
        mkt = mkt.sort_values(["sym", "time"])
        mkt["_stock_pct"] = mkt.groupby("sym")["LastPrice"].pct_change()
        ssec_pct = ssec.copy() if not ssec.empty else pd.DataFrame()
        if not ssec.empty and "_ssec_ret" in ssec.columns:
            ssec_prices = idx[idx["Index"] == INDEX_SSEC][["time", "LastPrice"]].copy()
            ssec_pct_by_time = ssec_prices.set_index("time")["LastPrice"].pct_change()
            mkt["_ssec_pct"] = mkt["time"].map(ssec_pct_by_time)
        else:
            mkt["_ssec_pct"] = np.nan

        # Vectorized beta: 48-step loop over numpy (time × sym) matrices —
        # avoids 4555 per-group Python calls.
        times_sorted = sorted(mkt["time"].unique())
        syms_sorted = sorted(mkt["sym"].unique())
        sym_idx = {s: i for i, s in enumerate(syms_sorted)}
        time_idx_map = {t: i for i, t in enumerate(times_sorted)}
        T, S = len(times_sorted), len(syms_sorted)

        stock_wide = mkt.pivot_table(
            index="time", columns="sym", values="_stock_pct", aggfunc="last"
        ).reindex(index=times_sorted, columns=syms_sorted).values  # (T, S)
        ssec_arr = (
            mkt.drop_duplicates("time")
            .set_index("time")["_ssec_pct"]
            .reindex(times_sorted)
            .values
        )  # (T,)

        beta_mat = np.full((T, S), np.nan)
        W = 10
        for t in range(2, T):
            w = min(W, t + 1)
            ssec_win = ssec_arr[t - w + 1: t + 1]
            valid_s = ~np.isnan(ssec_win)
            if valid_s.sum() < 3:
                continue
            ssec_clean = ssec_win[valid_s]
            ssec_var = np.var(ssec_clean)
            if ssec_var < 1e-10:
                continue
            stock_win = stock_wide[t - w + 1: t + 1, :]  # (w, S)
            stock_win = stock_win[valid_s, :]
            ssec_mean = np.mean(ssec_clean)
            with np.errstate(invalid="ignore"):
                stock_mean = np.nanmean(stock_win, axis=0)
                cov_vec = np.nanmean(
                    stock_win * ssec_clean[:, np.newaxis], axis=0
                ) - stock_mean * ssec_mean
            beta_mat[t, :] = cov_vec / ssec_var

        # Build long-format Series and assign back
        t_arr = np.repeat(times_sorted, S)
        s_arr = np.tile(syms_sorted, T)
        b_arr = beta_mat.ravel()
        beta_long = pd.DataFrame({"time": t_arr, "sym": s_arr, "intraday_beta": b_arr})
        mkt = mkt.merge(beta_long, on=["time", "sym"], how="left")
    else:
        mkt["intraday_beta"] = np.nan

    for col in _IDX_COLS:
        if col not in mkt.columns:
            mkt[col] = np.nan

    return mkt
