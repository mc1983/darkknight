"""
T+1 label generation — fully vectorized.

For each (sym, trade_date, signal_time):
  signal_price  = VwapPrice at (trade_date, signal_time)
  target_price  = VwapPrice on T+1 at t1_time (or open/close per config)
  y_return      = target_price / signal_price - 1
  y_win_3pct    = int(y_return >= win_threshold)
  y_loss        = int(y_return < 0)
  y_drawdown    = min(LowPrice on T+1) / signal_price - 1
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from darkknight.config import Config
from darkknight.data.universe import get_limit_rule


FLAG_OK = "OK"
FLAG_SUSPENDED = "SUSPENDED"
FLAG_LIMIT_UP = "LIMIT_UP"
FLAG_LIMIT_DOWN = "LIMIT_DOWN"
FLAG_NO_T1 = "NO_T1"


def build_labels(
    market_df: pd.DataFrame,
    ca_table: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """
    Build label DataFrame for all (sym, trade_date, signal_time).
    Fully vectorized: no Python per-row loops.
    """
    win_threshold = config.labels.win_threshold
    target_type = config.labels.target_price_type
    t1_time = config.labels.t1_time

    market_df = market_df.sort_values(["trade_date", "sym", "time"]).reset_index(drop=True)
    dates = sorted(market_df["trade_date"].unique())

    # ── CA adjustment lookup: (trade_date, sym) → (addend, multiplier) ──────
    ca_adj = _build_ca_adj(ca_table)

    # ── T+1 date mapping ──────────────────────────────────────────────────────
    date_to_next = {d: dates[i + 1] for i, d in enumerate(dates[:-1])}

    # ── Build T+1 summary per (sym, t1_date) ──────────────────────────────────
    # For each (sym, date), we need:
    #   target_price, min_low, is_suspended, limit_flag, first_price (for limit check)
    t1_summary = _build_t1_summary(market_df, target_type, t1_time)

    # ── Signal prices: all (trade_date, sym, time, VwapPrice) ─────────────────
    signals = market_df[["trade_date", "sym", "time", "VwapPrice", "LastPrice"]].copy()
    signals = signals.rename(columns={
        "time": "signal_time",
        "VwapPrice": "signal_price",
        "LastPrice": "signal_last",
    })

    # Map T+1 date
    signals["t1_date"] = signals["trade_date"].map(date_to_next)

    # Rows with no T+1 (last date)
    no_t1_mask = signals["t1_date"].isna()

    # ── Merge T+1 summary ─────────────────────────────────────────────────────
    signals = signals.merge(
        t1_summary.rename(columns={"trade_date": "t1_date"}),
        on=["t1_date", "sym"],
        how="left",
    )

    # ── Apply CA adjustments to T+1 prices ───────────────────────────────────
    if not ca_adj.empty:
        signals = signals.merge(
            ca_adj.rename(columns={"trade_date": "t1_date"}),
            on=["t1_date", "sym"],
            how="left",
        )
        signals["_ca_add"] = signals["_ca_add"].fillna(0.0)
        signals["_ca_mul"] = signals["_ca_mul"].fillna(1.0)
        signals["target_price"] = signals["target_price"] * signals["_ca_mul"] + signals["_ca_add"]
        signals["min_low"] = signals["min_low"] * signals["_ca_mul"] + signals["_ca_add"]
        signals["first_t1_price"] = signals["first_t1_price"] * signals["_ca_mul"] + signals["_ca_add"]
    else:
        signals["_ca_add"] = 0.0
        signals["_ca_mul"] = 1.0

    # ── Compute returns ───────────────────────────────────────────────────────
    sp = signals["signal_price"].replace(0, np.nan)
    signals["y_return"] = signals["target_price"] / sp - 1
    signals["y_drawdown"] = signals["min_low"] / sp - 1

    # ── Classification labels ─────────────────────────────────────────────────
    signals["y_win_3pct"] = (signals["y_return"] >= win_threshold).astype(float)
    signals["y_loss"] = (signals["y_return"] < 0).astype(float)

    # ── Limit-lock flag ───────────────────────────────────────────────────────
    # Get today's closing price for limit check: signal_last from T day
    # Actually use last bar of T for each (sym, trade_date)
    last_bar = (
        market_df.sort_values(["sym", "trade_date", "time"])
        .groupby(["sym", "trade_date"])["LastPrice"]
        .last()
        .reset_index()
        .rename(columns={"LastPrice": "_today_close"})
    )
    signals = signals.merge(last_bar, on=["sym", "trade_date"], how="left")

    limit_pcts = signals["sym"].map(_limit_pct_series)
    first_ret = (signals["first_t1_price"] / signals["_today_close"] - 1).abs()
    at_limit = first_ret >= 0.99 * limit_pcts
    is_limit_up = at_limit & (signals["first_t1_price"] > signals["_today_close"])
    is_limit_dn = at_limit & (signals["first_t1_price"] <= signals["_today_close"])

    # ── Suspension flag ───────────────────────────────────────────────────────
    is_suspended = signals["t1_volume"].fillna(0) == 0

    # ── Assign label_flag ─────────────────────────────────────────────────────
    signals["label_flag"] = FLAG_OK

    # Order matters: set flags from most to least specific.
    # Suspended (T+1 sym not in dataset OR zero volume) — exclude last-day rows
    t1_missing = signals["target_price"].isna() & ~no_t1_mask
    signals.loc[(t1_missing | is_suspended) & ~no_t1_mask, "label_flag"] = FLAG_SUSPENDED
    signals.loc[(t1_missing | is_suspended) & ~no_t1_mask, ["y_win_3pct", "y_loss"]] = np.nan

    # Limit-lock: set flag but keep y_return; clear classification labels
    eligible = ~no_t1_mask & ~(t1_missing | is_suspended)
    signals.loc[eligible & is_limit_up, "label_flag"] = FLAG_LIMIT_UP
    signals.loc[eligible & is_limit_dn, "label_flag"] = FLAG_LIMIT_DOWN
    signals.loc[(is_limit_up | is_limit_dn) & eligible, ["y_win_3pct", "y_loss"]] = np.nan

    # No T+1 (last date in dataset) — set last so it overrides any accidental mis-flags
    signals.loc[no_t1_mask, "label_flag"] = FLAG_NO_T1
    signals.loc[no_t1_mask, ["y_return", "y_win_3pct", "y_loss", "y_drawdown"]] = np.nan

    # ── Final cleanup ─────────────────────────────────────────────────────────
    keep = [
        "trade_date", "signal_time", "sym",
        "y_return", "y_win_3pct", "y_loss", "y_drawdown", "label_flag",
    ]
    result = signals[keep].copy()
    result["trade_date"] = pd.to_datetime(result["trade_date"])
    return result


# ─────────────────────────────────────────────────────────────────────────────

def _build_t1_summary(
    market_df: pd.DataFrame,
    target_type: str,
    t1_time: str,
) -> pd.DataFrame:
    """
    Build T+1 summary per (trade_date, sym):
      target_price, min_low, first_t1_price, t1_volume (total)
    """
    mkt = market_df.copy()
    mkt = mkt.sort_values(["sym", "trade_date", "time"])

    # First bar per (sym, date)
    first_bar = mkt.groupby(["sym", "trade_date"]).first().reset_index()[
        ["sym", "trade_date", "FirstPrice", "LastPrice", "VwapPrice"]
    ]
    first_bar["first_t1_price"] = first_bar["FirstPrice"].fillna(first_bar["LastPrice"])

    # Min low per (sym, date)
    min_low = mkt.groupby(["sym", "trade_date"])["LowPrice"].min().reset_index().rename(
        columns={"LowPrice": "min_low"}
    )

    # Total volume per (sym, date) for suspension check
    total_vol = mkt.groupby(["sym", "trade_date"])["MktVolume"].sum().reset_index().rename(
        columns={"MktVolume": "t1_volume"}
    )

    # Target price
    if target_type == "vwap":
        # VwapPrice at t1_time; fall back to first bar if missing
        t1_bar = mkt[mkt["time"] == t1_time][["sym", "trade_date", "VwapPrice"]].copy()
        if t1_bar.empty:
            t1_bar = first_bar[["sym", "trade_date", "VwapPrice"]]
        t1_bar = t1_bar.rename(columns={"VwapPrice": "target_price"})
    elif target_type == "open":
        t1_bar = first_bar[["sym", "trade_date", "first_t1_price"]].rename(
            columns={"first_t1_price": "target_price"}
        )
    elif target_type == "close":
        last_bar = mkt.groupby(["sym", "trade_date"]).last().reset_index()[
            ["sym", "trade_date", "LastPrice"]
        ].rename(columns={"LastPrice": "target_price"})
        t1_bar = last_bar
    else:
        t1_bar = first_bar[["sym", "trade_date", "VwapPrice"]].rename(
            columns={"VwapPrice": "target_price"}
        )

    # Merge all
    summary = first_bar[["sym", "trade_date", "first_t1_price"]].merge(
        min_low, on=["sym", "trade_date"]
    ).merge(
        total_vol, on=["sym", "trade_date"]
    ).merge(
        t1_bar, on=["sym", "trade_date"]
    )

    return summary


def _build_ca_adj(ca_table: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-(trade_date, sym) CA adjustment: addend and multiplier.
    Dividend: addend -= factor; Split: multiplier *= factor
    """
    if ca_table.empty:
        return pd.DataFrame(columns=["trade_date", "sym", "_ca_add", "_ca_mul"])

    rows = []
    for (date, sym), group in ca_table.groupby(["trade_date", "sym"]):
        add = 0.0
        mul = 1.0
        for _, row in group.iterrows():
            if row["event"] == "Dividend":
                add -= row["factor"]
            elif row["event"] == "Split":
                mul *= row["factor"]
        rows.append({"trade_date": date, "sym": sym, "_ca_add": add, "_ca_mul": mul})

    return pd.DataFrame(rows)


def _limit_pct_series(sym: str) -> float:
    return get_limit_rule(sym)
