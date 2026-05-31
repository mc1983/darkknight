"""
Corporate action adjustments.

corporate.csv has one row per (sym, event, factor) per trade_date.

Dividend: prev_close_adj = prev_close - factor  (ex-div day adjustment)
Split:    adj_price = price * factor

CA applied only to historical lookback computations (PrevClose), not raw intraday prices.
"""
from __future__ import annotations

import pandas as pd


def build_ca_table(corporate_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-(trade_date, sym) CA table from raw corporate_df.

    Returns DataFrame with columns: trade_date, sym, event, factor
    """
    if corporate_df.empty:
        return pd.DataFrame(columns=["trade_date", "sym", "event", "factor"])

    ca = corporate_df[["trade_date", "sym", "event", "factor"]].copy()
    ca = ca.dropna(subset=["factor"])
    return ca.reset_index(drop=True)


def apply_ca_adjustments(
    market_df: pd.DataFrame,
    ca_table: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add an adjusted PrevClose column to market_df.

    PrevClose is computed as the LastPrice of the final bar of the prior trading day
    (the 15:00 bar or the last available bar). Corporate actions are applied:
      - Dividend: PrevClose -= factor  (subtract cash dividend)
      - Split:    PrevClose *= factor  (multiply by split factor)

    Returns market_df with new column `PrevClose` (and `PrevClose_adj`).
    """
    if market_df.empty:
        return market_df

    df = market_df.copy()

    # Compute PrevClose: last bar of prior day per sym
    # Sort by trade_date, time, sym to ensure last-bar is correct
    df_sorted = df.sort_values(["sym", "trade_date", "time"])

    # Get last bar per (sym, trade_date)
    last_bar = (
        df_sorted.groupby(["sym", "trade_date"])["LastPrice"]
        .last()
        .reset_index()
        .rename(columns={"LastPrice": "PrevClose_raw"})
    )

    # Shift by 1 day per sym → this is the prior day's close
    last_bar = last_bar.sort_values(["sym", "trade_date"])
    last_bar["PrevClose"] = last_bar.groupby("sym")["PrevClose_raw"].shift(1)
    last_bar = last_bar.drop(columns=["PrevClose_raw"])

    # Merge PrevClose back into main df
    df = df.merge(last_bar, on=["sym", "trade_date"], how="left")

    if ca_table.empty:
        df["PrevClose_adj"] = df["PrevClose"]
        return df

    # Apply CA adjustments
    # On ex-date (trade_date), PrevClose is already the prior day's close.
    # We adjust this prior-day close on the ex-date to get the CA-adjusted gap.
    ca_indexed = ca_table.set_index(["trade_date", "sym"])

    def _adjust_prev_close(row):
        key = (row["trade_date"], row["sym"])
        if key not in ca_indexed.index:
            return row["PrevClose"]
        ca_rows = ca_indexed.loc[[key]]
        pc = row["PrevClose"]
        if pd.isna(pc):
            return pc
        for _, ca_row in ca_rows.iterrows():
            if ca_row["event"] == "Dividend":
                pc = pc - ca_row["factor"]
            elif ca_row["event"] == "Split":
                pc = pc * ca_row["factor"]
        return pc

    # Vectorized approach: process each unique (trade_date, sym) CA event
    df["PrevClose_adj"] = df["PrevClose"]

    # Group CA by event type for vectorized ops
    for _, ca_row in ca_table.iterrows():
        mask = (df["trade_date"] == ca_row["trade_date"]) & (df["sym"] == ca_row["sym"])
        if mask.any():
            if ca_row["event"] == "Dividend":
                df.loc[mask, "PrevClose_adj"] -= ca_row["factor"]
            elif ca_row["event"] == "Split":
                df.loc[mask, "PrevClose_adj"] *= ca_row["factor"]

    return df
