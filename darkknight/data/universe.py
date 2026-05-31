"""
Trading universe utilities.
"""
from __future__ import annotations

import pandas as pd
from darkknight.constants import LIMIT_RULES, DEFAULT_LIMIT, ST_LIMIT


def get_trading_universe(market_df: pd.DataFrame, date: pd.Timestamp) -> list[str]:
    """
    Returns list of symbols with at least one bar on the given trade_date.
    """
    day_df = market_df[market_df["trade_date"] == date]
    return sorted(day_df["sym"].unique().tolist())


def is_suspended(sym: str, date: pd.Timestamp, market_df: pd.DataFrame) -> bool:
    """
    True if stock has all-NaN or zero-volume bars on the given date.
    """
    mask = (market_df["trade_date"] == date) & (market_df["sym"] == sym)
    day_df = market_df[mask]
    if day_df.empty:
        return True
    volumes = day_df["MktVolume"].fillna(0)
    return (volumes == 0).all()


def get_limit_rule(sym: str) -> float:
    """
    Returns the limit-up/down percentage for a given symbol.
    """
    # Extract numeric prefix (first 3 digits before the exchange suffix)
    code = sym.split(".")[0]
    prefix3 = code[:3]
    prefix1 = code[:1]  # unused currently but kept for ST detection if needed

    if prefix3 in LIMIT_RULES:
        return LIMIT_RULES[prefix3]

    return DEFAULT_LIMIT


def is_near_limit_up(sym: str, last_price: float, prev_close: float) -> bool:
    """True if within 1% of limit-up price."""
    if pd.isna(prev_close) or prev_close <= 0 or pd.isna(last_price):
        return False
    limit_pct = get_limit_rule(sym)
    limit_up = prev_close * (1 + limit_pct)
    return last_price >= limit_up * 0.99


def is_near_limit_down(sym: str, last_price: float, prev_close: float) -> bool:
    """True if within 1% of limit-down price."""
    if pd.isna(prev_close) or prev_close <= 0 or pd.isna(last_price):
        return False
    limit_pct = get_limit_rule(sym)
    limit_dn = prev_close * (1 - limit_pct)
    return last_price <= limit_dn * 1.01


def is_at_limit(sym: str, price: float, prev_close: float, threshold: float = 0.99) -> tuple[bool, bool]:
    """
    Returns (at_limit_up, at_limit_down).
    threshold: fraction of limit price to count as "at limit" (0.99 = within 1%)
    """
    if pd.isna(prev_close) or prev_close <= 0 or pd.isna(price):
        return False, False
    limit_pct = get_limit_rule(sym)
    limit_up = prev_close * (1 + limit_pct)
    limit_dn = prev_close * (1 - limit_pct)
    at_up = price >= limit_up * threshold
    at_dn = price <= limit_dn * (2 - threshold)
    return at_up, at_dn
