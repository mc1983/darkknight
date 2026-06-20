"""
Real-time signal engine. Produces top-N signals every 5 minutes.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from darkknight.config import Config
from darkknight.data.loader import load_all_days, _load_csv, MARKET_DTYPES, TRADED_DTYPES, INDICES_DTYPES, CORPORATE_DTYPES
from darkknight.data.corporate_actions import build_ca_table, apply_ca_adjustments
from darkknight.features.pipeline import build_feature_matrix, _safe_td_concat
from darkknight.models.trainer import load_models, NON_FEATURE_COLS


def _compute_vol_baselines(
    hist: pd.DataFrame,
    rolling_days: int,
) -> tuple:
    """Compute rolling volume baseline tables from historical market data.

    Called ONCE at load time.  Returns (avg_cum, avg_daily) DataFrames that
    are cheap to merge into each intraday tick (O(today_rows), not O(hist_rows)).
    """
    if hist.empty:
        return pd.DataFrame(), pd.DataFrame()

    dates = sorted(hist["trade_date"].unique())
    if len(dates) > rolling_days:
        dates = dates[-rolling_days:]
    h = hist[hist["trade_date"].isin(dates)].copy()
    h = h.sort_values(["sym", "trade_date", "time"])
    h["_hcv"] = h.groupby(["sym", "trade_date"])["MktVolume"].cumsum()

    avg_cum = (
        h.groupby(["sym", "time"])["_hcv"].mean()
        .reset_index()
        .rename(columns={"_hcv": "_avg_hist_cum_vol"})
    )
    n = len(dates)
    avg_daily = (
        h.groupby("sym")["MktVolume"].sum() / n
    ).reset_index().rename(columns={"MktVolume": "_avg_daily_vol"})

    return avg_cum, avg_daily


@dataclass
class Signal:
    sym: str
    score: float
    p_upside: float
    p_downside: float
    reason_codes: list[str] = field(default_factory=list)
    signal_time: str = ""
    trade_date: str = ""


class RealTimeSignalEngine:
    def __init__(self, config: Config):
        self.config = config
        self.upside_model = None
        self.downside_model = None
        self.feature_cols = None
        self._ca_table = None
        self._hist_market = None  # historical market (prior days only, filtered per date)
        self._hist_loaded_for_date = None  # which date we last loaded history for
        # Pre-computed rolling volume baselines (refreshed when date changes)
        self._vol_avg_cum = None    # avg cumulative vol per (sym, time)
        self._vol_avg_daily = None  # avg total daily vol per sym
        self._sym_prev_close = None  # last close per sym from most recent prior date

    def load_models(self):
        self.upside_model, self.downside_model, self.feature_cols = load_models(
            self.config.model.model_dir
        )
        print("[signal] Models loaded")

    def reload_models(self):
        self.upside_model = None
        self.downside_model = None
        self.feature_cols = None
        self.load_models()

    def _ensure_models(self):
        if self.upside_model is None:
            self.load_models()

    def _load_historical_data(self, date_ts: pd.Timestamp):
        """Load prior-day data and compute baselines for the given date.

        Re-runs automatically when date_ts changes (new trading day), so
        baselines always reflect all completed prior days available on disk.
        Today's intraday files are never read here — tick() reads them fresh.
        """
        if self._hist_loaded_for_date == date_ts:
            return  # already up-to-date for this date

        print(f"[signal] Loading historical data for {date_ts.date()}...")
        try:
            # load_all_days reads from parquet cache when valid; rebuilds when
            # new CSV files appear.  We then filter to strictly prior dates so
            # today's partial intraday file never contaminates baselines.
            data = load_all_days(self.config.data.data_dir, self.config.data.cache_dir)
            all_market = data.get("market", pd.DataFrame())
            corporate_df = data.get("corporate", pd.DataFrame())
            ca_raw = build_ca_table(corporate_df)
            self._ca_table = ca_raw

            # Keep only strictly prior days
            hist = (
                all_market[all_market["trade_date"] < date_ts].copy()
                if not all_market.empty else pd.DataFrame()
            )
            self._hist_market = apply_ca_adjustments(hist, ca_raw) if not hist.empty else hist

            n_days = self._hist_market["trade_date"].nunique() if not self._hist_market.empty else 0
            print(f"[signal] {n_days} prior trading days loaded")

            # Rolling volume baselines — O(hist rows), computed once per date
            self._vol_avg_cum, self._vol_avg_daily = _compute_vol_baselines(
                self._hist_market,
                self.config.features.rolling_volume_days,
            )

            # Prev-close per sym: last bar of the most recent prior date
            if not self._hist_market.empty:
                self._sym_prev_close = (
                    self._hist_market
                    .sort_values(["sym", "trade_date", "time"])
                    .groupby("sym")["LastPrice"]
                    .last()
                )
            else:
                self._sym_prev_close = pd.Series(dtype=float)

            self._hist_loaded_for_date = date_ts

        except Exception as e:
            print(f"[signal] WARNING: failed to load historical data: {e}")
            self._hist_market = pd.DataFrame()
            self._ca_table = pd.DataFrame()
            self._sym_prev_close = pd.Series(dtype=float)
            self._hist_loaded_for_date = date_ts  # don't retry on every tick

    def tick(
        self,
        current_date: str,
        current_time: str,
        data_dir: Optional[str] = None,
    ) -> List[Signal]:
        """
        Generate signals for the given date and time.

        Reads intraday files up to current_time; builds features; scores all stocks.

        Parameters
        ----------
        current_date : "YYYY-MM-DD" or "YYYY.MM.DD"
        current_time : "HH:MM"
        data_dir : override data directory (uses config default if None)

        Returns
        -------
        List of top-N Signal objects
        """
        self._ensure_models()

        data_dir = data_dir or self.config.data.data_dir
        max_positions = self.config.backtest.max_positions
        composite_alpha = self.config.backtest.composite_alpha

        # Normalize date format
        date_str = current_date.replace("-", ".")
        date_ts = pd.Timestamp(current_date.replace(".", "-"))
        intraday_dir = Path(data_dir) / date_str

        # Load/refresh historical baselines for this date (skips if already loaded)
        self._load_historical_data(date_ts)

        if not intraday_dir.exists():
            print(f"[signal] No data directory for {current_date}")
            return []

        # Load today's data
        try:
            mkt_today = _load_csv(intraday_dir / "market.csv", MARKET_DTYPES, date_ts)
            trd_today = _load_csv(intraday_dir / "traded.csv", TRADED_DTYPES, date_ts) \
                if (intraday_dir / "traded.csv").exists() else pd.DataFrame()
            idx_today = _load_csv(intraday_dir / "indices.csv", INDICES_DTYPES, date_ts) \
                if (intraday_dir / "indices.csv").exists() else pd.DataFrame()
        except Exception as e:
            print(f"[signal] Failed to load intraday data: {e}")
            return []

        # Hard clip to current_time — no future bar data ever reaches the feature pipeline.
        # This makes the no-lookahead guarantee structural rather than relying on every
        # feature computation being implicitly causal.
        mkt_today = mkt_today[mkt_today["time"] <= current_time]
        if not trd_today.empty:
            trd_today = trd_today[trd_today["time"] <= current_time]
        if not idx_today.empty:
            idx_today = idx_today[idx_today["time"] <= current_time]

        if mkt_today.empty:
            print(f"[signal] No market data at or before {current_time} for {current_date}")
            return []

        # Inject PrevClose from cached prior-day close — O(today rows), not O(hist rows).
        # _sym_prev_close is the last bar's price per sym from the most recent prior date.
        mkt_today = mkt_today.copy()
        if self._sym_prev_close is not None and len(self._sym_prev_close) > 0:
            mkt_today["PrevClose"] = mkt_today["sym"].map(self._sym_prev_close)
        else:
            mkt_today["PrevClose"] = float("nan")
        mkt_today["PrevClose_adj"] = mkt_today["PrevClose"]
        if self._ca_table is not None and not self._ca_table.empty:
            today_ca = self._ca_table[self._ca_table["trade_date"] == date_ts]
            for _, ca_row in today_ca.iterrows():
                mask = mkt_today["sym"] == ca_row["sym"]
                if mask.any():
                    if ca_row["event"] == "Dividend":
                        mkt_today.loc[mask, "PrevClose_adj"] -= ca_row["factor"]
                    elif ca_row["event"] == "Split":
                        mkt_today.loc[mask, "PrevClose_adj"] *= ca_row["factor"]

        # Inject pre-computed rolling volume baselines directly into mkt_today.
        # This is a cheap O(mkt_today rows) merge — baselines were computed once
        # at load time from the full historical dataset.
        if self._vol_avg_cum is not None and not self._vol_avg_cum.empty:
            mkt_today = mkt_today.merge(self._vol_avg_cum, on=["sym", "time"], how="left")
        if self._vol_avg_daily is not None and not self._vol_avg_daily.empty:
            mkt_today = mkt_today.merge(self._vol_avg_daily, on="sym", how="left")
        market_for_features = mkt_today

        try:
            features = build_feature_matrix(
                market_df=market_for_features,
                traded_df=trd_today,
                indices_df=idx_today,
                ca_table=self._ca_table,
                config=self.config,
                signal_times=[current_time],
            )
        except Exception as e:
            print(f"[signal] Feature computation failed: {e}")
            return []

        if features.empty:
            return []

        # Filter by both date and signal_time (hist dates may also have current_time bars)
        day_feats = features[
            (features["trade_date"] == date_ts) &
            (features["signal_time"] == current_time)
        ]
        if day_feats.empty:
            return []

        # Risk filters
        day_feats = day_feats.copy()

        # Skip near-limit-up
        if "limit_proximity_up" in day_feats.columns:
            day_feats = day_feats[day_feats["limit_proximity_up"].fillna(1.0) > 0.01]

        # Skip abnormal volume (manipulation risk)
        if "abnormal_volume" in day_feats.columns:
            day_feats = day_feats[day_feats["abnormal_volume"].fillna(1.0) <= 10.0]

        # Skip no fund interest
        if "fm_participation" in day_feats.columns:
            day_feats = day_feats[day_feats["fm_participation"].fillna(0) >= 0.001]

        # Large flow filter: require at least one node to be net buying >= threshold
        if "fm_max_node_net_notional" in day_feats.columns:
            min_notional = self.config.backtest.large_flow_min_notional
            day_feats = day_feats[day_feats["fm_max_node_net_notional"].fillna(0) >= min_notional]

        if day_feats.empty:
            return []

        # Score
        available_cols = [c for c in self.feature_cols if c in day_feats.columns]
        X = day_feats[available_cols].fillna(0).values.astype(np.float32)

        # Pad missing columns
        if len(available_cols) < len(self.feature_cols):
            full_X = np.zeros((len(day_feats), len(self.feature_cols)), dtype=np.float32)
            col_idx = {c: i for i, c in enumerate(self.feature_cols)}
            for j, col in enumerate(available_cols):
                if col in col_idx:
                    full_X[:, col_idx[col]] = X[:, j]
            X = full_X

        p_up = self.upside_model.predict(X)
        p_dn = self.downside_model.predict(X)
        scores = p_up - composite_alpha * p_dn

        day_feats = day_feats.copy()
        day_feats["_score"] = scores
        day_feats["_p_up"] = p_up
        day_feats["_p_dn"] = p_dn

        top = day_feats.nlargest(max_positions, "_score")

        signals = []
        for _, row in top.iterrows():
            reason_codes = []
            if row.get("fm_participation", 0) > 0.01:
                reason_codes.append("HIGH_FUND_FLOW")
            if row.get("abnormal_volume", 1.0) > 2.0:
                reason_codes.append("HIGH_VOL")
            if row.get("fm_reversal_signal", 0) == 1:
                reason_codes.append("REVERSAL")

            signals.append(Signal(
                sym=row["sym"],
                score=float(row["_score"]),
                p_upside=float(row["_p_up"]),
                p_downside=float(row["_p_dn"]),
                reason_codes=reason_codes,
                signal_time=current_time,
                trade_date=str(date_ts.date()),
            ))

        # Append to CSV
        self._write_signals(signals, current_date)

        return signals

    def _write_signals(self, signals: List[Signal], date: str):
        out_dir = Path(self.config.signal_engine.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        date_norm = date.replace(".", "-")
        out_path = out_dir / f"{date_norm}.csv"
        write_header = not out_path.exists()
        with open(out_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "trade_date", "signal_time", "sym", "score", "p_upside", "p_downside", "reason_codes"
            ])
            if write_header:
                writer.writeheader()
            for s in signals:
                writer.writerow({
                    "trade_date": s.trade_date,
                    "signal_time": s.signal_time,
                    "sym": s.sym,
                    "score": f"{s.score:.6f}",
                    "p_upside": f"{s.p_upside:.6f}",
                    "p_downside": f"{s.p_downside:.6f}",
                    "reason_codes": "|".join(s.reason_codes),
                })
