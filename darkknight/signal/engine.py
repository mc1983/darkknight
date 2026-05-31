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
from darkknight.features.pipeline import build_feature_matrix
from darkknight.models.trainer import load_models, NON_FEATURE_COLS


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
        self._hist_market = None  # historical market for rolling baselines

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

    def _load_historical_data(self):
        """Load prior days' data for rolling volume baselines."""
        if self._hist_market is not None:
            return
        try:
            data = load_all_days(self.config.data.data_dir, self.config.data.cache_dir)
            self._hist_market = data.get("market", pd.DataFrame())
            corporate_df = data.get("corporate", pd.DataFrame())
            ca_raw = build_ca_table(corporate_df)
            self._hist_market = apply_ca_adjustments(self._hist_market, ca_raw)
            self._ca_table = ca_raw
        except Exception as e:
            print(f"[signal] WARNING: failed to load historical data: {e}")
            self._hist_market = pd.DataFrame()
            self._ca_table = pd.DataFrame()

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
        self._load_historical_data()

        data_dir = data_dir or self.config.data.data_dir
        max_positions = self.config.backtest.max_positions
        composite_alpha = self.config.backtest.composite_alpha

        # Normalize date format
        date_str = current_date.replace("-", ".")
        date_ts = pd.Timestamp(current_date.replace(".", "-"))
        intraday_dir = Path(data_dir) / date_str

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

        # Apply CA adjustments to today
        if not self._ca_table.empty:
            mkt_combined = apply_ca_adjustments(
                pd.concat([self._hist_market, mkt_today], ignore_index=True),
                self._ca_table,
            )
            mkt_today = mkt_combined[mkt_combined["trade_date"] == date_ts]
        else:
            mkt_today = apply_ca_adjustments(mkt_today, pd.DataFrame())

        # Build features (today only, up to current_time)
        hist_for_baselines = self._hist_market[self._hist_market["trade_date"] < date_ts] \
            if not self._hist_market.empty else pd.DataFrame()

        try:
            features = build_feature_matrix(
                market_df=mkt_today,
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

        day_feats = features[features["signal_time"] == current_time]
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
