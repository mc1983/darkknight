"""
Historical backtest engine.

For each (trade_date, signal_time):
  1. Score all stocks with trained models
  2. Apply filters
  3. Select top N by composite score
  4. Record T+1 returns
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from darkknight.config import Config
from darkknight.models.trainer import load_models, NON_FEATURE_COLS


@dataclass
class DailyResult:
    date: str
    signal_time: str
    positions: list[dict]  # {sym, score, p_upside, p_downside, y_return}
    hit_rate: float
    win_rate: float
    loss_rate: float
    avg_return: float
    pnl: float  # gross
    pnl_net: float  # after transaction costs


@dataclass
class BacktestResult:
    daily: list[DailyResult] = field(default_factory=list)
    overall_hit_rate: float = 0.0
    overall_win_rate: float = 0.0
    overall_avg_return: float = 0.0
    total_pnl: float = 0.0
    sharpe: float = 0.0
    max_drawdown: float = 0.0
    summary: dict = field(default_factory=dict)


class BacktestEngine:
    def __init__(self, config: Config):
        self.config = config
        self.upside_model = None
        self.downside_model = None
        self.feature_cols = None

    def _ensure_models_loaded(self):
        if self.upside_model is None:
            self.upside_model, self.downside_model, self.feature_cols = load_models(
                self.config.model.model_dir
            )

    def run(
        self,
        features_df: pd.DataFrame,
        labels_df: pd.DataFrame,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        signal_time: Optional[str] = None,
        slippage_bps: float = 5.0,
        commission_bps: float = 3.0,
    ) -> BacktestResult:
        """
        Run historical backtest.

        Parameters
        ----------
        features_df : feature matrix from build_feature_matrix()
        labels_df : labels from build_labels()
        start_date : backtest start (inclusive)
        end_date : backtest end (inclusive)
        signal_time : time to generate signals (from config if None)
        slippage_bps : assumed slippage in basis points
        commission_bps : commission in basis points
        """
        self._ensure_models_loaded()

        signal_time = signal_time or self.config.backtest.signal_time
        max_positions = self.config.backtest.max_positions
        composite_alpha = self.config.backtest.composite_alpha
        min_mkt_volume = self.config.backtest.min_mkt_volume
        cost_bps = (slippage_bps + commission_bps) / 10000

        # Filter to signal_time
        feat = features_df[features_df["signal_time"] == signal_time].copy()
        lbl = labels_df[labels_df["signal_time"] == signal_time].copy()

        # Date filtering
        if start_date:
            feat = feat[feat["trade_date"] >= pd.Timestamp(start_date)]
            lbl = lbl[lbl["trade_date"] >= pd.Timestamp(start_date)]
        if end_date:
            feat = feat[feat["trade_date"] <= pd.Timestamp(end_date)]
            lbl = lbl[lbl["trade_date"] <= pd.Timestamp(end_date)]

        # Merge features and labels
        merged = feat.merge(
            lbl[["trade_date", "signal_time", "sym", "y_return", "label_flag"]],
            on=["trade_date", "signal_time", "sym"],
            how="left",
        )

        dates = sorted(merged["trade_date"].unique())
        daily_results = []
        pnl_series = []

        for date in dates:
            day_df = merged[merged["trade_date"] == date].copy()

            # Apply filters
            day_df = day_df[~day_df["sym"].isna()]

            # Filter by min market volume (if cum_volume available)
            if "cum_volume" in day_df.columns:
                day_df = day_df[day_df["cum_volume"].fillna(0) >= min_mkt_volume]

            # Filter suspended and limit-locked
            if "label_flag" in day_df.columns:
                day_df = day_df[~day_df["label_flag"].isin(["SUSPENDED", "LIMIT_UP", "LIMIT_DOWN"])]

            # Filter near-limit-up (use limit_proximity_up)
            if "limit_proximity_up" in day_df.columns:
                day_df = day_df[day_df["limit_proximity_up"].fillna(1.0) > 0.01]

            # Filter abnormal volume (manipulation risk)
            if "abnormal_volume" in day_df.columns:
                day_df = day_df[day_df["abnormal_volume"].fillna(1.0) <= 10.0]

            # Filter no fund interest
            if "fm_participation" in day_df.columns:
                day_df = day_df[day_df["fm_participation"].fillna(0) >= 0.001]

            # Large flow filter: require meaningful fund net buying
            if "fm_max_node_net_notional" in day_df.columns:
                min_notional = self.config.backtest.large_flow_min_notional
                day_df = day_df[day_df["fm_max_node_net_notional"].fillna(0) >= min_notional]

            if day_df.empty:
                continue

            # Get feature matrix
            available_cols = [c for c in self.feature_cols if c in day_df.columns]
            X = day_df[available_cols].fillna(0).values.astype(np.float32)

            # Pad missing columns with 0
            if len(available_cols) < len(self.feature_cols):
                full_X = np.zeros((len(day_df), len(self.feature_cols)), dtype=np.float32)
                col_idx = {c: i for i, c in enumerate(self.feature_cols)}
                for j, col in enumerate(available_cols):
                    if col in col_idx:
                        full_X[:, col_idx[col]] = X[:, j]
                X = full_X

            # Score
            p_up = self.upside_model.predict(X)
            p_dn = self.downside_model.predict(X)
            score = p_up - composite_alpha * p_dn

            day_df = day_df.copy()
            day_df["p_upside"] = p_up
            day_df["p_downside"] = p_dn
            day_df["score"] = score

            # No-lookahead assertion
            assert (day_df["signal_time"] <= signal_time).all(), \
                f"Lookahead detected on {date}: signal_time > {signal_time}"

            # Select top positions
            top = day_df.nlargest(max_positions, "score")

            # Compute P&L
            positions = []
            returns = []
            for _, row in top.iterrows():
                y_ret = row.get("y_return", np.nan)
                if pd.isna(y_ret):
                    continue
                positions.append({
                    "sym": row["sym"],
                    "score": float(row["score"]),
                    "p_upside": float(row["p_upside"]),
                    "p_downside": float(row["p_downside"]),
                    "y_return": float(y_ret),
                })
                returns.append(y_ret)

            if not returns:
                continue

            returns_arr = np.array(returns)
            avg_ret = float(np.mean(returns_arr))
            hit_rate = float(np.mean(returns_arr > 0))
            win_rate = float(np.mean(returns_arr >= 0.03))
            loss_rate = float(np.mean(returns_arr < 0))
            pnl = avg_ret
            pnl_net = avg_ret - cost_bps * 2  # entry + exit

            daily_results.append(DailyResult(
                date=str(date.date()),
                signal_time=signal_time,
                positions=positions,
                hit_rate=hit_rate,
                win_rate=win_rate,
                loss_rate=loss_rate,
                avg_return=avg_ret,
                pnl=pnl,
                pnl_net=pnl_net,
            ))
            pnl_series.append(pnl_net)

        if not daily_results:
            return BacktestResult()

        # Overall metrics
        pnl_arr = np.array(pnl_series)
        all_returns = [p.avg_return for p in daily_results]
        overall_hit = np.mean([p.hit_rate for p in daily_results])
        overall_win = np.mean([p.win_rate for p in daily_results])
        overall_avg = np.mean(all_returns)
        total_pnl = float(pnl_arr.sum())

        # Sharpe (annualized, assuming 240 trading days/year)
        if len(pnl_arr) > 1 and np.std(pnl_arr) > 0:
            sharpe = float(np.mean(pnl_arr) / np.std(pnl_arr) * np.sqrt(240))
        else:
            sharpe = np.nan

        # Max drawdown
        cum_pnl = np.cumsum(pnl_arr)
        running_max = np.maximum.accumulate(cum_pnl)
        drawdowns = cum_pnl - running_max
        max_drawdown = float(drawdowns.min())

        result = BacktestResult(
            daily=daily_results,
            overall_hit_rate=float(overall_hit),
            overall_win_rate=float(overall_win),
            overall_avg_return=float(overall_avg),
            total_pnl=total_pnl,
            sharpe=sharpe,
            max_drawdown=max_drawdown,
            summary={
                "n_days": len(daily_results),
                "signal_time": signal_time,
                "max_positions": max_positions,
                "cost_bps": cost_bps * 10000,
            },
        )
        return result

    def run_multi_time(
        self,
        features_df: pd.DataFrame,
        labels_df: pd.DataFrame,
        signal_times: list[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        slippage_bps: float = 5.0,
        commission_bps: float = 3.0,
    ) -> dict:
        """
        Run backtest independently for each signal_time and collect PnL.

        Returns a dict with:
          - per_time: {time -> BacktestResult}
          - pnl_table: DataFrame (trade_date × signal_time) of daily net PnL
          - summary: list of per-time summary dicts sorted by signal_time
        """
        per_time = {}
        for st in signal_times:
            per_time[st] = self.run(
                features_df, labels_df,
                start_date=start_date, end_date=end_date,
                signal_time=st,
                slippage_bps=slippage_bps,
                commission_bps=commission_bps,
            )

        # Build PnL table: rows = dates, columns = signal_times
        rows = {}
        for st, result in per_time.items():
            for day in result.daily:
                rows.setdefault(day.date, {})[st] = day.pnl_net

        pnl_table = pd.DataFrame(rows).T.sort_index()
        pnl_table.index.name = "trade_date"
        pnl_table = pnl_table.reindex(columns=signal_times)

        summary = []
        for st, result in per_time.items():
            summary.append({
                "signal_time": st,
                "hit_rate": result.overall_hit_rate,
                "win_rate": result.overall_win_rate,
                "avg_return": result.overall_avg_return,
                "sharpe": result.sharpe,
                "max_drawdown": result.max_drawdown,
                "total_pnl": result.total_pnl,
                "n_days": len(result.daily),
            })

        return {"per_time": per_time, "pnl_table": pnl_table, "summary": summary}

    def save_multi_time_report(self, multi_result: dict, output_path: str = "reports/backtest_multi_time.json"):
        """Save multi-time backtest results to JSON."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        pnl_table = multi_result["pnl_table"]
        data = {
            "summary": multi_result["summary"],
            "pnl_table": {
                "dates": pnl_table.index.tolist(),
                "signal_times": pnl_table.columns.tolist(),
                "values": pnl_table.round(6).values.tolist(),
            },
        }
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[backtest] Multi-time report saved to {output_path}")

    def save_report(self, result: BacktestResult, output_path: str = "reports/backtest.json"):
        """Save backtest results to JSON."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        def _serialize(obj):
            if isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            raise TypeError(f"Not serializable: {type(obj)}")

        data = {
            "summary": {
                **result.summary,
                "overall_hit_rate": result.overall_hit_rate,
                "overall_win_rate": result.overall_win_rate,
                "overall_avg_return": result.overall_avg_return,
                "total_pnl": result.total_pnl,
                "sharpe": result.sharpe,
                "max_drawdown": result.max_drawdown,
            },
            "daily": [
                {
                    "date": d.date,
                    "signal_time": d.signal_time,
                    "hit_rate": d.hit_rate,
                    "win_rate": d.win_rate,
                    "loss_rate": d.loss_rate,
                    "avg_return": d.avg_return,
                    "pnl_net": d.pnl_net,
                    "positions": d.positions,
                }
                for d in result.daily
            ],
        }
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2, default=_serialize)
        print(f"[backtest] Report saved to {output_path}")
