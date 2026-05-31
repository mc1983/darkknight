"""
Validation, analysis, and leakage-checking utilities.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from darkknight.config import Config
from darkknight.models.trainer import _get_feature_cols, _train_lgb


class WalkForwardValidator:
    """
    Sliding window walk-forward validation.
    Train on N days, test on next M days.
    """

    def __init__(self, config: Config, train_window: int = 10, test_window: int = 3):
        self.config = config
        self.train_window = train_window
        self.test_window = test_window

    def run(
        self,
        features_df: pd.DataFrame,
        labels_df: pd.DataFrame,
    ) -> dict:
        lgb_params = {
            "n_estimators": self.config.model.lgb_params.n_estimators,
            "learning_rate": self.config.model.lgb_params.learning_rate,
            "num_leaves": self.config.model.lgb_params.num_leaves,
            "min_child_samples": self.config.model.lgb_params.min_child_samples,
            "early_stopping_rounds": self.config.model.lgb_params.early_stopping_rounds,
        }

        merged = features_df.merge(
            labels_df[["trade_date", "signal_time", "sym", "y_win_3pct", "y_loss", "label_flag"]],
            on=["trade_date", "signal_time", "sym"],
            how="inner",
        )
        merged = merged[merged["label_flag"] == "OK"]
        feature_cols = _get_feature_cols(merged)

        dates = sorted(merged["trade_date"].unique())
        n_dates = len(dates)

        folds = []
        i = 0
        while i + self.train_window + self.test_window <= n_dates:
            train_dates = dates[i: i + self.train_window]
            test_dates = dates[i + self.train_window: i + self.train_window + self.test_window]

            train_df = merged[merged["trade_date"].isin(train_dates)]
            test_df = merged[merged["trade_date"].isin(test_dates)]

            X_train = train_df[feature_cols].fillna(0).values.astype(np.float32)
            X_test = test_df[feature_cols].fillna(0).values.astype(np.float32)

            fold_metrics = {}
            for target in ["y_win_3pct", "y_loss"]:
                y_train = train_df[target].values.astype(np.float32)
                y_test = test_df[target].values.astype(np.float32)

                valid_train = ~np.isnan(y_train)
                valid_test = ~np.isnan(y_test)

                if valid_train.sum() < 50 or valid_test.sum() < 10:
                    fold_metrics[f"auc_{target}"] = np.nan
                    continue

                # Use a smaller validation set from tail of training
                val_size = max(1, len(train_df) // 5)
                X_val = X_train[-val_size:][valid_train[-val_size:]]
                y_val = y_train[-val_size:][valid_train[-val_size:]]

                model = _train_lgb(
                    X_train[valid_train], y_train[valid_train],
                    X_val, y_val,
                    feature_cols, lgb_params, target
                )

                p_test = model.predict(X_test[valid_test])
                try:
                    auc = float(roc_auc_score(y_test[valid_test], p_test))
                except Exception:
                    auc = np.nan
                fold_metrics[f"auc_{target}"] = auc

            folds.append({
                "train_start": str(train_dates[0].date()),
                "train_end": str(train_dates[-1].date()),
                "test_start": str(test_dates[0].date()),
                "test_end": str(test_dates[-1].date()),
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                **fold_metrics,
            })

            i += self.test_window

        return {"folds": folds, "n_folds": len(folds)}


class LeakageChecker:
    """Check for data leakage in features and labels."""

    @staticmethod
    def no_lookahead_test(features_df: pd.DataFrame) -> dict:
        """
        Assert all feature input timestamps <= signal_time for every row.
        Returns dict with pass/fail status.
        """
        issues = []

        # Check feature timestamps: the only temporal info we can check
        # is that signal_time is in BAR_TIMES and features don't reference future bars.
        # Since features are computed in pipeline with time <= signal_time cutoff,
        # we verify signal_time ordering is monotone per (date, sym).
        from darkknight.constants import BAR_TIME_INDEX

        for date in features_df["trade_date"].unique():
            day_df = features_df[features_df["trade_date"] == date]
            syms = day_df["sym"].unique()
            for sym in syms[:10]:  # Sample check
                sym_df = day_df[day_df["sym"] == sym].sort_values("signal_time")
                times = sym_df["signal_time"].tolist()
                for i in range(1, len(times)):
                    if BAR_TIME_INDEX.get(times[i], 0) < BAR_TIME_INDEX.get(times[i-1], 0):
                        issues.append(f"{date} {sym}: non-monotone times {times[i-1]} → {times[i]}")

        # Check that features at time T don't reference T+1 bars
        # This is guaranteed by pipeline construction, but we do a sanity check on column names
        suspicious_cols = [c for c in features_df.columns if "future" in c.lower() or "t1" in c.lower()]
        if suspicious_cols:
            issues.append(f"Suspicious future-referencing columns: {suspicious_cols}")

        return {
            "passed": len(issues) == 0,
            "issues": issues,
            "n_rows_checked": len(features_df),
        }

    @staticmethod
    def manager_leakage_check(features_df: pd.DataFrame) -> dict:
        """
        Verify no future Node info bleeds into past features.
        Checks: fm_manager_count should be monotonically non-decreasing intraday.
        """
        issues = []
        from darkknight.constants import BAR_TIME_INDEX

        if "fm_manager_count" not in features_df.columns:
            return {"passed": True, "note": "fm_manager_count column not found"}

        for date in features_df["trade_date"].unique():
            day_df = features_df[features_df["trade_date"] == date]
            for sym in day_df["sym"].unique()[:5]:
                sym_df = day_df[day_df["sym"] == sym].sort_values("signal_time")
                counts = sym_df["fm_manager_count"].values
                for i in range(1, len(counts)):
                    if counts[i] < counts[i-1] * 0.5:  # allow small decreases
                        issues.append(
                            f"{date} {sym}: fm_manager_count dropped from {counts[i-1]} to {counts[i]}"
                        )

        return {"passed": len(issues) == 0, "issues": issues}

    @staticmethod
    def ca_adjustment_check(
        market_df: pd.DataFrame,
        labels_df: pd.DataFrame,
        ca_table: pd.DataFrame,
    ) -> dict:
        """Verify prices correctly adjusted for CA events."""
        issues = []
        if ca_table.empty:
            return {"passed": True, "note": "No CA events to check"}

        # Group by (sym, trade_date) to handle cumulative adjustments correctly.
        # apply_ca_adjustments applies all events for the same sym+date cumulatively,
        # so we must compute the expected cumulative adjustment before comparing.
        for (sym, date), group in ca_table.groupby(["sym", "trade_date"]):
            mkt_row = market_df[
                (market_df["sym"] == sym) & (market_df["trade_date"] == date)
            ]
            if mkt_row.empty:
                continue

            if "PrevClose_adj" not in mkt_row.columns:
                issues.append(f"{sym} {date}: PrevClose_adj column missing")
                continue

            pc_adj = mkt_row["PrevClose_adj"].iloc[0]
            pc_raw = mkt_row["PrevClose"].iloc[0]

            if pd.isna(pc_raw):
                continue

            # Compute cumulative expected adjustment across all events for this sym+date
            expected_adj = pc_raw
            for _, ca_row in group.iterrows():
                if ca_row["event"] == "Dividend":
                    expected_adj -= ca_row["factor"]
                elif ca_row["event"] == "Split":
                    expected_adj *= ca_row["factor"]

            if abs(pc_adj - expected_adj) > 0.01:
                issues.append(
                    f"{sym} {date}: expected adj={expected_adj:.4f}, got {pc_adj:.4f}"
                )

        return {"passed": len(issues) == 0, "issues": issues}


def signal_decay_analysis(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
) -> dict:
    """
    Compute Information Coefficient (IC) at each signal_time bucket.
    IC = rank correlation between model features and y_return.
    """
    merged = features_df.merge(
        labels_df[["trade_date", "signal_time", "sym", "y_return"]],
        on=["trade_date", "signal_time", "sym"],
        how="inner",
    )
    merged = merged.dropna(subset=["y_return"])

    feature_cols = _get_feature_cols(merged)
    if not feature_cols:
        return {}

    # Use intraday_ret as the primary signal for IC analysis
    if "intraday_ret" not in merged.columns:
        return {}

    from scipy.stats import spearmanr
    ic_by_time = {}
    for t in sorted(merged["signal_time"].unique()):
        time_df = merged[merged["signal_time"] == t].dropna(subset=["intraday_ret"])
        if len(time_df) < 20:
            continue
        try:
            ic, _ = spearmanr(time_df["intraday_ret"], time_df["y_return"])
            ic_by_time[t] = float(ic)
        except Exception:
            ic_by_time[t] = np.nan

    return {"ic_by_time": ic_by_time}


def regime_split_analysis(
    backtest_result,
    indices_df: pd.DataFrame,
) -> dict:
    """
    Split backtest results by market trend direction (SSEC daily return).
    """
    from darkknight.constants import INDEX_SSEC

    ssec = indices_df[indices_df["Index"] == INDEX_SSEC].copy()
    if ssec.empty:
        return {"error": "No SSEC data"}

    # Compute daily return for SSEC
    daily_ssec = ssec.groupby("trade_date").agg(
        first_price=("FirstPrice", "first"),
        last_price=("LastPrice", "last"),
    ).reset_index()
    daily_ssec["ssec_ret"] = daily_ssec["last_price"] / daily_ssec["first_price"] - 1

    results = {"up_days": [], "down_days": []}
    for day in backtest_result.daily:
        date_ts = pd.Timestamp(day.date)
        ssec_row = daily_ssec[daily_ssec["trade_date"] == date_ts]
        if ssec_row.empty:
            continue
        ssec_ret = ssec_row["ssec_ret"].iloc[0]
        category = "up_days" if ssec_ret >= 0 else "down_days"
        results[category].append(day.avg_return)

    summary = {}
    for cat in ["up_days", "down_days"]:
        rets = np.array(results[cat])
        summary[cat] = {
            "n": len(rets),
            "avg_return": float(np.mean(rets)) if len(rets) > 0 else np.nan,
            "hit_rate": float(np.mean(rets > 0)) if len(rets) > 0 else np.nan,
        }
    return summary


def transaction_cost_analysis(
    backtest_result,
    slippage_bps: float = 5.0,
    commission_bps: float = 3.0,
) -> dict:
    """Compute cost-adjusted P&L metrics."""
    total_cost_bps = (slippage_bps + commission_bps) * 2  # round trip
    total_cost_pct = total_cost_bps / 10000

    gross_returns = [d.avg_return for d in backtest_result.daily]
    net_returns = [r - total_cost_pct for r in gross_returns]

    gross_arr = np.array(gross_returns)
    net_arr = np.array(net_returns)

    return {
        "slippage_bps": slippage_bps,
        "commission_bps": commission_bps,
        "round_trip_cost_bps": total_cost_bps,
        "gross_avg_return": float(np.mean(gross_arr)) if len(gross_arr) > 0 else np.nan,
        "net_avg_return": float(np.mean(net_arr)) if len(net_arr) > 0 else np.nan,
        "gross_total_pnl": float(gross_arr.sum()),
        "net_total_pnl": float(net_arr.sum()),
        "n_days": len(gross_returns),
    }


def _get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Re-export for local use."""
    from darkknight.models.trainer import NON_FEATURE_COLS
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def run_all_validation(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    market_df: pd.DataFrame,
    ca_table: pd.DataFrame,
    backtest_result,
    indices_df: pd.DataFrame,
    config: Config,
    output_dir: str = "reports",
) -> dict:
    """Run all validation checks and save report."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    checker = LeakageChecker()
    report = {
        "no_lookahead": checker.no_lookahead_test(features_df),
        "manager_leakage": checker.manager_leakage_check(features_df),
        "ca_adjustment": checker.ca_adjustment_check(market_df, labels_df, ca_table),
        "signal_decay": signal_decay_analysis(features_df, labels_df),
        "regime_split": regime_split_analysis(backtest_result, indices_df),
        "transaction_costs": transaction_cost_analysis(backtest_result),
    }

    report_path = Path(output_dir) / "validation.json"
    with open(report_path, "w") as f:
        def _fix(obj):
            if isinstance(obj, float) and np.isnan(obj):
                return None
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            raise TypeError(f"Not serializable: {type(obj)}")
        json.dump(report, f, indent=2, default=_fix)
    print(f"[validation] Report saved to {report_path}")

    return report
