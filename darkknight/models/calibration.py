"""
Platt scaling calibration and model diagnostics.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve


def _platt_scale(raw_scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """
    Fit Platt scaling: p_calibrated = sigmoid(A * raw_score + B)
    Returns (A, B).
    """
    def nll(params):
        A, B = params
        p = expit(A * raw_scores + B)
        p = np.clip(p, 1e-10, 1 - 1e-10)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

    result = minimize(nll, [1.0, 0.0], method="Nelder-Mead")
    return result.x[0], result.x[1]


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() == 0:
            continue
        frac = mask.sum() / n
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += frac * abs(acc - conf)
    return float(ece)


def calibrate_and_report(
    val_data: dict,
    train_result: dict,
    output_dir: str = "reports",
) -> dict:
    """
    Calibrate models using Platt scaling on validation set.
    Compute Brier score, ECE, AUC, reliability diagram data.

    Parameters
    ----------
    val_data : {"X": np.ndarray, "y_up": np.ndarray, "y_dn": np.ndarray}
    train_result : output from train_two_stage_model()
    output_dir : directory to write calibration_report.json

    Returns
    -------
    dict with calibration results
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    upside_model = train_result["upside_model"]
    downside_model = train_result["downside_model"]

    X_val = val_data["X"]
    y_up = val_data["y_up"]
    y_dn = val_data["y_dn"]

    # Raw predictions
    p_up_raw = upside_model.predict(X_val)
    p_dn_raw = downside_model.predict(X_val)

    report = {}

    for name, p_raw, y_true in [
        ("upside", p_up_raw, y_up),
        ("downside", p_dn_raw, y_dn),
    ]:
        valid = ~np.isnan(y_true)
        if valid.sum() < 10:
            report[name] = {"error": "insufficient data"}
            continue

        p = p_raw[valid]
        y = y_true[valid]

        # Platt scaling
        try:
            A, B = _platt_scale(p, y)
            p_cal = expit(A * p + B)
        except Exception:
            A, B = 1.0, 0.0
            p_cal = p

        # Metrics
        try:
            auc = float(roc_auc_score(y, p_cal))
        except Exception:
            auc = np.nan

        brier = float(brier_score_loss(y, p_cal))
        ece = _expected_calibration_error(y, p_cal)

        # Reliability diagram data (10 bins)
        try:
            frac_pos, mean_pred = calibration_curve(y, p_cal, n_bins=10, strategy="uniform")
            reliability_data = {
                "mean_predicted": mean_pred.tolist(),
                "fraction_positive": frac_pos.tolist(),
            }
        except Exception:
            reliability_data = {}

        # Precision/recall at deciles
        decile_metrics = []
        thresholds = np.percentile(p_cal, range(10, 100, 10))
        for t in thresholds:
            above = p_cal >= t
            if above.sum() > 0:
                prec = float(y[above].mean())
            else:
                prec = np.nan
            decile_metrics.append({"threshold": float(t), "precision": prec, "n": int(above.sum())})

        # KS statistic
        pos_dist = np.sort(p_cal[y == 1]) if (y == 1).sum() > 0 else np.array([])
        neg_dist = np.sort(p_cal[y == 0]) if (y == 0).sum() > 0 else np.array([])
        if len(pos_dist) > 0 and len(neg_dist) > 0:
            from scipy.stats import ks_2samp
            ks_stat, _ = ks_2samp(pos_dist, neg_dist)
            ks = float(ks_stat)
        else:
            ks = np.nan

        report[name] = {
            "platt_A": float(A),
            "platt_B": float(B),
            "auc": auc,
            "brier_score": brier,
            "ece": ece,
            "ks_statistic": ks,
            "n_samples": int(valid.sum()),
            "positive_rate": float(y.mean()),
            "reliability_diagram": reliability_data,
            "decile_precision": decile_metrics,
        }

    # Save report
    report_path = Path(output_dir) / "calibration_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=lambda x: None if np.isnan(x) else x)
    print(f"[calibration] Report saved to {report_path}")

    return report
