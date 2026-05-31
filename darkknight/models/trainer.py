"""
Two-stage LightGBM model training.

Stage 1: Upside Classifier → y_win_3pct (binary, optimized for AUC)
Stage 2: Downside Classifier → y_loss (binary, optimized for AUC)

Time-series split (no shuffle):
  Train : first 12 trading days (up to train_end_date)
  Val   : next 3 trading days (up to val_end_date)
  Test  : final 4 trading days (from test_start_date)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from darkknight.config import Config


# Features to exclude from model input
NON_FEATURE_COLS = {
    "trade_date", "signal_time", "sym",
    "y_return", "y_win_3pct", "y_loss", "y_drawdown", "label_flag",
}


def _get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def _split_data(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    config: Config,
) -> Tuple[dict, dict, dict, list[str]]:
    """
    Merge features and labels, then split into train/val/test by date.
    Returns (train_data, val_data, test_data, feature_cols).
    """
    train_end = pd.Timestamp(config.model.train_end_date)
    val_end = pd.Timestamp(config.model.val_end_date)
    test_start = pd.Timestamp(config.model.test_start_date)

    # Use signal_time == backtest signal_time for label matching, or merge all times
    merged = features_df.merge(
        labels_df[["trade_date", "signal_time", "sym", "y_win_3pct", "y_loss", "label_flag"]],
        on=["trade_date", "signal_time", "sym"],
        how="inner",
    )

    # Only use OK-flagged labels for training
    train_df = merged[
        (merged["trade_date"] <= train_end) &
        (merged["label_flag"] == "OK")
    ]
    val_df = merged[
        (merged["trade_date"] > train_end) &
        (merged["trade_date"] <= val_end) &
        (merged["label_flag"] == "OK")
    ]
    test_df = merged[
        (merged["trade_date"] >= test_start)
    ]

    feature_cols = _get_feature_cols(merged)

    def _pack(df):
        return {
            "X": df[feature_cols].values.astype(np.float32),
            "y_up": df["y_win_3pct"].values.astype(np.float32),
            "y_dn": df["y_loss"].values.astype(np.float32),
            "df": df,
        }

    return _pack(train_df), _pack(val_df), _pack(test_df), feature_cols


def _train_lgb(
    X_train, y_train,
    X_val, y_val,
    feature_cols: list[str],
    lgb_params: dict,
    label_name: str,
) -> lgb.Booster:
    train_set = lgb.Dataset(X_train, label=y_train, feature_name=feature_cols)
    val_set = lgb.Dataset(X_val, label=y_val, feature_name=feature_cols, reference=train_set)

    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": lgb_params.get("learning_rate", 0.05),
        "num_leaves": lgb_params.get("num_leaves", 31),
        "min_child_samples": lgb_params.get("min_child_samples", 50),
        "verbose": -1,
        "n_jobs": -1,
    }

    callbacks = [
        lgb.early_stopping(stopping_rounds=lgb_params.get("early_stopping_rounds", 50), verbose=False),
        lgb.log_evaluation(period=100),
    ]

    model = lgb.train(
        params,
        train_set,
        num_boost_round=lgb_params.get("n_estimators", 500),
        valid_sets=[val_set],
        callbacks=callbacks,
    )
    return model


def train_two_stage_model(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    config: Config,
) -> dict:
    """
    Train upside and downside classifiers.

    Saves to config.model.model_dir:
      upside_model.lgb, downside_model.lgb,
      feature_list.json, train_val_test_split.json

    Returns dict with models and metrics.
    """
    model_dir = Path(config.model.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    lgb_params = {
        "n_estimators": config.model.lgb_params.n_estimators,
        "learning_rate": config.model.lgb_params.learning_rate,
        "num_leaves": config.model.lgb_params.num_leaves,
        "min_child_samples": config.model.lgb_params.min_child_samples,
        "early_stopping_rounds": config.model.lgb_params.early_stopping_rounds,
    }

    train_data, val_data, test_data, feature_cols = _split_data(features_df, labels_df, config)

    print(f"[trainer] Train: {len(train_data['df'])} rows")
    print(f"[trainer] Val  : {len(val_data['df'])} rows")
    print(f"[trainer] Test : {len(test_data['df'])} rows")
    print(f"[trainer] Features: {len(feature_cols)}")

    # Check class balance
    for name, data in [("train", train_data), ("val", val_data)]:
        up_rate = np.nanmean(data["y_up"])
        dn_rate = np.nanmean(data["y_dn"])
        print(f"[trainer] {name}: up_rate={up_rate:.3f}, dn_rate={dn_rate:.3f}")

    # Stage 1: Upside classifier
    print("[trainer] Training Stage 1 (upside)...")
    valid_up = ~np.isnan(train_data["y_up"])
    valid_up_val = ~np.isnan(val_data["y_up"])
    upside_model = _train_lgb(
        train_data["X"][valid_up], train_data["y_up"][valid_up],
        val_data["X"][valid_up_val], val_data["y_up"][valid_up_val],
        feature_cols, lgb_params, "upside"
    )

    # Stage 2: Downside classifier
    print("[trainer] Training Stage 2 (downside)...")
    valid_dn = ~np.isnan(train_data["y_dn"])
    valid_dn_val = ~np.isnan(val_data["y_dn"])
    downside_model = _train_lgb(
        train_data["X"][valid_dn], train_data["y_dn"][valid_dn],
        val_data["X"][valid_dn_val], val_data["y_dn"][valid_dn_val],
        feature_cols, lgb_params, "downside"
    )

    # Evaluate on validation set
    val_up_pred = upside_model.predict(val_data["X"])
    val_dn_pred = downside_model.predict(val_data["X"])

    metrics = {}
    try:
        metrics["val_auc_upside"] = float(roc_auc_score(val_data["y_up"][valid_up_val], val_up_pred[valid_up_val]))
        metrics["val_auc_downside"] = float(roc_auc_score(val_data["y_dn"][valid_dn_val], val_dn_pred[valid_dn_val]))
        print(f"[trainer] Val AUC upside  : {metrics['val_auc_upside']:.4f}")
        print(f"[trainer] Val AUC downside: {metrics['val_auc_downside']:.4f}")
    except Exception as e:
        print(f"[trainer] AUC computation failed: {e}")

    # Save models
    upside_path = model_dir / "upside_model.lgb"
    downside_path = model_dir / "downside_model.lgb"
    upside_model.save_model(str(upside_path))
    downside_model.save_model(str(downside_path))
    print(f"[trainer] Saved upside model to {upside_path}")
    print(f"[trainer] Saved downside model to {downside_path}")

    # Save feature list
    feat_path = model_dir / "feature_list.json"
    with open(feat_path, "w") as f:
        json.dump(feature_cols, f, indent=2)

    # Save split info
    split_info = {
        "train_end_date": config.model.train_end_date,
        "val_end_date": config.model.val_end_date,
        "test_start_date": config.model.test_start_date,
        "train_rows": len(train_data["df"]),
        "val_rows": len(val_data["df"]),
        "test_rows": len(test_data["df"]),
        "feature_count": len(feature_cols),
        **metrics,
    }
    split_path = model_dir / "train_val_test_split.json"
    with open(split_path, "w") as f:
        json.dump(split_info, f, indent=2)

    return {
        "upside_model": upside_model,
        "downside_model": downside_model,
        "feature_cols": feature_cols,
        "metrics": metrics,
        "train_data": train_data,
        "val_data": val_data,
        "test_data": test_data,
    }


def load_models(model_dir: str) -> Tuple[lgb.Booster, lgb.Booster, list[str]]:
    """Load trained models from disk."""
    model_dir = Path(model_dir)
    upside_model = lgb.Booster(model_file=str(model_dir / "upside_model.lgb"))
    downside_model = lgb.Booster(model_file=str(model_dir / "downside_model.lgb"))
    with open(model_dir / "feature_list.json") as f:
        feature_cols = json.load(f)
    return upside_model, downside_model, feature_cols
