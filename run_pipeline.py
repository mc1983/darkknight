"""
DarkKnight Pipeline CLI

Usage:
  python run_pipeline.py ingest        # Build Parquet cache
  python run_pipeline.py features      # Build feature matrix
  python run_pipeline.py labels        # Build labels
  python run_pipeline.py train         # Train models
  python run_pipeline.py backtest      # Run historical backtest
  python run_pipeline.py validate      # Run validation checks
  python run_pipeline.py serve         # Start FastAPI signal server
  python run_pipeline.py full          # Run full pipeline (ingest → train → validate)
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from darkknight.config import load_config


def cmd_ingest(config):
    from darkknight.data.loader import load_all_days
    print("[ingest] Building Parquet cache...")
    data = load_all_days(config.data.data_dir, config.data.cache_dir)
    for name, df in data.items():
        print(f"[ingest] {name}: {len(df):,} rows")
    print("[ingest] Done.")
    return data


def cmd_features(config, data=None):
    from darkknight.data.loader import load_all_days
    from darkknight.data.corporate_actions import build_ca_table, apply_ca_adjustments
    from darkknight.features.pipeline import build_feature_matrix

    if data is None:
        data = load_all_days(config.data.data_dir, config.data.cache_dir)

    market_df = data["market"]
    traded_df = data["traded"]
    indices_df = data["indices"]
    corporate_df = data["corporate"]

    print("[features] Building CA table...")
    ca_table = build_ca_table(corporate_df)
    market_adj = apply_ca_adjustments(market_df, ca_table)

    print("[features] Building feature matrix (this may take a while)...")
    features = build_feature_matrix(market_adj, traded_df, indices_df, ca_table, config)

    out_path = config.model.feature_store
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(out_path, index=False)
    print(f"[features] Saved {len(features):,} rows to {out_path}")
    return features, ca_table, market_adj, data


def cmd_labels(config, data=None, ca_table=None, market_adj=None):
    from darkknight.data.loader import load_all_days
    from darkknight.data.corporate_actions import build_ca_table, apply_ca_adjustments
    from darkknight.labels.generator import build_labels
    import pandas as pd

    if data is None:
        data = load_all_days(config.data.data_dir, config.data.cache_dir)

    if ca_table is None:
        ca_table = build_ca_table(data["corporate"])

    if market_adj is None:
        market_adj = apply_ca_adjustments(data["market"], ca_table)

    print("[labels] Building labels...")
    labels = build_labels(market_adj, ca_table, config)

    out_path = config.model.label_store
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(out_path, index=False)
    print(f"[labels] Saved {len(labels):,} rows to {out_path}")

    # Print distribution
    ok = labels[labels["label_flag"] == "OK"]
    print(f"[labels] OK rows: {len(ok):,}")
    if "y_return" in ok.columns:
        print(f"[labels] y_return: mean={ok['y_return'].mean():.4f}, std={ok['y_return'].std():.4f}")
        print(f"[labels] y_win_3pct rate: {ok['y_win_3pct'].mean():.3f}")
        print(f"[labels] y_loss rate: {ok['y_loss'].mean():.3f}")
    print(f"[labels] Flag counts:\n{labels['label_flag'].value_counts().to_string()}")
    return labels


def cmd_train(config):
    import pandas as pd
    from darkknight.models.trainer import train_two_stage_model
    from darkknight.models.calibration import calibrate_and_report

    features = pd.read_parquet(config.model.feature_store)
    labels = pd.read_parquet(config.model.label_store)
    print(f"[train] Loaded features: {len(features):,} rows, labels: {len(labels):,} rows")

    result = train_two_stage_model(features, labels, config)

    calibrate_and_report(result["val_data"], result, output_dir="reports")
    print("[train] Done.")
    return result


def cmd_backtest(config):
    import pandas as pd
    from darkknight.backtest.engine import BacktestEngine

    features = pd.read_parquet(config.model.feature_store)
    labels = pd.read_parquet(config.model.label_store)

    engine = BacktestEngine(config)

    signal_times = config.backtest.signal_times
    if signal_times:
        print(f"[backtest] Running multi-time backtest from {config.model.test_start_date}...")
        print(f"[backtest] Signal times: {signal_times}")
        multi = engine.run_multi_time(
            features, labels,
            signal_times=signal_times,
            start_date=config.model.test_start_date,
        )
        print(f"\n{'time':>6}  {'hit':>5}  {'win':>5}  {'avg_ret':>8}  {'sharpe':>7}  {'maxdd':>8}  {'total_pnl':>10}")
        print("-" * 65)
        for s in multi["summary"]:
            print(f"{s['signal_time']:>6}  {s['hit_rate']:>5.3f}  {s['win_rate']:>5.3f}  "
                  f"{s['avg_return']:>8.4f}  {s['sharpe']:>7.3f}  {s['max_drawdown']:>8.4f}  "
                  f"{s['total_pnl']:>10.4f}")
        print("\n[backtest] PnL table (net, per day):")
        print(multi["pnl_table"].to_string(float_format="{:.4f}".format))
        engine.save_multi_time_report(multi, "reports/backtest_multi_time.json")
        # Also save single-time result for the primary signal_time
        engine.save_report(multi["per_time"][config.backtest.signal_time], "reports/backtest.json")
        return multi
    else:
        print(f"[backtest] Running backtest from {config.model.test_start_date}...")
        result = engine.run(features, labels, start_date=config.model.test_start_date)
        print(f"[backtest] Hit rate : {result.overall_hit_rate:.3f}")
        print(f"[backtest] Win rate : {result.overall_win_rate:.3f}")
        print(f"[backtest] Avg ret  : {result.overall_avg_return:.4f}")
        print(f"[backtest] Sharpe   : {result.sharpe:.3f}")
        print(f"[backtest] Max DD   : {result.max_drawdown:.4f}")
        engine.save_report(result, "reports/backtest.json")
        return result


def cmd_validate(config):
    import pandas as pd
    from darkknight.data.loader import load_all_days
    from darkknight.data.corporate_actions import build_ca_table, apply_ca_adjustments
    from darkknight.backtest.engine import BacktestEngine
    from darkknight.validation.reporter import run_all_validation, WalkForwardValidator

    features = pd.read_parquet(config.model.feature_store)
    labels = pd.read_parquet(config.model.label_store)
    data = load_all_days(config.data.data_dir, config.data.cache_dir)
    ca_table = build_ca_table(data["corporate"])
    market_adj = apply_ca_adjustments(data["market"], ca_table)

    # Run backtest for validation
    engine = BacktestEngine(config)
    backtest_result = engine.run(features, labels)

    report = run_all_validation(
        features_df=features,
        labels_df=labels,
        market_df=market_adj,
        ca_table=ca_table,
        backtest_result=backtest_result,
        indices_df=data["indices"],
        config=config,
    )

    # Walk-forward validation
    print("[validate] Running walk-forward validation...")
    wfv = WalkForwardValidator(config)
    wf_result = wfv.run(features, labels)
    import json
    wf_path = "reports/walk_forward.json"
    with open(wf_path, "w") as f:
        json.dump(wf_result, f, indent=2)
    print(f"[validate] Walk-forward saved to {wf_path}")
    return report


def cmd_serve(config):
    from darkknight.signal.api import start_server
    print(f"[serve] Starting server on port {config.signal_engine.port}...")
    start_server(config)


def cmd_full(config):
    data = cmd_ingest(config)
    features, ca_table, market_adj, _ = cmd_features(config, data=data)
    labels = cmd_labels(config, data=data, ca_table=ca_table, market_adj=market_adj)
    result = cmd_train(config)
    cmd_backtest(config)
    cmd_validate(config)
    print("[full] Pipeline complete.")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1].lower()
    config = load_config("config/config.yaml")

    commands = {
        "ingest": lambda: cmd_ingest(config),
        "features": lambda: cmd_features(config),
        "labels": lambda: cmd_labels(config),
        "train": lambda: cmd_train(config),
        "backtest": lambda: cmd_backtest(config),
        "validate": lambda: cmd_validate(config),
        "serve": lambda: cmd_serve(config),
        "full": lambda: cmd_full(config),
    }

    if command not in commands:
        print(f"Unknown command: {command}")
        print(f"Available: {', '.join(commands.keys())}")
        sys.exit(1)

    # Change to project root
    os.chdir(Path(__file__).parent)
    commands[command]()


if __name__ == "__main__":
    main()
