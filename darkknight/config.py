"""
YAML config loader → typed dataclass.
"""
from __future__ import annotations

import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class DataConfig:
    data_dir: str = "D:/AI/DarkKnight/data"
    cache_dir: str = "D:/AI/DarkKnight/cache"


@dataclass
class FeaturesConfig:
    rolling_volume_days: int = 5
    momentum_bars: int = 6
    alpha_nodes: List[str] = field(default_factory=list)


@dataclass
class LabelsConfig:
    target_price_type: str = "vwap"
    win_threshold: float = 0.03
    t1_time: str = "09:30"


@dataclass
class LGBParams:
    n_estimators: int = 500
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 50
    early_stopping_rounds: int = 50


@dataclass
class ModelConfig:
    train_end_date: str = "2026-03-18"
    val_end_date: str = "2026-03-21"
    test_start_date: str = "2026-03-24"
    feature_store: str = "D:/AI/DarkKnight/features/features.parquet"
    label_store: str = "D:/AI/DarkKnight/labels/labels.parquet"
    model_dir: str = "D:/AI/DarkKnight/models"
    lgb_params: LGBParams = field(default_factory=LGBParams)


@dataclass
class BacktestConfig:
    signal_time: str = "10:00"
    signal_times: List[str] = field(default_factory=list)
    max_positions: int = 5
    composite_alpha: float = 0.5
    min_mkt_volume: int = 100_000
    large_flow_min_notional: float = 5_000_000


@dataclass
class SignalEngineConfig:
    port: int = 8000
    output_dir: str = "D:/AI/DarkKnight/signals"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    labels: LabelsConfig = field(default_factory=LabelsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    signal_engine: SignalEngineConfig = field(default_factory=SignalEngineConfig)


def load_config(path: str = "config/config.yaml") -> Config:
    p = Path(path)
    if not p.exists():
        return Config()

    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = Config()

    if "data" in raw:
        cfg.data = DataConfig(**raw["data"])

    if "features" in raw:
        feat = raw["features"]
        cfg.features = FeaturesConfig(
            rolling_volume_days=feat.get("rolling_volume_days", 5),
            momentum_bars=feat.get("momentum_bars", 6),
            alpha_nodes=feat.get("alpha_nodes", []),
        )

    if "labels" in raw:
        cfg.labels = LabelsConfig(**raw["labels"])

    if "model" in raw:
        m = raw["model"]
        lgb_raw = m.pop("lgb_params", {})
        lgb = LGBParams(**lgb_raw)
        cfg.model = ModelConfig(
            train_end_date=m.get("train_end_date", "2026-03-18"),
            val_end_date=m.get("val_end_date", "2026-03-21"),
            test_start_date=m.get("test_start_date", "2026-03-24"),
            feature_store=m.get("feature_store", "D:/AI/DarkKnight/features/features.parquet"),
            label_store=m.get("label_store", "D:/AI/DarkKnight/labels/labels.parquet"),
            model_dir=m.get("model_dir", "D:/AI/DarkKnight/models"),
            lgb_params=lgb,
        )

    if "backtest" in raw:
        bt = raw["backtest"]
        cfg.backtest = BacktestConfig(
            signal_time=bt.get("signal_time", "10:00"),
            signal_times=bt.get("signal_times", []),
            max_positions=bt.get("max_positions", 5),
            composite_alpha=bt.get("composite_alpha", 0.5),
            min_mkt_volume=bt.get("min_mkt_volume", 100_000),
            large_flow_min_notional=bt.get("large_flow_min_notional", 5_000_000),
        )

    if "signal_engine" in raw:
        cfg.signal_engine = SignalEngineConfig(**raw["signal_engine"])

    return cfg
