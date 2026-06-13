"""
CSV → Parquet cache; load_all_days().

Returns a dict of DataFrames keyed by dataset name:
  {"market": df, "traded": df, "indices": df, "corporate": df}

Each DataFrame has a `trade_date` column (pd.Timestamp).
market / traded / indices are indexed by (trade_date, time, sym or Index).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict

import pandas as pd


# ----- dtype specifications (avoid inference overhead) -----
MARKET_DTYPES = {
    "time": str,
    "sym": str,
    "MktVolume": "float64",
    "VwapPrice": "float64",
    "HighPrice": "float64",
    "LowPrice": "float64",
    "FirstPrice": "float64",
    "LastPrice": "float64",
}

TRADED_DTYPES = {
    "time": str,
    "sym": str,
    "Side": str,
    "AvgExecPrice": "float64",
    "ExecQuantity": "float64",
    "Node": str,
}

INDICES_DTYPES = {
    "time": str,
    "Index": str,
    "AvgPrice": "float64",
    "HighPrice": "float64",
    "LowPrice": "float64",
    "FirstPrice": "float64",
    "LastPrice": "float64",
}

CORPORATE_DTYPES = {
    "sym": str,
    "event": str,
    "factor": "float64",
}


def _list_date_dirs(data_dir: str) -> list[tuple[pd.Timestamp, Path]]:
    """Scan data_dir for YYYY.MM.DD subdirs, return sorted list of (date, path)."""
    pattern = re.compile(r"^(\d{4})\.(\d{2})\.(\d{2})$")
    result = []
    for entry in Path(data_dir).iterdir():
        if entry.is_dir():
            m = pattern.match(entry.name)
            if m:
                dt = pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
                result.append((dt, entry))
    result.sort(key=lambda x: x[0])
    return result


def _cache_is_valid(cache_path: Path, source_dirs: list[Path]) -> bool:
    """Check if cache file is newer than all source CSV files."""
    if not cache_path.exists():
        return False
    cache_mtime = cache_path.stat().st_mtime
    for d in source_dirs:
        for csv_file in d.glob("*.csv"):
            if csv_file.stat().st_mtime > cache_mtime:
                return False
    return True


def _load_csv(path: Path, dtypes: dict, date: pd.Timestamp) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=dtypes)
    df["trade_date"] = date
    return df


def load_all_days(
    data_dir: str,
    cache_dir: str,
    force_rebuild: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Load all trading days from data_dir, caching merged Parquets in cache_dir.

    Returns
    -------
    dict with keys: "market", "traded", "indices", "corporate"
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    date_dirs = _list_date_dirs(data_dir)
    if not date_dirs:
        raise FileNotFoundError(f"No YYYY.MM.DD directories found in {data_dir}")

    source_dirs = [d for _, d in date_dirs]

    datasets = {
        "market": (MARKET_DTYPES, "market.csv"),
        "traded": (TRADED_DTYPES, "traded.csv"),
        "indices": (INDICES_DTYPES, "indices.csv"),
        "corporate": (CORPORATE_DTYPES, "corporate.csv"),
    }

    result: Dict[str, pd.DataFrame] = {}

    for name, (dtypes, fname) in datasets.items():
        cache_path = Path(cache_dir) / f"{name}.parquet"

        if not force_rebuild and _cache_is_valid(cache_path, source_dirs):
            print(f"[loader] Loading {name} from cache: {cache_path}")
            df = pd.read_parquet(cache_path)
            # Parquet/pyarrow may reload trade_date as a timezone-aware or
            # microsecond-precision datetime that pandas stores as a 2-D block
            # (shape (1, n_rows)).  pd.concat of such a block with a freshly-loaded
            # CSV DataFrame (1-D block) triggers a numpy shape-mismatch error.
            # Force naive datetime64[ns] so both sides always have 1-D storage.
            if "trade_date" in df.columns:
                td = df["trade_date"]
                if hasattr(td.dtype, "tz") and td.dtype.tz is not None:
                    td = td.dt.tz_localize(None)
                df["trade_date"] = td.astype("datetime64[ns]")
            result[name] = df
            continue

        print(f"[loader] Building {name} from {len(date_dirs)} source files...")
        frames = []
        for date, ddir in date_dirs:
            csv_path = ddir / fname
            if csv_path.exists():
                try:
                    df = _load_csv(csv_path, dtypes, date)
                    frames.append(df)
                except Exception as e:
                    print(f"[loader] WARNING: failed to load {csv_path}: {e}")
            else:
                print(f"[loader] WARNING: {csv_path} not found, skipping")

        if not frames:
            result[name] = pd.DataFrame()
            continue

        merged = pd.concat(frames, ignore_index=True)

        # Sort by trade_date, then time (if present), then sym/Index
        sort_cols = ["trade_date"]
        if "time" in merged.columns:
            sort_cols.append("time")
        if "sym" in merged.columns:
            sort_cols.append("sym")
        elif "Index" in merged.columns:
            sort_cols.append("Index")
        merged = merged.sort_values(sort_cols).reset_index(drop=True)

        merged.to_parquet(cache_path, index=False)
        print(f"[loader] Saved {name}.parquet ({len(merged):,} rows)")
        result[name] = merged

    return result
