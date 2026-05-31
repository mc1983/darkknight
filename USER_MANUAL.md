# DarkKnight User Manual

**Python:** `E:\MC\anaconda3\python.exe`
**Working directory:** `D:\AI\DarkKnight\`

---

## Part 1 — Retraining with New Data

### 1.1 Add New Trading Day Files

Each new trading day needs its own folder under `data/` with exactly 4 files:

```
data/
└── YYYY.MM.DD/          ← folder name must be this exact format
    ├── market.csv
    ├── traded.csv
    ├── indices.csv
    └── corporate.csv
```

**File schemas** (headers must match exactly):

| File | Required columns |
|---|---|
| `market.csv` | `time, sym, MktVolume, VwapPrice, HighPrice, LowPrice, FirstPrice, LastPrice` |
| `traded.csv` | `time, sym, Side, AvgExecPrice, ExecQuantity, Node` |
| `indices.csv` | `time, Index, AvgPrice, HighPrice, LowPrice, FirstPrice, LastPrice` |
| `corporate.csv` | `sym, event, factor` |

- `time` format: `HH:MM` (e.g. `09:25`, `10:00`)
- `sym` format: `XXXXXX.SZ` or `XXXXXX.SS`
- `Side` in traded.csv: `b` (buy) or `s` (sell)
- `corporate.csv` can be empty (just the header row) if no events that day
- `event` in corporate.csv: `Dividend` (factor = cash per share in RMB) or `Split` (factor = split ratio)

### 1.2 Update `config/config.yaml` Date Splits

Open `config/config.yaml` and update the three date boundaries to include the new data. Keep a **time-ordered** train → val → test split with no gaps and no overlap.

```yaml
model:
  train_end_date:   "YYYY-MM-DD"   # last day of training set (inclusive)
  val_end_date:     "YYYY-MM-DD"   # last day of validation set (inclusive)
  test_start_date:  "YYYY-MM-DD"   # first day of test set (inclusive)
```

**Example:** if you add 10 more days (Apr 1–14, skipping weekends/holidays):

```yaml
model:
  train_end_date:   "2026-04-07"   # was 2026-03-18
  val_end_date:     "2026-04-10"   # was 2026-03-21
  test_start_date:  "2026-04-13"   # was 2026-03-24
```

**Rule of thumb:**
- Training set: ~60–70% of all days
- Validation set: ~15% (used for early stopping and calibration)
- Test set: remaining ~15–20% (held out, never used during training)

### 1.3 Run the Full Retrain Pipeline

From the project directory:

```
cd D:\AI\DarkKnight
E:\MC\anaconda3\python.exe run_pipeline.py full
```

This runs all steps in sequence:
1. **ingest** — scans `data/` for new folders, rebuilds only stale Parquet caches
2. **features** — recomputes feature matrix for all days
3. **labels** — recomputes T+1 return labels for all days
4. **train** — retrains both LightGBM models with new split; saves to `models/`
5. **backtest** — re-runs backtest on test set; saves to `reports/backtest.json`
6. **validate** — re-runs all validation checks + walk-forward; saves reports

> **Note:** Steps 2–3 (features and labels) take 15–30 minutes for ~20 days of data.
> Training (step 4) takes 5–10 minutes. Walk-forward (inside step 6) is the slowest.

### 1.4 Run Individual Steps (Optional)

If you only added new days and want to retrain without recomputing everything:

```bash
# Rebuild cache for new dates only (fast — skips unchanged dates)
E:\MC\anaconda3\python.exe run_pipeline.py ingest

# Recompute features and labels (required after adding data)
E:\MC\anaconda3\python.exe run_pipeline.py features
E:\MC\anaconda3\python.exe run_pipeline.py labels

# Retrain models
E:\MC\anaconda3\python.exe run_pipeline.py train

# Re-run backtest and validation
E:\MC\anaconda3\python.exe run_pipeline.py backtest
E:\MC\anaconda3\python.exe run_pipeline.py validate
```

### 1.5 Verify the Retrain

Check these key metrics after retraining:

```bash
# Quick check — prints val AUC and split info
type models\train_val_test_split.json
```

Minimum acceptable thresholds:
- `val_auc_upside` > 0.52
- `val_auc_downside` > 0.52
- Calibration ECE < 0.05 (see `reports/calibration_report.json`)

If AUC drops significantly, check:
1. Date splits in config (is test leaking into train?)
2. New data schema — column names must match exactly
3. Class balance — `y_win_3pct` rate should be 1–5%

---

## Part 2 — Real-Time Signal Generation

### 2.1 Data Setup for Live Day

Before the market opens, create today's data folder. You will write live data into it as the day progresses:

```
data/
└── 2026.04.01/          ← today's folder
    ├── market.csv        ← updated every 5 minutes
    ├── traded.csv        ← updated every 5 minutes
    ├── indices.csv       ← updated every 5 minutes
    └── corporate.csv     ← fixed at open (today's corporate actions, or header-only)
```

**Important:** The engine reads these files fresh on every call to `/signals`. You only need to overwrite/append the files — no server restart required.

Each file should contain **all bars from 09:25 up to the current time**. Do not include future bars.

### 2.2 Start the Signal Server

```bash
cd D:\AI\DarkKnight
E:\MC\anaconda3\python.exe run_pipeline.py serve
```

The server starts on `http://localhost:8000` (port configurable in `config.yaml` under `signal_engine.port`).

You will see:
```
INFO:     Started server process [XXXX]
INFO:     Waiting for startup. Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

Keep this terminal open while trading. The server loads models on first request (~5–10 seconds) and keeps them in memory.

### 2.3 Request Signals (Every 5 Minutes)

Call the `/signals` endpoint with today's date and the current bar time:

**HTTP GET:**
```
GET http://localhost:8000/signals?date=2026-04-01&time=10:00
```

**curl example:**
```bash
curl "http://localhost:8000/signals?date=2026-04-01&time=10:00"
```

**Python example:**
```python
import requests

def get_signals(date: str, time: str) -> list[dict]:
    resp = requests.get(
        "http://localhost:8000/signals",
        params={"date": date, "time": time},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()

# Call at 10:00 bar
signals = get_signals("2026-04-01", "10:00")
for s in signals:
    print(f"{s['sym']}  score={s['score']:.4f}  up={s['p_upside']:.3f}  dn={s['p_downside']:.3f}  {s['reason_codes']}")
```

**Response format (JSON array, up to 5 entries):**
```json
[
  {
    "sym": "000001.SZ",
    "score": 0.5540,
    "p_upside": 0.6679,
    "p_downside": 0.2279,
    "reason_codes": ["HIGH_FUND_FLOW"],
    "signal_time": "10:00",
    "trade_date": "2026-04-01"
  },
  ...
]
```

**Field meanings:**
| Field | Description |
|---|---|
| `sym` | Stock code |
| `score` | Composite score = `p_upside - 0.5 × p_downside` (higher = better) |
| `p_upside` | Probability of ≥3% next-day return |
| `p_downside` | Probability of negative next-day return |
| `reason_codes` | Human-readable tags: `HIGH_FUND_FLOW`, `HIGH_VOL`, `REVERSAL` |

### 2.4 Valid Signal Times

Only these times produce signals (5-min bars):

```
Morning session:  09:25, 09:30, 09:35, ..., 11:30
Afternoon session: 13:00, 13:05, 13:10, ..., 15:00
```

The recommended signal time is **10:30** (highest IC in backtests). Request signals after each 5-min bar closes.

### 2.5 Risk Filters Applied Automatically

The engine silently excludes stocks that fail any of these filters before scoring:

| Filter | Rule | Reason |
|---|---|---|
| Near limit-up | `limit_proximity_up ≤ 1%` | Cannot buy at limit |
| Abnormal volume | `abnormal_volume > 10×` | Manipulation risk |
| No fund interest | `fm_participation < 0.1%` | No institutional flow |

Stocks passing filters are scored, then the top 5 by composite score are returned.

### 2.6 Collected Signal Files

Every `/signals` call automatically appends results to a daily CSV:

```
signals/
└── 2026-04-01.csv
```

**CSV columns:**
```
trade_date, signal_time, sym, score, p_upside, p_downside, reason_codes
```

This file is created fresh each day and appended on every call. It serves as your trading log.

### 2.7 Other API Endpoints

**Health check** — verify server is running:
```bash
curl http://localhost:8000/health
# → {"status": "ok", "engine_loaded": true}
```

**Reload models** — pick up newly trained models without restarting the server:
```bash
curl -X POST http://localhost:8000/reload_models
# → {"status": "models reloaded"}
```

Use `/reload_models` after running `python run_pipeline.py train` to deploy the new models into a running server instance.

**API docs** — auto-generated interactive docs:
```
http://localhost:8000/docs
```

---

## Part 3 — Typical Daily Workflow

### Live Trading Day

```
08:30   Place today's data folder: data/2026.04.01/{market,traded,indices,corporate}.csv
        Start server: python run_pipeline.py serve

09:25   First bar available. Write bar data into the 4 CSV files.
        Call GET /signals?date=2026-04-01&time=09:25

09:30   Write 09:30 bar, call GET /signals?date=2026-04-01&time=09:30
09:35   ...
10:30   → Strongest signal time. Use these signals for T+1 positioning.
...
15:00   Final bar. Last signal call for the day.
        Signals for the day are in signals/2026-04-01.csv
```

### After Market Close (Add Day to Training Data)

```
15:30   Today's CSVs are complete. The data/2026.04.01/ folder is now a training day.
        Update config.yaml date splits if needed.
        Run: python run_pipeline.py full   (or just train if features/labels are up to date)
        After training: POST /reload_models  (if server is still running)
```

---

## Part 4 — Configuration Reference

`config/config.yaml` — all tunable parameters:

```yaml
data:
  data_dir:  D:/AI/DarkKnight/data      # raw CSV root
  cache_dir: D:/AI/DarkKnight/cache     # Parquet cache (auto-rebuilt)

features:
  rolling_volume_days: 5    # days of history for volume baselines
  momentum_bars: 6          # bars for 30-min momentum (6 × 5min = 30min)
  alpha_nodes: []           # high-alpha fund manager Node IDs (empty = use all)

labels:
  target_price_type: vwap   # vwap | open | close  (T+1 target price)
  win_threshold: 0.03       # threshold for y_win_3pct label (3%)
  t1_time: "09:30"          # which T+1 bar to use as target

model:
  train_end_date:   "2026-03-18"
  val_end_date:     "2026-03-21"
  test_start_date:  "2026-03-24"
  lgb_params:
    n_estimators: 500
    learning_rate: 0.05
    num_leaves: 31
    min_child_samples: 50
    early_stopping_rounds: 50

backtest:
  signal_time: "10:00"     # default backtest signal time
  max_positions: 5         # top-N stocks per signal
  composite_alpha: 0.5     # downside penalty weight in score formula
  min_mkt_volume: 100000   # minimum cumulative volume filter

signal_engine:
  port: 8000
  output_dir: D:/AI/DarkKnight/signals
```

**Key tuning parameters:**
- `composite_alpha`: increase (e.g. 0.7) to be more conservative; decrease (e.g. 0.3) for more aggressive picks
- `max_positions`: reduce to 3 for higher-conviction signals; increase to 10 for diversification
- `alpha_nodes`: after running Node-level IC EDA, add the best-performing Node IDs here to focus on smart-money flow
- `win_threshold`: change from 0.03 to 0.05 to train for larger moves only

---

## Part 5 — Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| `No data directory for YYYY-MM-DD` | Folder name format wrong | Rename to `YYYY.MM.DD` (dots not dashes) |
| `Feature computation failed` | CSV missing columns or wrong dtype | Check headers match schema exactly |
| Server returns empty `[]` | All stocks filtered out | Check risk filters; reduce `min_mkt_volume` in config |
| AUC drops after retraining | Date split issue or schema mismatch | Verify config dates; check new CSV headers |
| `ConstantInputWarning` from scipy | Some stocks have flat price at 09:25 | Harmless; IC set to NaN for that time bucket |
| Models not updated in live server | Retrained but server still using old models | Call `POST /reload_models` |
