# DarkKnight — Progress Log

## Project
China A-share quantitative trading research platform.
Pipeline: data ingestion → feature engineering → T+1 labels → two-stage ML → backtest → signal engine.

**Python env:** `E:\MC\anaconda3\python.exe`
**Run CLI:** `E:\MC\anaconda3\python.exe run_pipeline.py <command>`

---

## Pipeline Commands

```
python run_pipeline.py ingest        # Build Parquet cache from raw CSVs
python run_pipeline.py features      # Build feature matrix → features/features.parquet
python run_pipeline.py labels        # Build labels → labels/labels.parquet
python run_pipeline.py train         # Train models → models/
python run_pipeline.py backtest      # Run backtest → reports/backtest.json
python run_pipeline.py validate      # Run all validation → reports/validation.json + walk_forward.json
python run_pipeline.py serve         # Start FastAPI signal server (port 8000)
python run_pipeline.py full          # ingest → features → labels → train → backtest → validate
```

---

## Current Status (2026-05-31)

### Completed Steps

| Step | Output | Notes |
|---|---|---|
| Ingest | `cache/` (4 parquets) | 21 trading days, Mar 2–27 2026 |
| Features | `features/features.parquet` | 4,342,195 rows × 37 features |
| Labels | `labels/labels.parquet` | T+1 return labels with SUSPENDED/LIMIT flags |
| Train | `models/upside_model.lgb` + `downside_model.lgb` | Val AUC: 0.743 (upside), 0.751 (downside) |
| Calibration | `reports/calibration_report.json` | ECE 0.0016 (upside), 0.017 (downside) |
| Backtest | `reports/backtest.json` | 3 test days (Mar 24–26); hit rate 67%, Sharpe 8.67 |
| Validation | `reports/validation.json` | No-lookahead PASSED; leakage PASSED; IC peaks 10:30–10:40 |

### In Progress
- Walk-forward validation (`reports/walk_forward.json`) — running now

### Not Yet Started
- Signal server (`python run_pipeline.py serve`)

---

## Model Performance

### Train/Val/Test Split
- Train: 12 days (2026-03-02 to 2026-03-18) — 2,725,228 rows
- Val:   3 days (2026-03-19 to 2026-03-21) — 456,171 rows
- Test:  4 days (2026-03-24 to 2026-03-27) — 913,945 rows (Mar 27 has no T+1 labels)

### Validation AUC
| Model | Val AUC | KS Stat |
|---|---|---|
| Upside (y_win_3pct) | 0.743 | 0.401 |
| Downside (y_loss) | 0.751 | 0.411 |

### Backtest (Test Set — 3 days)
| Date | Hit Rate | Win Rate | Avg Return |
|---|---|---|---|
| 2026-03-24 | 80% | 80% | +6.1% |
| 2026-03-25 | 100% | 40% | +2.3% |
| 2026-03-26 | 20% | 0% | -2.2% |
| **Overall** | **67%** | **40%** | **+2.1%** |

Net avg return after costs (16 bps round-trip): +0.23%/day across 18 full-pipeline days.
Regime split: up days avg +1.26%, down days avg -0.31%.

### Signal Decay (IC by time)
IC peaks in 10:30–10:40 range (~0.136), drops after 14:30. Optimal signal time: **10:30**.

---

## Data Schema

| File | Columns | Rows/day |
|---|---|---|
| `market.csv` | time, sym, MktVolume, VwapPrice, HighPrice, LowPrice, FirstPrice, LastPrice | ~228K |
| `traded.csv` | time, sym, Side (b/s), AvgExecPrice, ExecQuantity, Node | ~770K |
| `indices.csv` | time, Index, AvgPrice, HighPrice, LowPrice, FirstPrice, LastPrice | ~200 |
| `corporate.csv` | sym, event, factor | ~5–10 |

- Stock codes: `.SZ` = Shenzhen, `.SS` = Shanghai
- 52 bars/day: 09:25 (call auction) + 09:30–11:30 + 13:00–15:00 (5-min)
- ~4,500 symbols/day; ~109 unique fund manager Nodes/day
- `traded.csv` has multiple rows per (time, sym) — one per Node×Side; already aggregated at that level

---

## Known Issues / TODO

- [ ] Walk-forward report pending (`reports/walk_forward.json`)
- [ ] Signal server not yet deployed (`python run_pipeline.py serve`)
- [ ] Backtest only covers 3/4 test days (Mar 27 excluded — no T+1 labels, by design)
- [ ] Only Dividend events seen in data; Split handling implemented but untested
- [ ] `alpha_nodes` in config is empty — needs IC-per-Node EDA to populate high-alpha Node list

---

## Architecture Notes

- **No-lookahead**: Features at time T only use bars ≤ T on current day + prior days for rolling baselines
- **CA scope**: Corporate actions adjust only `PrevClose` (for gap/return calculations); raw intraday prices untouched
- **Cache invalidation**: Parquet cache rebuilt if any source CSV is newer than cache file
- **Composite score**: `score = p_upside - 0.5 * p_downside` (configurable in `config.yaml`)
