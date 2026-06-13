"""
FastAPI REST API for real-time signal serving.

GET  /signals?date=2026-03-27&time=10:00
GET  /health
POST /reload_models
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from darkknight.config import load_config
from darkknight.signal.engine import RealTimeSignalEngine, Signal


app = FastAPI(title="DarkKnight Signal API", version="1.0")
_engine: Optional[RealTimeSignalEngine] = None


def get_engine() -> RealTimeSignalEngine:
    global _engine
    if _engine is None:
        config = load_config("config/config.yaml")
        _engine = RealTimeSignalEngine(config)
    return _engine


class SignalResponse(BaseModel):
    sym: str
    score: float
    p_upside: float
    p_downside: float
    reason_codes: List[str]
    signal_time: str
    trade_date: str


@app.get("/health")
def health():
    return {"status": "ok", "engine_loaded": _engine is not None}


@app.get("/signals", response_model=List[SignalResponse])
def get_signals(
    date: str = Query(..., description="Trade date YYYY-MM-DD"),
    time: str = Query(..., description="Signal time HH:MM"),
):
    engine = get_engine()
    try:
        signals = engine.tick(current_date=date, current_time=time)
    except Exception as e:
        import traceback
        traceback.print_exc()          # full traceback to server stdout
        raise HTTPException(status_code=500, detail=str(e))

    return [
        SignalResponse(
            sym=s.sym,
            score=s.score,
            p_upside=s.p_upside,
            p_downside=s.p_downside,
            reason_codes=s.reason_codes,
            signal_time=s.signal_time,
            trade_date=s.trade_date,
        )
        for s in signals
    ]


@app.post("/reload_models")
def reload_models():
    engine = get_engine()
    engine.reload_models()
    return {"status": "models reloaded"}


def start_server(config=None):
    import uvicorn
    cfg = config or load_config("config/config.yaml")
    uvicorn.run(app, host="0.0.0.0", port=cfg.signal_engine.port)
