"""
service/main.py — Project FORESIGHT — D6: Scoring Service
Run locally: uvicorn service.main:app --reload
Docs:        http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import pandas as pd
from typing import List, Optional

app = FastAPI(
    title="Project FORESIGHT — Scoring API",
    description="Demand forecast + stockout/overstock risk for NorthBay Living SKUs.",
    version="1.0",
)

PROC = Path(__file__).resolve().parent.parent / "data" / "processed"

_forecasts = None
_risk = None
_load_error = None

def load_data():
    global _forecasts, _risk, _load_error
    try:
        _forecasts = pd.read_parquet(PROC / "lgb_forecasts.parquet")
        _risk      = pd.read_parquet(PROC / "risk_scores.parquet")
        _forecasts["week_start"] = pd.to_datetime(_forecasts["week_start"])
    except FileNotFoundError as e:
        _load_error = str(e)

load_data()

class WeekForecast(BaseModel):
    week_start: str
    forecast_units: float

class SKUResponse(BaseModel):
    sku_id: str
    category: Optional[str] = None
    forecast: List[WeekForecast]
    total_forecast_units: float
    on_hand_units: Optional[int] = None
    stockout_risk: Optional[float] = None
    overstock_risk: Optional[float] = None
    quadrant: Optional[str] = None
    recommended_action: Optional[str] = None
    stockout_rupee: Optional[float] = None
    overstock_rupee: Optional[float] = None

class BatchRequest(BaseModel):
    sku_ids: List[str]

def _build_response(sku_id: str):
    sku_fc   = _forecasts[_forecasts["sku_id"]==sku_id].sort_values("week_start")
    sku_risk = _risk[_risk["sku_id"]==sku_id]
    if len(sku_fc)==0 and len(sku_risk)==0:
        return None
    result = {
        "sku_id": sku_id,
        "category": sku_fc["category"].iloc[0] if len(sku_fc)>0 and "category" in sku_fc.columns else None,
        "forecast": [{"week_start": r["week_start"].strftime("%Y-%m-%d"),
                      "forecast_units": float(r["forecast_lgb"])}
                     for _, r in sku_fc.iterrows()],
        "total_forecast_units": float(sku_fc["forecast_lgb"].sum()) if len(sku_fc)>0 else 0.0,
    }
    if len(sku_risk)>0:
        r = sku_risk.iloc[0]
        result.update({
            "on_hand_units":      int(r["on_hand_units"]),
            "stockout_risk":      float(r["stockout_risk"]),
            "overstock_risk":     float(r["overstock_risk"]),
            "quadrant":           r["quadrant"],
            "recommended_action": r["action"],
            "stockout_rupee":     float(r["stockout_rupee"]),
            "overstock_rupee":    float(r["overstock_rupee"]),
        })
    return result

@app.get("/")
def health():
    if _load_error:
        return {"status":"degraded","error":_load_error}
    return {"status":"ok","skus_available": int(_risk["sku_id"].nunique())}

@app.get("/skus")
def list_skus():
    if _load_error: raise HTTPException(503,"Data not available")
    return {"sku_ids": sorted(_risk["sku_id"].unique().tolist())}

@app.get("/sku/{sku_id}", response_model=SKUResponse)
def get_sku(sku_id: str):
    if _load_error: raise HTTPException(503,"Data not available")
    result = _build_response(sku_id)
    if not result:
        raise HTTPException(404, f"SKU '{sku_id}' not found. Try GET /skus")
    return result

@app.post("/batch")
def batch(req: BatchRequest):
    if _load_error: raise HTTPException(503,"Data not available")
    if not req.sku_ids: raise HTTPException(400,"sku_ids cannot be empty")
    if len(req.sku_ids)>50: raise HTTPException(400,"Max 50 SKUs per request")
    results, not_found = [], []
    for s in req.sku_ids:
        r = _build_response(s)
        (results if r else not_found).append(r if r else s)
    return {"results":results,"not_found":not_found,"count":len(results)}
