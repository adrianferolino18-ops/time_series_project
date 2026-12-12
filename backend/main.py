import csv
import datetime as dt
import io
import os
import secrets
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import db
import evaluation_view
from arima_model import run_arima
from config import SECTORS, UNIT, WATCH_MARGIN
from lstm import run_lstm
from pipeline import load_sector_series
from prophet_model import run_prophet

RUNNERS = {"arima": run_arima, "prophet": run_prophet, "lstm": run_lstm}
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "change-me")  # set a real value before showing the app to anyone


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()  # creates tables; seeds from the PSA Excel file on the first run only
    yield


app = FastAPI(title="Rice Stock Forecast API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])

_cache: dict[tuple, dict] = {}
_lock = Lock()


def _level(value: float, threshold: float) -> str:
    if value < threshold:
        return "critical"
    if value < threshold * (1 + WATCH_MARGIN):
        return "watch"
    return "normal"


def _alert(forecast: list[dict], threshold: float) -> dict:
    months = [{"date": f["date"], "yhat": f["yhat"], "level": _level(f["yhat"], threshold)} for f in forecast]
    below = [m for m in months if m["level"] == "critical"]
    if below:
        return {"level": "critical", "first_breach": below[0]["date"], "months": months,
                "message": f"Projected stock falls below the buffer level in {below[0]['date'][:7]}."}
    lowest = min(forecast, key=lambda f: f["yhat"])
    if any(m["level"] == "watch" for m in months):
        return {"level": "watch", "first_breach": None, "months": months,
                "message": f"Projected stock is near the buffer level in {lowest['date'][:7]}."}
    return {"level": "normal", "first_breach": None, "months": months,
            "message": "Projected stock stays above the buffer level."}


def _build_payload(sector: str, model: str) -> dict:
    series = load_sector_series(sector)
    result = RUNNERS[model](series)
    threshold = SECTORS[sector]["threshold"]
    return {
        "sector": sector, "label": SECTORS[sector]["label"], "unit": UNIT, "threshold": threshold,
        "history": [{"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)} for d, v in series.items()],
        **result,  # model, metrics, test_predictions, future_forecast
        "alert": _alert(result["future_forecast"], threshold),
    }


@app.get("/api/forecast/{sector}")
def forecast(sector: str, model: str = "lstm", refresh: bool = False):
    # Plain `def` -> FastAPI runs it in a worker thread, so slow training doesn't block the server.
    if sector not in SECTORS:
        raise HTTPException(404, f"Unknown sector '{sector}'. Use one of {list(SECTORS)}")
    if model not in RUNNERS:
        raise HTTPException(404, f"Unknown model '{model}'. Use one of {list(RUNNERS)}")
    # The key includes the last month stored, so a newly posted month triggers retraining automatically.
    key = (sector, model, db.last_month(sector))
    with _lock:  # one training job at a time (TensorFlow/Prophet are heavy)
        if refresh or key not in _cache:
            _cache[key] = _build_payload(sector, model)
        return _cache[key]


# ---------------------------------------------------------------- admin: post the latest monthly stock
def require_admin(x_admin_token: str = Header(default="")):
    if not secrets.compare_digest(x_admin_token.encode(), ADMIN_TOKEN.encode()):
        raise HTTPException(401, "Invalid admin token")


class MonthEntry(BaseModel):
    month: str  # "YYYY-MM"
    household: float
    commercial: float
    nfa: float


def _save(month_text: str, values: dict, source: str) -> str:
    try:
        month = dt.datetime.strptime(month_text.strip()[:7], "%Y-%m").date()
        status = db.upsert_month(month, values, source)
    except ValueError as e:
        raise HTTPException(422, str(e))
    _cache.clear()  # corrections to an existing month must not serve stale forecasts
    return status


@app.post("/api/admin/stock", dependencies=[Depends(require_admin)])
def post_month(e: MonthEntry):
    status = _save(e.month, {"household": e.household, "commercial": e.commercial, "nfa": e.nfa}, "admin_form")
    return {"status": status, "month": e.month[:7]}


@app.post("/api/admin/upload", dependencies=[Depends(require_admin)])
async def upload_csv(file: UploadFile = File(...)):
    """CSV with header: month,household,commercial,nfa (month as YYYY-MM). Rows are applied oldest first."""
    rows = list(csv.DictReader(io.StringIO((await file.read()).decode("utf-8-sig"))))
    rows.sort(key=lambda r: r.get("month", ""))
    done = []
    for i, r in enumerate(rows, start=2):
        try:
            vals = {k: float(r[k]) for k in ("household", "commercial", "nfa")}
        except (KeyError, TypeError, ValueError):
            raise HTTPException(422, f"Row {i}: need numeric household, commercial, nfa columns")
        done.append({"month": r["month"][:7], "status": _save(r["month"], vals, "admin_csv")})
    return {"rows": done}


@app.get("/api/admin/records", dependencies=[Depends(require_admin)])
def records():
    return db.recent(12)


@app.get("/api/evaluation")
def evaluation():
    """Results of evaluate_rtl.py (pre/post-RTL, horizons, early warning) for the Evaluation page."""
    return evaluation_view.load()


# Serve the dashboard from the same origin (mount LAST so /api routes win)
app.mount("/", StaticFiles(directory="static", html=True), name="static")
