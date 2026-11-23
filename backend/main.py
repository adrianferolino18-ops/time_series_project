from threading import Lock
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
# from lstm_model import run_lstm
# from prophet_model import run_prophet
from arima_model import run_arima
from lstm import run_lstm
from pipeline import load_sector_series

UNIT = "metric tons"

#Placeholder thresholds
SECTORS = {
    "household": {"label": "Household", "threshold": 100_000},
    "commercial": {"label": "Commercial", "threshold": 150_000},
    "nfa": {"label": "NFA", "threshold": 287_000},
}
# RUNNERS = {"arima": run_arima, "prophet": run_prophet, "lstm": run_lstm}
RUNNERS = {"arima": run_arima, "lstm": run_lstm}
WATCH_MARGIN = 0.10 #watch if forecast is close within 10% above the threshold

app = FastAPI(title="Rice Stock Forecast API")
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
    return{
        "sector": sector,
        "label": SECTORS[sector]["label"],
        "unit": UNIT,
        "threshold": threshold,
        "history": [{"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)} for d, v in series.items()],
        **result, #model, metrics, test_predictions, future_forecast
        "alert": _alert(result["future_forecast"], threshold),
    }


@app.get("/api/forecast/{sector}")
def forecast(sector: str, model: str = "prophet", refresh: bool = False):
    # Plain `def` -> FastAPI runs it in a worker thread, so slow training doesn't block the server.
    if sector not in SECTORS:
        raise HTTPException(404, f"Unknown sector '{sector}'. Use one of {list(SECTORS)}")
    if model not in RUNNERS:
        raise HTTPException(404, f"Unknown model '{model}'. Use one of {list(RUNNERS)}")
    # Key includes the last month in the data, so a new PSA month automatically triggers retraining
    key = (sector, model, load_sector_series(sector).index[-1])
    with _lock: # one training job at a time (TensorFlow/Prophet are heavy)
        if refresh or key not in _cache:
            _cache[key] = _build_payload(sector, model)
        return _cache[key]

# Serve the dashboard from the same origin (mount LAST so /api routes win)
app.mount("/", StaticFiles(directory="static", html=True), name="static")