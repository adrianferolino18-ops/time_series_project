"""Builds the data for the Evaluation page from the CSV files written by evaluate_rtl.py."""
import datetime as dt
import json
from pathlib import Path

import pandas as pd

DIR = Path(__file__).parent  # evaluate_rtl.py writes its files here too
FILES = ("eval_raw.csv", "eval_accuracy.csv", "eval_warning.csv")
SECTOR_ORDER = {"household": 0, "commercial": 1, "nfa": 2}
PERIOD_ORDER = {"pre_rtl": 0, "post_rtl": 1}
MODEL_ORDER = {"lstm": 0, "arima": 1, "prophet": 2}


def _records(df: pd.DataFrame) -> list:
    return json.loads(df.to_json(orient="records"))  # NaN becomes null


def _sort(df: pd.DataFrame) -> pd.DataFrame:
    key = pd.DataFrame({
        "s": df["sector"].map(SECTOR_ORDER),
        "p": df["period"].map(PERIOD_ORDER) if "period" in df else 0,
        "m": df["model"].map(MODEL_ORDER),
    })
    return df.loc[key.sort_values(["s", "p", "m"]).index]


def load() -> dict:
    missing = [f for f in FILES if not (DIR / f).exists()]
    if missing:
        return {"available": False, "missing": missing}
    raw = pd.read_csv(DIR / "eval_raw.csv")
    acc = pd.read_csv(DIR / "eval_accuracy.csv")
    warn = pd.read_csv(DIR / "eval_warning.csv")

    # Accuracy averaged over the horizons, by sector, period, and model (Table 6)
    summary = acc.groupby(["sector", "period", "model"])[["rmse", "mae", "mape"]].mean().reset_index()
    summary["best"] = summary["rmse"] == summary.groupby(["sector", "period"])["rmse"].transform("min")

    # MAPE before and after the Rice Tariffication Law (Table 7)
    pivot = summary.pivot_table(index=["sector", "model"], columns="period", values="mape").reset_index()
    if {"pre_rtl", "post_rtl"} <= set(pivot.columns):
        pivot["change"] = pivot["post_rtl"] - pivot["pre_rtl"]

    # MAE by horizon, both periods combined (Table 8)
    raw["ae"] = (raw["actual"] - raw["pred"]).abs()
    by_h = raw.groupby(["sector", "model", "horizon"])["ae"].mean().unstack("horizon")
    horizons = [int(h) for h in by_h.columns]
    by_h.columns = [str(int(h)) for h in by_h.columns]
    by_h = by_h.reset_index()

    origins = raw.groupby(["sector", "period"])["origin"].nunique().groupby("period").max().to_dict()
    stamp = dt.datetime.fromtimestamp((DIR / "eval_accuracy.csv").stat().st_mtime)
    return {
        "available": True,
        "models": sorted(summary["model"].unique(), key=MODEL_ORDER.get),
        "horizons": horizons,
        "origins": {k: int(v) for k, v in origins.items()},
        "generated": stamp.strftime("%Y-%m-%d %H:%M"),
        "summary": _records(_sort(summary)),
        "period_change": _records(_sort(pivot)),
        "horizon": _records(_sort(by_h)),
        "warning": _records(_sort(warn)),
    }
