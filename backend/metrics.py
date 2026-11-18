import numpy as np
import pandas as pd


def evaluate(y_true, y_predic) -> dict:
    """MAE, RMSE, MAPE (%) - identical definitions for ARIMA, Prophet and LSTM."""
    y_true = np.asarray(y_true, dtype=float)
    y_predic = np.asarray(y_predic, dtype=float)
    err =y_true - y_predic
    mask = y_true != 0 #to guard against division by zero in MAPE
    mape = float(np.mean(np.abs(err[mask] / y_true[mask])) * 100) if mask.any() else float("nan")
    return{
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape": mape,
    }


def to_records(dates, yhat, lower=None, upper=None) -> list[dict]:
    """[{date, yhat, lower, upper}] - JSON-safe (dates as ISO strings, floats rounded)."""
    rows = []
    for i, d in enumerate(pd.DatetimeIndex(dates)):
        rows.append({
            "date": d.strftime("%Y-%m-%d"),
            "yhat": round(float(yhat[i]), 2),
            "lower": None if lower is None else round(float(lower[i]), 2),
            "upper": None if upper is None else round(float(upper[i]), 2),
            })
    return rows