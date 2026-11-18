"""ARIMA(1,1,1) baseline: rolling holdout evaluation (last 4 months) + true forecast (next 4 months)."""
import warnings
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from metrics import evaluate, to_records

sizeOfMonth = 4 #months: size of both the holdout window and the forecast horizon
ORDER = (1, 1, 1)


def _fit_forecast(series: pd.Series, steps: int):
    """Fit ARIMA on `series`, return (dates, yhat, lower, upper) for the next `steps` months."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore") # statsmodels convergence / frequency warnings
        fitted = ARIMA(series, order=ORDER).fit()
        fc = fitted.get_forecast(steps=steps)
    mean = fc.predicted_mean.clip(lower=0)  # stock cannot be negative
    ci = fc.conf_int(alpha=0.20).clip(lower=0)# 80% interval, same as Prophet
    return mean.index, mean.values, ci.iloc[:, 0].values, ci.iloc[:, 1].values


def run_arima(data: pd.Series) -> dict:
    """`data`: clean monthly-start Series (DatetimeIndex, freq='MS')."""
    train, test = data.iloc[:-sizeOfMonth], data.iloc[-sizeOfMonth:]

    #1. evaluate on the holdout window
    dates, yhat, lo, hi = _fit_forecast(train, sizeOfMonth)
    metrics = evaluate(test.values, yhat)
    test_records = to_records(test.index, yhat, lo, hi)

    #2. Retrain on everything, forecast the unknown future
    f_dates, f_yhat, f_lo, f_hi = _fit_forecast(data, sizeOfMonth)

    return{
        "model": "arima",
        "metrics": metrics,
        "test_predictions": test_records,
        "future_forecast": to_records(f_dates, f_yhat, f_lo, f_hi),
    }


if __name__ == "__main__":
    # from pipeline import load_sector_series
    # import json; print(json.dumps(run_arima(load_sector_series("household")), indent=2))
    pass
