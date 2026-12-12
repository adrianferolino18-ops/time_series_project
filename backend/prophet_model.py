import pandas as pd
import logging 
from prophet import Prophet 
from metrics import evaluate, to_records

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

sizeOfMonth = 4 #months: size of both the holdout window and the forecast horizon

def _build_model() -> Prophet:
    return Prophet(
        yearly_seasonality = True,
        weekly_seasonality = False,
        daily_seasonality = False,
        seasonality_mode = "additive", #try "multiplicative" if seasonal swings grow with the level
        changepoint_prior_scale = 0.05, #raise (e.g. 0.1-0.5) for a more flexible trend
        interval_width = 0.80
    )


def _fit(series: pd.Series) -> Prophet:
    df = pd.DataFrame({"ds": series.index, "y": series.values})
    return _build_model().fit(df)


def _predict(model: Prophet, dates: pd.DatetimeIndex) -> pd.DataFrame:
    fc = model.predict(pd.DataFrame({"ds": dates}))[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    cols = ["yhat", "yhat_lower", "yhat_upper"]
    fc[cols] = fc[cols].clip(lower=0) 
    return fc


def run_prophet(data: pd.Series) -> dict:
    """`data`: clean monthly-start Series ending 2026-08-01."""
    #rolling holdout: always the LAST "HORIZON" months, so new PSA data shifts the window automatically
    train,test = data.iloc[:-sizeOfMonth], data.iloc[-sizeOfMonth:]

    #1. Evaluate on the holdout window
    model = _fit(train)
    fc_test = _predict(model, test.index)
    metrics = evaluate(test.values, fc_test["yhat"].values)

    #2. Retrain on everything, forecast the unknown future
    final_model = _fit(data)
    future_dates = pd.date_range(data.index[-1] + pd.offsets.MonthBegin(1), periods = sizeOfMonth, freq = "MS")
    fc_future = _predict(final_model, future_dates)

    return{
        "model": "prophet",
        "metrics": metrics,
        "test_predictions": to_records(
            fc_test["ds"], fc_test["yhat"].values, fc_test["yhat_lower"].values, fc_test["yhat_upper"].values
        ),
        "future_forecast": to_records(
            fc_future["ds"], fc_future["yhat"].values, fc_future["yhat_lower"].values, fc_future["yhat_upper"].values
        ),
    }


if __name__ == "__main__":
     # from pipeline import load_sector_series      # <- your cleaning code
    # data = load_sector_series("household")
    # import json; print(json.dumps(run_prophet(data), indent=2))
    pass
