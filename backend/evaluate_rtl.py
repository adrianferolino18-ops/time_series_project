"""Objectives 6-9: rolling-origin evaluation by sector, model, policy period (pre/post-RTL) and horizon (1-4 months).

    python evaluate_rtl.py --models arima prophet        # minutes; run this first
    python evaluate_rtl.py --models arima prophet lstm   # slower; add --fast for a 1-network LSTM check

2019 is excluded: the pre-RTL series is 2010-2018 and the post-RTL series is 2020 onward, each evaluated on
its own so no model is trained across the policy change. Outputs: eval_raw.csv, eval_accuracy.csv, eval_warning.csv
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from config import POST_RTL_START, PRE_RTL_END, SECTORS
from db import init_db, sector_series
from metrics import evaluate

MAXH = 4
OUT = Path(__file__).parent  # the web app's Evaluation page reads the files from here
MIN_TRAIN = {"pre_rtl": 60, "post_rtl": 48}  # months of history before the first forecast origin


def arima_fc(train, h):
    from arima_model import _fit_forecast
    return _fit_forecast(train, h)[1]


def prophet_fc(train, h):
    from prophet_model import _fit, _predict
    idx = pd.date_range(train.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")
    return _predict(_fit(train), idx)["yhat"].values


def lstm_fc(train, h):
    from lstm import fit_and_forecast
    return fit_and_forecast(train, h)


MODELS = {"arima": arima_fc, "prophet": prophet_fc, "lstm": lstm_fc}


def run(models, step):
    rows = []
    for sector in SECTORS:
        full = sector_series(sector)
        periods = {"pre_rtl": full.loc[:PRE_RTL_END], "post_rtl": full.loc[POST_RTL_START:]}
        for period, s in periods.items():
            for t in range(MIN_TRAIN[period], len(s) - MAXH + 1, step):
                train, actual = s.iloc[:t], s.iloc[t:t + MAXH]
                for name in models:
                    pred = MODELS[name](train, MAXH)
                    for h in range(MAXH):
                        rows.append(dict(sector=sector, period=period, model=name, horizon=h + 1,
                                         origin=train.index[-1], target=actual.index[h],
                                         actual=actual.iloc[h], pred=float(pred[h])))
            print(f"done {sector} {period}", flush=True)
    return pd.DataFrame(rows)


def accuracy_table(df):
    out = []
    for (sector, period, model, h), g in df.groupby(["sector", "period", "model", "horizon"]):
        out.append(dict(sector=sector, period=period, model=model, horizon=h, n=len(g), **evaluate(g.actual, g.pred)))
    return pd.DataFrame(out)


def warning_table(df):
    """Critical = value below the sector threshold. A warning is a forecast below it; a breach is an actual below it.
    Recall = flagged breaches / all breaches. False-alarm rate = warnings with no actual breach / all warnings
    (the paper's definition). Lead time = mean horizon (months ahead) of the warnings that caught a real breach."""
    out = []
    for (sector, period, model), g in df.groupby(["sector", "period", "model"]):
        thr = SECTORS[sector]["threshold"]
        flag, breach = g.pred < thr, g.actual < thr
        tp, fp, fn = int((flag & breach).sum()), int((flag & ~breach).sum()), int((~flag & breach).sum())
        out.append(dict(sector=sector, period=period, model=model, threshold=thr, actual_breaches=int(breach.sum()),
                        warnings=int(flag.sum()), caught=tp, missed=fn, false_alarms=fp,
                        recall=tp / (tp + fn) if tp + fn else np.nan,
                        false_alarm_rate=fp / (tp + fp) if tp + fp else np.nan,
                        lead_time_months=g.loc[flag & breach, "horizon"].mean() if tp else np.nan))
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["arima", "prophet"], choices=list(MODELS))
    ap.add_argument("--step", type=int, default=3, help="months between forecast origins (3 = non-overlapping)")
    ap.add_argument("--fast", action="store_true", help="LSTM ensemble of 1 network instead of 5")
    a = ap.parse_args()
    if a.fast:
        import lstm
        lstm.N_RUNS = 1
    warnings.filterwarnings("ignore")
    init_db()
    raw = run(a.models, a.step)
    acc, warn = accuracy_table(raw), warning_table(raw)
    raw.to_csv(OUT / "eval_raw.csv", index=False)
    acc.to_csv(OUT / "eval_accuracy.csv", index=False)
    warn.to_csv(OUT / "eval_warning.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print("\nACCURACY\n", acc.round(2).to_string(index=False))
    print("\nEARLY WARNING\n", warn.round(2).to_string(index=False))
