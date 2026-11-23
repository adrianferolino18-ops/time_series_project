"""Task 2 - LSTM (TensorFlow/Keras): holdout evaluation (May-Aug 2026) + true forecast (Sep-Dec 2026).

Design choices that matter for a thesis:
* The scaler is fit on the TRAINING data only (no leakage from the test window).
* Multi-step forecasts are RECURSIVE: each predicted month is fed back as input. The model never
  sees the actual May-Aug values, so the comparison with ARIMA/Prophet is fair.
* Small dataset (~190 months) -> small network + early stopping + an ensemble of N_RUNS seeds,
  averaged, so results are not a lucky/unlucky single initialisation.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import random

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from keras import callbacks, layers, models

from metrics import evaluate, to_records

HORIZON = 4        # size of both the holdout window and the forecast horizon
N_STEPS = 12       # look-back window: 12 months captures the annual cycle
N_RUNS = 5         # ensemble size
EPOCHS = 300       # upper bound; early stopping decides
BATCH_SIZE = 16
BASE_SEED = 42


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def make_windows(values: np.ndarray, n_steps: int):
    """values: (T,) scaled array -> X (samples, n_steps, 1), y (samples,)"""
    X, y = [], []
    for i in range(len(values) - n_steps):
        X.append(values[i:i + n_steps])
        y.append(values[i + n_steps])
    return np.asarray(X, dtype="float32")[..., None], np.asarray(y, dtype="float32")


def build_model(n_steps: int) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(n_steps, 1)),
        layers.LSTM(32),
        layers.Dropout(0.1),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return model


def _train_one(scaled: np.ndarray, seed: int) -> tf.keras.Model:
    _set_seed(seed)
    X, y = make_windows(scaled, N_STEPS)
    model = build_model(N_STEPS)
    stop = callbacks.EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True)
    # validation_split takes the LAST 15% of windows (chronological), not a random sample
    model.fit(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.15,
              shuffle=True, callbacks=[stop], verbose=0)
    return model


def _recursive_forecast(ensemble, scaled: np.ndarray, horizon: int) -> np.ndarray:
    window = list(scaled[-N_STEPS:])
    out = []
    for _ in range(horizon):
        x = np.asarray(window[-N_STEPS:], dtype="float32").reshape(1, N_STEPS, 1)
        pred = float(np.mean([m(x, training=False).numpy()[0, 0] for m in ensemble]))
        out.append(pred)
        window.append(pred)  # feed prediction back in
    return np.asarray(out)


def fit_and_forecast(series: pd.Series, horizon: int = HORIZON) -> np.ndarray:
    """Fit scaler + ensemble on `series` only, return `horizon` future values (original units)."""
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.values.reshape(-1, 1)).ravel()
    ensemble = [_train_one(scaled, BASE_SEED + k) for k in range(N_RUNS)]
    scaled_fc = _recursive_forecast(ensemble, scaled, horizon)
    fc = scaler.inverse_transform(scaled_fc.reshape(-1, 1)).ravel()
    tf.keras.backend.clear_session()
    return np.clip(fc, 0, None)  # stock cannot be negative


def run_lstm(data: pd.Series) -> dict:
    """`data`: clean monthly-start Series ending 2026-08-01."""
    # Rolling holdout: always the LAST `HORIZON` months, so new PSA data shifts the window automatically
    train, test = data.iloc[:-HORIZON], data.iloc[-HORIZON:]

    # 1) Evaluate on the holdout window (scaler + weights see only `train`)
    test_pred = fit_and_forecast(train, HORIZON)
    metrics = evaluate(test.values, test_pred)

    # 2) Retrain on everything, forecast the unknown future
    future_dates = pd.date_range(data.index[-1] + pd.offsets.MonthBegin(1), periods=HORIZON, freq="MS")
    future_pred = fit_and_forecast(data, HORIZON)

    return {
        "model": "lstm",
        "metrics": metrics,
        "test_predictions": to_records(test.index, test_pred),   # LSTM gives point forecasts (no interval)
        "future_forecast": to_records(future_dates, future_pred),
    }


if __name__ == "__main__":
    # from pipeline import load_sector_series
    # data = load_sector_series("household")
    # import json; print(json.dumps(run_lstm(data), indent=2))
    pass