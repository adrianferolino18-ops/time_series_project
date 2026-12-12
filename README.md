# Philippine Rice Stock Forecasting and Early Warning

A research prototype that forecasts monthly rice stock for the Household, Commercial, and NFA sectors
with three models (LSTM, ARIMA, Prophet), compares each forecast with a critical buffer level, and shows
the result on a web dashboard. An admin page lets you post the latest month without editing any code.

## What you need

- Python 3.10 or newer (tested with 3.12)
- Internet access when you open the dashboard, because the chart library (ApexCharts) loads from a CDN
- MySQL 8 is optional. Without it, the app uses a local SQLite file and works the same way

## Project layout

```
time_series_project/
  rice_stock_datasets_from_psa.xlsx   PSA history, used once to fill an empty database
  README.md
  backend/
    main.py              FastAPI app: forecast API, admin endpoints, serves the pages
    config.py            Thresholds, Watch margin, RTL period dates
    db.py                Database layer (stock_records table)
    pipeline.py          Reads the Excel file and the database
    lstm.py              LSTM model
    arima_model.py       ARIMA model
    prophet_model.py     Prophet model
    metrics.py           RMSE, MAE, MAPE
    evaluate_rtl.py      Pre/post-RTL, horizon, and early-warning evaluation
    evaluation_view.py   Reads the evaluation CSV files for the Evaluation page
    test_admin.py        Automated functional tests
    requirements.txt
    static/
      index.html         Dashboard
      admin.html         Admin page
      evaluation.html    Evaluation page (pre/post-RTL, horizons, early warning)
      index.css
```

## 1. Install

Open a terminal in the `backend` folder.

Windows (Command Prompt):

```
cd time_series_project\backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Windows (PowerShell): activate with `.venv\Scripts\Activate.ps1` instead.
macOS and Linux: `source .venv/bin/activate`.

TensorFlow and Prophet are large, so the install can take several minutes.

## 2. Configure (optional but recommended)

Set these before starting the app. They last only for that terminal window.

| Setting | Purpose | Default |
|---|---|---|
| `ADMIN_TOKEN` | Password for the admin page | `change-me` (change it) |
| `DATABASE_URL` | Which database to use | SQLite file `backend/ricestock.db` |

Command Prompt:

```
set ADMIN_TOKEN=yourpassword
```

PowerShell:

```
$env:ADMIN_TOKEN="yourpassword"
```

macOS and Linux:

```
export ADMIN_TOKEN=yourpassword
```

To use MySQL, create an empty database once, then set the URL:

```
CREATE DATABASE ricestock_db CHARACTER SET utf8mb4;
```

```
set DATABASE_URL=mysql+pymysql://user:password@localhost/ricestock_db
```

## 3. Run

Run this from inside the `backend` folder (the app looks for the `static` folder there):

```
uvicorn main:app --port 8001
```

| Page | Address |
|---|---|
| Dashboard | http://127.0.0.1:8001 |
| Admin page | http://127.0.0.1:8001/admin.html (also the **Admin** link on the dashboard) |
| Evaluation page | http://127.0.0.1:8001/evaluation.html (also the **Evaluation** link on the dashboard) |
| API documentation | http://127.0.0.1:8001/docs |

On the first start, the app creates the `stock_records` table and loads the PSA history from the Excel file.
This happens only when the table is empty.

The first request for each sector and model trains the model, so it can take a minute (LSTM is the slowest).
After that, the result is kept until a new month is posted.

## 4. Using the dashboard

- Choose a sector with the tabs (Household, Commercial, NFA) and a model with the drop-down.
- The cards show the forecast for the next 4 months with an alert level, then the latest actual stock and
  the holdout MAE, RMSE, and MAPE.
- The chart shows the actual series, the holdout prediction, the forecast, and the critical buffer line.
- Shaded bands mark the Rice Tariffication Law periods: pre-RTL (2010 to 2018), the 2019 transition year,
  and post-RTL (2020 onward). The bands are a visual guide. The models on the dashboard use the full history.
- Alert levels: **Critical** if the forecast is below the buffer level, **Watch** if it is within 10% above it,
  **Normal** otherwise.

## 5. Posting the latest month (admin)

1. Open the admin page and enter the admin token.
2. Choose the month and enter the stock in metric tons for the three sectors, then press **Save month**.
3. Or upload a CSV with this header and one row per month:

```
month,household,commercial,nfa
2026-09,812345,951234,295678
```

Rules the system enforces:

- The month must be the next one after the latest stored month. A month that skips ahead is rejected.
- Posting an existing month again corrects it.
- Values cannot be negative.

The next time you open the dashboard, the models retrain on the updated series.

## 6. Run the tests

```
python -m pytest -v test_admin.py
```

The tests use a temporary database, so they do not change your data. They check the token, the validation rules,
the CSV upload, and the forecast API.

## 7. Run the evaluation (pre/post-RTL, horizons, early warning)

The pre/post-RTL comparison, horizon results, and early-warning reliability come from this script. The **Evaluation** page of the web app shows them:

```
python evaluate_rtl.py --models arima prophet lstm
```

| Option | Meaning |
|---|---|
| `--models` | Any of `arima`, `prophet`, `lstm` (run all three together so the results match) |
| `--step N` | Months between forecast origins (default 3) |
| `--fast` | LSTM uses 1 network instead of 5, for a quick check |

ARIMA and Prophet finish in under a minute. The LSTM takes much longer.

It writes three files into the `backend` folder, wherever you run it from. Reload the Evaluation page after a run to see the new results. The files are not pushed to GitHub, so run the script again after cloning:

| File | Content |
|---|---|
| `eval_raw.csv` | Every forecast next to the actual value |
| `eval_accuracy.csv` | RMSE, MAE, and MAPE by sector, period, model, and horizon |
| `eval_warning.csv` | Breaches, warnings, recall, false-alarm rate, and lead time |

The evaluation uses the pre-RTL period (2010 to 2018) and the post-RTL period (2020 onward) separately.
The year 2019 is excluded.

## Settings you may need to change

| What | Where |
|---|---|
| Critical buffer levels per sector and the Watch margin | `backend/config.py` |
| Forecast length (currently 4 months) | `HORIZON` in `lstm.py`, `sizeOfMonth` in `arima_model.py` and `prophet_model.py`, and the subtitle in `static/index.html` |
| LSTM settings (window, units, epochs, number of networks) | top of `backend/lstm.py` |

The threshold values in `config.py` are placeholders until they are replaced with the sourced buffer levels.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named ...` | Activate the virtual environment, then run `pip install -r requirements.txt` again |
| Page not found or blank styling | Start `uvicorn` from inside the `backend` folder |
| Chart does not appear | Check the internet connection (ApexCharts loads from a CDN) |
| Admin says "Invalid admin token" | Use the same value you set for `ADMIN_TOKEN` before starting the app (default `change-me`) |
| "leaves a gap" error | Post the months in order, starting from the month after the latest one shown in the table |
| Port 8001 already in use | Use another port, for example `uvicorn main:app --port 8002` |
| MySQL connection error | Check that MySQL is running, the database exists, and the user and password in `DATABASE_URL` are correct |
| Start over with the PSA history only | Delete `backend/ricestock.db` (SQLite) or empty the `stock_records` table (MySQL). Months you posted will be lost |

## Notes

- This is a decision-support prototype for a research study. It is not deployed in any government system.
- Forecasts show projected stock and do not predict real-world outcomes.
