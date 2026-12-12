"""Functional tests for the admin posting flow and the forecast API.  Run:  python -m pytest -v test_admin.py
Uses a temporary database seeded from the PSA Excel file, so it never touches ricestock.db."""
import io
import os
import tempfile

os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"
os.environ["ADMIN_TOKEN"] = "secret123"

import pytest
from fastapi.testclient import TestClient

import main

H = {"X-Admin-Token": "secret123"}
ROW = {"household": 8e5, "commercial": 9.5e5, "nfa": 2.95e5}


@pytest.fixture(scope="module")
def c():
    with TestClient(main.app) as client:
        yield client


def last_date(c):
    return c.get("/api/forecast/nfa?model=arima").json()["history"][-1]["date"]


def test_01_no_token_rejected(c):
    assert c.post("/api/admin/stock", json={"month": "2026-09", **ROW}).status_code == 401


def test_02_wrong_token_rejected(c):
    assert c.post("/api/admin/stock", headers={"X-Admin-Token": "bad"}, json={"month": "2026-09", **ROW}).status_code == 401


def test_03_gap_rejected(c):
    r = c.post("/api/admin/stock", headers=H, json={"month": "2026-11", **ROW})
    assert r.status_code == 422 and "gap" in r.json()["detail"]


def test_04_negative_rejected(c):
    r = c.post("/api/admin/stock", headers=H, json={"month": "2026-09", **{**ROW, "household": -5}})
    assert r.status_code == 422


def test_05_next_month_added_and_series_extended(c):
    assert last_date(c) == "2026-08-01"
    r = c.post("/api/admin/stock", headers=H, json={"month": "2026-09", **ROW})
    assert r.status_code == 200 and r.json()["status"] == "added"
    assert last_date(c) == "2026-09-01"


def test_06_existing_month_corrected(c):
    r = c.post("/api/admin/stock", headers=H, json={"month": "2026-09", **{**ROW, "household": 8.1e5}})
    assert r.status_code == 200 and r.json()["status"] == "updated"


def test_07_csv_applied_oldest_first(c):
    csv = b"month,household,commercial,nfa\n2026-11,790000,930000,290000\n2026-10,795000,940000,292000\n"
    r = c.post("/api/admin/upload", headers=H, files={"file": ("m.csv", io.BytesIO(csv), "text/csv")})
    assert r.status_code == 200 and [x["month"] for x in r.json()["rows"]] == ["2026-10", "2026-11"]


def test_08_bad_csv_rejected(c):
    r = c.post("/api/admin/upload", headers=H, files={"file": ("m.csv", io.BytesIO(b"month,household\n2026-12,1\n"), "text/csv")})
    assert r.status_code == 422


@pytest.mark.parametrize("model", ["arima", "prophet"])
def test_09_forecast_follows_latest_month(c, model):
    r = c.get(f"/api/forecast/household?model={model}").json()
    assert r["history"][-1]["date"] == "2026-11-01"
    assert len(r["future_forecast"]) == main.RUNNERS[model].__globals__.get("HORIZON", main.RUNNERS[model].__globals__.get("sizeOfMonth"))
    assert r["alert"]["level"] in {"normal", "watch", "critical"}


def test_10_unknown_model_and_sector(c):
    assert c.get("/api/forecast/household?model=xyz").status_code == 404
    assert c.get("/api/forecast/abc").status_code == 404


def test_11_pages_served(c):
    assert c.get("/").status_code == 200 and c.get("/admin.html").status_code == 200
