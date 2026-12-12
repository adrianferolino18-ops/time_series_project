"""Database layer (stock_records table). MySQL in production, SQLite fallback for quick local runs.
MySQL:  set DATABASE_URL=mysql+pymysql://user:password@localhost/ricestock_db"""
import datetime as dt
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import Column, Date, DateTime, Float, Integer, String, UniqueConstraint, create_engine, select, func
from sqlalchemy.orm import declarative_base, sessionmaker

SECTOR_IDS = ("household", "commercial", "nfa")
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{Path(__file__).parent / 'ricestock.db'}")
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
Session = sessionmaker(engine, expire_on_commit=False)
Base = declarative_base()


class StockRecord(Base):
    __tablename__ = "stock_records"
    id = Column(Integer, primary_key=True)
    sector = Column(String(20), nullable=False)
    month = Column(Date, nullable=False)  # first day of the month
    value = Column(Float, nullable=False)  # metric tons
    source = Column(String(20), default="psa_xlsx")  # psa_xlsx | admin_form | admin_csv
    updated_at = Column(DateTime, default=dt.datetime.utcnow, onupdate=dt.datetime.utcnow)
    __table_args__ = (UniqueConstraint("sector", "month", name="uq_sector_month"),)


def init_db() -> None:
    """Create tables and, on first run, load the PSA Excel history into the database."""
    Base.metadata.create_all(engine)
    with Session() as s:
        if s.scalar(select(func.count()).select_from(StockRecord)) == 0:
            from pipeline import load_sector_series_xlsx
            for sector in SECTOR_IDS:
                for d, v in load_sector_series_xlsx(sector).items():
                    s.add(StockRecord(sector=sector, month=d.date(), value=float(v), source="psa_xlsx"))
            s.commit()


def sector_series(sector: str) -> pd.Series:
    with Session() as s:
        rows = s.execute(select(StockRecord.month, StockRecord.value)
                         .where(StockRecord.sector == sector).order_by(StockRecord.month)).all()
    if not rows:
        raise ValueError(f"No records for sector '{sector}'")
    series = pd.Series([r[1] for r in rows], index=pd.DatetimeIndex([r[0] for r in rows]))
    return series.asfreq("MS")


def last_month(sector: str) -> dt.date:
    with Session() as s:
        return s.scalar(select(func.max(StockRecord.month)).where(StockRecord.sector == sector))


def upsert_month(month: dt.date, values: dict, source: str) -> str:
    """Add the next month (or correct an existing one) for all three sectors in one transaction.
    Rejects gaps, because a missing month would silently break the monthly series."""
    month = month.replace(day=1)
    for sector in SECTOR_IDS:
        v = values[sector]
        if v is None or v < 0:
            raise ValueError(f"{sector}: stock must be a non-negative number")
        last = last_month(sector)
        nxt = (pd.Timestamp(last) + pd.offsets.MonthBegin(1)).date()
        if month > nxt:
            raise ValueError(f"{month:%Y-%m} leaves a gap. The next month to add is {nxt:%Y-%m}.")
    created = False
    with Session() as s:
        for sector in SECTOR_IDS:
            rec = s.scalar(select(StockRecord).where(StockRecord.sector == sector, StockRecord.month == month))
            if rec:
                rec.value, rec.source = float(values[sector]), source
            else:
                s.add(StockRecord(sector=sector, month=month, value=float(values[sector]), source=source))
                created = True
        s.commit()
    return "added" if created else "updated"


def recent(n: int = 12) -> list[dict]:
    with Session() as s:
        months = s.scalars(select(StockRecord.month).distinct().order_by(StockRecord.month.desc()).limit(n)).all()
        rows = s.execute(select(StockRecord).where(StockRecord.month.in_(months))).scalars().all()
    out = {}
    for r in rows:
        out.setdefault(r.month.strftime("%Y-%m"), {"month": r.month.strftime("%Y-%m"), "source": r.source})[r.sector] = round(r.value, 2)
    return sorted(out.values(), key=lambda x: x["month"], reverse=True)
