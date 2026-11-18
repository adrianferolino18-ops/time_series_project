"""Loads a clean monthly rice-stock Series for one sector straight from the PSA Excel export.
Put rice_stock_datasets_from_psa.xlsx in this same folder (or change XLSX_PATH below).
"""
from pathlib import Path
import pandas as pd

XLSX_PATH = Path(__file__).parent.parent / "rice_stock_datasets_from_psa.xlsx"

SECTOR_LABELS = {
    "household": "household stock",
    "commercial": "commercial stock",
    "nfa": "nfa stock",
}
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def _load_raw(path: str) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=0, header=None)


def _is_year(value) -> bool:
    try:
        return 1900 <= float(value) <= 2100 and float(value).is_integer()
    except (TypeError, ValueError):
        return False


def _extract_block(raw: pd.DataFrame, label_substring: str) -> pd.DataFrame:
    col_a = raw[0].astype(str).str.lower()
    starts = raw.index[col_a.str.contains(label_substring, na=False)]
    if len(starts) == 0:
        raise ValueError(f"Could not find a row containing '{label_substring}' in column A")

    rows, prev_year, r = [], None, starts[0]
    while r < len(raw):
        year_cell = raw.iat[r, 1]
        if not _is_year(year_cell):
            break
        year = int(year_cell)
        if prev_year is not None and year != prev_year + 1:
            break  # year reset -> next sector's block starts here, stop
        rows.append(raw.iloc[r, 1:14].tolist())
        prev_year = year
        r += 1
    return pd.DataFrame(rows, columns=["year"] + MONTHS)


def _to_monthly_series(block: pd.DataFrame) -> pd.Series:
    long = block.melt(id_vars="year", var_name="month", value_name="value")
    long["date"] = pd.to_datetime(long["year"].astype(int).astype(str) + "-" + long["month"], format="%Y-%B")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")  # turns '..' into NaN
    series = long.sort_values("date").set_index("date")["value"].asfreq("MS")
    series = series.loc[:series.last_valid_index()]  # drop trailing not-yet-reported months
    series = series.ffill()  # fill internal gaps only
    return series


def load_sector_series(sector: str, path: str = XLSX_PATH) -> pd.Series:
    sector = sector.lower()
    if sector not in SECTOR_LABELS:
        raise ValueError(f"Unknown sector '{sector}'. Use one of {list(SECTOR_LABELS)}")
    raw = _load_raw(path)
    block = _extract_block(raw, SECTOR_LABELS[sector])
    return _to_monthly_series(block)