"""Loads a clean monthly rice-stock Series for one sector straight from the PSA Excel export.

Put `rice_stock_datasets_from_psa.xlsx` in this same folder (or change XLSX_PATH below).
The PSA sheet stacks three blocks in one sheet - "Rice: Household Stock", "Rice: Commercial
Stock", "Rice: NFA Stock" - each with years 2010-2026 as rows and Jan-Dec as columns. Not-yet-
reported months are marked '..' in the sheet.
"""
import pandas as pd
from pathlib import Path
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
    """Find the row whose column A contains `label_substring`, then read the year rows under
    it (column B = year, columns C-N = Jan-Dec) until the year sequence breaks - which is where
    the next sector's block starts (its years also begin back at 2010)."""
    col_a = raw[0].astype(str).str.lower()
    starts = raw.index[col_a.str.contains(label_substring, na=False)]
    if len(starts) == 0:
        raise ValueError(f"Could not find a row containing '{label_substring}' in column A")

    rows, prev_year, r = [], None, starts[0]
    first_year = int(raw.iat[starts[0], 1])
    while r < len(raw):
        year_cell = raw.iat[r, 1]
        if not _is_year(year_cell):
            break
        year = int(year_cell)
        if prev_year is not None and year != prev_year + 1:
            if year != first_year:  # not the next sector's block -> a real problem in the file
                raise ValueError(f"Year sequence broken in '{label_substring}' block: {prev_year} is followed by {year}")
            break  # year reset -> this is the start of the NEXT sector's block, stop here
        rows.append(raw.iloc[r, 1:14].tolist())  # [year, Jan, Feb, ..., Dec]
        prev_year = year
        r += 1
    return pd.DataFrame(rows, columns=["year"] + MONTHS)


def _to_monthly_series(block: pd.DataFrame) -> pd.Series:
    long = block.melt(id_vars="year", var_name="month", value_name="value")
    long["date"] = pd.to_datetime(long["year"].astype(int).astype(str) + "-" + long["month"], format="%Y-%B")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")  # turns '..' into NaN
    series = long.sort_values("date").set_index("date")["value"].asfreq("MS")
    series = series.loc[:series.last_valid_index()]  # drop trailing not-yet-reported months
    series = series.ffill()  # fill any internal gaps only
    if not series.index.is_unique:
        raise ValueError("Duplicate dates found in the cleaned series")
    if (series < 0).any():
        raise ValueError("Negative stock value found: " + str(series[series < 0].to_dict()))
    return series


def load_sector_series_xlsx(sector: str, path: str = XLSX_PATH) -> pd.Series:
    """sector: 'household' | 'commercial' | 'nfa' -> clean monthly Series, DatetimeIndex freq='MS'."""
    sector = sector.lower()
    if sector not in SECTOR_LABELS:
        raise ValueError(f"Unknown sector '{sector}'. Use one of {list(SECTOR_LABELS)}")
    raw = _load_raw(path)
    block = _extract_block(raw, SECTOR_LABELS[sector])
    return _to_monthly_series(block)


def load_sector_series(sector: str) -> pd.Series:
    """What the app and models use: the series stored in the database (stock_records)."""
    import db
    return db.sector_series(sector.lower())


if __name__ == "__main__":
    for name in SECTOR_LABELS:
        s = load_sector_series_xlsx(name)
        print(name, "->", len(s), "months,", s.index[0].date(), "to", s.index[-1].date())
        print(s.tail(3), "\n")