"""Download, clean, save and read the prices."""

import sqlite3

import pandas as pd

from .config import DB_PATH, NIFTY_FUND, NIFTY_INDEX, STOCKS

YEARLY_RETURNS_SQL = """
WITH year_end AS (
    SELECT stock,
           CAST(strftime('%Y', date) AS INTEGER) AS year,
           close,
           ROW_NUMBER() OVER (
               PARTITION BY stock, strftime('%Y', date) ORDER BY date DESC
           ) AS from_last
    FROM prices
),
with_previous AS (
    SELECT stock, year, close,
           LAG(close) OVER (PARTITION BY stock ORDER BY year) AS previous_close
    FROM year_end
    WHERE from_last = 1
)
SELECT stock, year, close / previous_close - 1 AS yearly_return
FROM with_previous
WHERE previous_close IS NOT NULL
ORDER BY stock, year
"""


def download(period="5y"):
    """Return (closes, volumes) from Yahoo Finance, adjusted for splits and dividends."""
    import yfinance as yf

    tickers = [f"{code}.NS" for code in STOCKS] + [NIFTY_INDEX, NIFTY_FUND]
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    names = {f"{code}.NS": code for code in STOCKS}
    names |= {NIFTY_INDEX: "NIFTY_INDEX", NIFTY_FUND: "NIFTY_FUND"}
    return raw["Close"].rename(columns=names), raw["Volume"].rename(columns=names)


def clean(close, volume):
    """Drop days that are not real, fill single gaps, and refuse bad data.

    On some days Yahoo repeats the previous close with zero volume for most
    stocks. Those rows add false 0% returns, so the whole day is removed.
    """
    stocks = list(STOCKS)
    missing = [c for c in stocks + ["NIFTY_INDEX", "NIFTY_FUND"] if close[c].isna().all()]
    if missing:
        raise ValueError(f"No prices were downloaded for: {', '.join(missing)}")

    fake = (volume[stocks].fillna(0) == 0).mean(axis=1) > 0.5
    close = close.loc[~fake].sort_index()
    close = close[~close.index.duplicated()].ffill(limit=1).dropna()

    if (close <= 0).any().any():
        raise ValueError("A price is zero or negative")
    jumps = close.pct_change().abs().max()
    if (jumps > 0.4).any():
        bad = ", ".join(jumps[jumps > 0.4].index)
        raise ValueError(f"A one-day move above 40% looks like a missed split: {bad}")
    return close, [str(day.date()) for day in fake.index[fake]]


def save_prices(close, db_path=DB_PATH):
    """Save prices in long form: one row per day and stock."""
    long = close.rename_axis(index="date", columns="stock").stack().rename("close").reset_index()
    long["date"] = long["date"].dt.strftime("%Y-%m-%d")
    bench = long["stock"].str.startswith("NIFTY_")
    save_table(long[~bench], "prices", db_path)
    save_table(long[bench], "benchmark", db_path)


def save_table(table, name, db_path=DB_PATH):
    con = sqlite3.connect(db_path)
    try:
        table.to_sql(name, con, if_exists="replace", index=False)
        con.commit()
    finally:
        con.close()


def read_sql(query, db_path=DB_PATH, **kwargs):
    # Read-only, so the dashboard can never change or create the database.
    con = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    try:
        return pd.read_sql(query, con, **kwargs)
    finally:
        con.close()


def load_prices(db_path=DB_PATH):
    """Return (stock prices, benchmark prices), one column per name."""
    tables = []
    for name in ("prices", "benchmark"):
        long = read_sql(f"SELECT * FROM {name}", db_path, parse_dates=["date"])
        tables.append(long.pivot(index="date", columns="stock", values="close"))
    return tuple(tables)


def yearly_returns(db_path=DB_PATH):
    """Return of each stock in each calendar year, calculated in SQL."""
    table = read_sql(YEARLY_RETURNS_SQL, db_path)
    return table.pivot(index="stock", columns="year", values="yearly_return")
