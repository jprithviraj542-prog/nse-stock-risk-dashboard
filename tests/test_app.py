"""Opens every page of the dashboard with the real database."""

import sys
import types
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from riskdash import data
from riskdash.config import DB_PATH, STOCKS, TEST_DAYS

PAGES = ["", "stock", "compare", "portfolio", "tests", "method"]
APP = str(Path(__file__).parent.parent / "app.py")


def open_page(url_path="", period="5 years"):
    app = AppTest.from_file(APP, default_timeout=60)
    app._page_hash = calc_hash(url_path)  # AppTest has no public way to open these pages
    app.session_state["period"] = period
    return app.run()


@pytest.mark.parametrize("period", ["5 years", "3 years", "1 year"])
@pytest.mark.parametrize("page", PAGES)
def test_pages_open(page, period):
    app = open_page(page, period)
    assert not app.exception
    assert not app.error


def test_each_address_opens_its_own_page():
    assert len({open_page(page).title[0].value for page in PAGES}) == len(PAGES)


def test_portfolio_handles_odd_input():
    app = open_page("portfolio")
    app.multiselect[0].set_value(["TCS"]).run()
    assert "at least two" in app.info[0].value
    app.multiselect[0].set_value(["TCS", "INFY"]).run()
    for box in app.number_input:
        box.set_value(0)
    app.run()
    assert "Every amount is 0" in app.warning[0].value
    assert not app.exception


def test_compare_with_nothing_chosen():
    app = open_page("compare")
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert app.info


def fake_yahoo(monkeypatch, download):
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=download))
    st.cache_data.clear()


def test_latest_prices(monkeypatch):
    days = pd.to_datetime(["2026-12-24", "2026-12-28"])
    close = pd.DataFrame({f"{c}.NS": [100.0, 101.0] for c in STOCKS}, index=days)
    close["TCS.NS"] = [100.0, 95.0]
    close["INFY.NS"] = [100.0, None]  # one late stock must not break the page
    fake_yahoo(monkeypatch, lambda *a, **k: {"Close": close})
    app = open_page("latest")
    assert not app.exception
    assert [m.value for m in app.metric] == ["28 Dec 2026", "23", "1"]


def test_latest_prices_without_internet(monkeypatch):
    def fail(*args, **kwargs):
        raise ConnectionError

    fake_yahoo(monkeypatch, fail)
    app = open_page("latest")
    assert not app.exception
    assert "not reachable" in app.info[0].value


def test_database_is_complete():
    stocks, bench = data.load_prices()
    assert set(stocks) == set(STOCKS)
    assert not stocks.isna().any().any() and not bench.isna().any().any()
    assert stocks.index.equals(bench.index)
    assert stocks.pct_change().abs().max().max() < 0.4
    for name, per_stock in (("price_test", 4), ("volatility_test", 4), ("var_test", 6)):
        table = data.read_sql(f"SELECT * FROM {name}")
        assert len(table) == 25 * per_stock
        assert not table.isna().any().any()
    assert (data.read_sql("SELECT days FROM var_test")["days"] == TEST_DAYS).all()
    assert DB_PATH.stat().st_size < 10_000_000
    portfolio_days = data.read_sql("SELECT * FROM portfolio_test", parse_dates=["date"])
    assert pd.Index(portfolio_days["date"]).isin(stocks.index).all()
