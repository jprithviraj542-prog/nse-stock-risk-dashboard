import numpy as np
import pandas as pd
import pytest

from riskdash import data, metrics
from riskdash.config import STOCKS


def series(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)), dtype=float)


def test_drawdown_is_measured_from_the_last_high():
    falls = metrics.drawdown(series([100, 120, 90, 110, 130, 117]))
    assert falls.tolist() == pytest.approx([0, 0, -0.25, 110 / 120 - 1, 0, -0.1])


def test_var_and_shortfall():
    returns = pd.Series(np.arange(-50, 51) / 1000)  # -5.0% to +5.0% in equal steps
    assert metrics.historical_var(returns) == pytest.approx(0.045)
    assert metrics.expected_shortfall(returns) == pytest.approx(0.0475)


def test_beta_of_a_doubled_market_is_two():
    market = pd.Series(np.random.default_rng(1).normal(0, 0.01, 300))
    assert metrics.beta(market * 2 + 0.001, market) == pytest.approx(2)


def test_summary_against_hand_calculation():
    price = series([100, 110, 99, 108.9])
    result = metrics.summarise(price, price.pct_change().dropna(), risk_free=0)
    returns = np.array([0.1, -0.1, 0.1])
    assert result["total_return"] == pytest.approx(0.089)
    assert result["volatility"] == pytest.approx(returns.std(ddof=1) * 252**0.5)
    assert result["sharpe"] == pytest.approx(returns.mean() / returns.std(ddof=1) * 252**0.5)
    assert result["sortino"] == pytest.approx(returns.mean() / (0.01 / 3) ** 0.5 * 252**0.5)
    assert result["max_drawdown"] == pytest.approx(-0.1)
    assert result["beta"] == pytest.approx(1)


def test_nifty_uses_the_fund_for_return_and_the_index_for_risk():
    index = series([100, 110, 99, 108.9])
    result = metrics.summarise_nifty(series([100, 111, 101, 113]), index)
    assert result["total_return"] == pytest.approx(0.13)
    assert result["max_drawdown"] == pytest.approx(-0.1)
    assert result["beta"] == pytest.approx(1)
    assert result["sharpe"] == pytest.approx(result["excess"] / result["volatility"])


def test_groups_get_the_right_names():
    volatility = np.repeat([0.15, 0.25, 0.40], 4) + np.tile([0, 0.002, 0.004, 0.006], 3)
    table = pd.DataFrame(
        {"volatility": volatility, "max_drawdown": -volatility, "beta": volatility * 4}
    )
    assert metrics.risk_groups(table).tolist() == [g for g in metrics.GROUPS for _ in range(4)]


def raw_prices(days=30):
    columns = [*STOCKS, "NIFTY_INDEX", "NIFTY_FUND"]
    index = pd.bdate_range("2024-01-01", periods=days)
    steps = np.random.default_rng(2).normal(0, 0.01, (days, len(columns)))
    close = pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), index, columns)
    return close, pd.DataFrame(1000, index, columns)


def test_clean_removes_days_without_trading_and_fills_one_gap():
    close, volume = raw_prices()
    volume.iloc[10] = 0
    close.iloc[20, 3] = np.nan
    cleaned, dropped = data.clean(close, volume)
    assert dropped == [str(close.index[10].date())]
    assert len(cleaned) == 29
    assert cleaned.loc[close.index[20]].iloc[3] == close.iloc[19, 3]


def test_clean_refuses_a_missing_stock_and_a_missed_split():
    close, volume = raw_prices()
    with pytest.raises(ValueError, match="TCS"):
        data.clean(close.assign(TCS=np.nan), volume)
    close.loc[close.index[15] :, "INFY"] /= 2
    with pytest.raises(ValueError, match="INFY"):
        data.clean(close, volume)


def test_yearly_returns_sql(tmp_path):
    close, volume = raw_prices(600)
    path = tmp_path / "test.db"
    data.save_prices(data.clean(close, volume)[0], path)
    stocks, bench = data.load_prices(path)
    assert stocks.shape == (600, 25)
    assert set(bench) == {"NIFTY_INDEX", "NIFTY_FUND"}
    expected = stocks.groupby(stocks.index.year).last().pct_change().dropna().T
    np.testing.assert_allclose(data.yearly_returns(path).loc[expected.index], expected)
