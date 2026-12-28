import numpy as np
import pandas as pd
import pytest

from riskdash import portfolio


@pytest.fixture
def returns():
    rng = np.random.default_rng(6)
    index = pd.bdate_range("2023-01-02", periods=500)
    return pd.DataFrame(rng.normal(0, [0.01, 0.02, 0.03], (500, 3)), index, list("ABC"))


def test_risk_shares_add_up_to_one(returns):
    share = portfolio.risk_share(returns, pd.Series({"A": 0.2, "B": 0.3, "C": 0.5}))
    assert share.sum() == pytest.approx(1)
    assert share["C"] > 0.5


def test_lowest_risk_weights(returns):
    free = portfolio.lowest_risk_weights(returns, cap=1)
    assert free.sum() == pytest.approx(1)
    # Independent stocks: weights go with 1 / variance, here about 36 : 9 : 4.
    assert free.tolist() == pytest.approx([36 / 49, 9 / 49, 4 / 49], abs=0.06)
    capped = portfolio.lowest_risk_weights(returns, cap=0.4)
    assert capped.max() <= 0.4 + 1e-6
    with pytest.raises(ValueError):
        portfolio.lowest_risk_weights(returns, cap=0.2)


def test_backtest_costs_and_drift():
    index = pd.bdate_range("2023-01-02", periods=60)
    flat = pd.DataFrame(0.0, index, ["A", "B"])
    result = portfolio.backtest(flat, portfolio.equal_weights, lookback=10, cost=0.001)
    # Flat prices: only the first purchase costs money.
    assert result.iloc[0] == pytest.approx(-0.001)
    assert result.iloc[1:].abs().max() == pytest.approx(0)

    moving = flat.assign(A=0.01)
    result = portfolio.backtest(moving, portfolio.equal_weights, lookback=10, cost=0)
    assert result.iloc[0] == pytest.approx(0.005)
    assert result.iloc[1] == pytest.approx((1.01**2 + 1) / (1.01 + 1) - 1)  # A now weighs more


def test_backtest_uses_only_earlier_days(returns):
    changed = returns.copy()
    changed.iloc[-5:] = 0.3

    def choose(past):
        return portfolio.lowest_risk_weights(past, cap=0.6)

    before = portfolio.backtest(returns, choose)
    after = portfolio.backtest(changed, choose)
    pd.testing.assert_series_equal(before.iloc[:-5], after.iloc[:-5])
