import numpy as np
import pandas as pd
import pytest

from riskdash import forecast


def prices_from(returns):
    index = pd.bdate_range("2022-01-03", periods=len(returns) + 1)
    return pd.Series(100 * np.cumprod(np.r_[1, 1 + np.asarray(returns)]), index=index)


@pytest.fixture(scope="module")
def trending():
    """Returns that follow the previous day, so a correct model must beat the naive guess."""
    rng = np.random.default_rng(3)
    returns = np.zeros(600)
    for i in range(1, 600):
        returns[i] = 0.6 * returns[i - 1] + rng.normal(0, 0.005)
    return prices_from(returns)


@pytest.fixture(scope="module")
def changing_risk():
    """GARCH returns: calm and wild periods."""
    rng = np.random.default_rng(4)
    returns, variance = np.zeros(1500), 1.0
    for i in range(1500):
        returns[i] = rng.normal(0, variance**0.5) / 100
        variance = 0.05 + 0.12 * (returns[i] * 100) ** 2 + 0.83 * variance
    return pd.Series(returns, pd.bdate_range("2019-01-01", periods=1500))


def test_blocks_cover_every_test_day_once():
    days = [d for s, e in forecast.blocks(1000, 500, 21) for d in range(s, e)]
    assert days == list(range(500, 1000))


def test_price_models(trending):
    result = forecast.price_forecasts(trending, test_days=126)
    pd.testing.assert_series_equal(
        result["Naive"], trending.shift(1).iloc[-126:], check_names=False, check_freq=False
    )
    scores = forecast.score_prices(trending, result).set_index("model")
    # A forecast that is one day out of line would lose this advantage.
    assert scores.loc["ARIMA", "rmse_vs_naive"] < 0.9
    assert scores.loc["Random forest", "rmse_vs_naive"] < 0.95
    assert scores.loc["ARIMA", "p_value"] < 0.05


def test_price_forecasts_do_not_see_the_future(trending):
    changed = trending.copy()
    changed.iloc[-10:] *= 1.3
    before = forecast.price_forecasts(trending, test_days=30)
    after = forecast.price_forecasts(changed, test_days=30)
    # The first changed price is only known after its own forecast was made.
    pd.testing.assert_frame_equal(before.iloc[:21], after.iloc[:21])
    assert not np.allclose(before.iloc[21:], after.iloc[21:])


def test_garch_formula_matches_the_arch_package(changing_risk):
    from arch import arch_model

    r = changing_risk * 100
    fit = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1).fit(disp="off")
    p = fit.params
    path = forecast.garch_path(r.to_numpy(), p["omega"], p["alpha[1]"], p["beta[1]"], r.var())
    ours, theirs = np.sqrt(path[200:-1]), fit.conditional_volatility.to_numpy()[201:]
    np.testing.assert_allclose(ours, theirs, rtol=1e-6)


def test_risk_forecasts(changing_risk):
    volatility = forecast.volatility_forecasts(changing_risk)
    scores = forecast.score_volatility(changing_risk, volatility).set_index("model")
    assert scores.loc["GARCH", "gain"] > 0
    assert scores.loc["GARCH", "p_value"] < 0.05

    var = forecast.var_forecasts(changing_risk, volatility)
    rate = forecast.score_var(changing_risk, var).set_index("model")
    assert 0.03 < rate.loc["EWMA, past returns", "breaches"] / 500 < 0.07


def test_risk_forecasts_do_not_see_the_future(changing_risk):
    changed = changing_risk.copy()
    changed.iloc[-10:] = 0.2
    results = []
    for returns in (changing_risk, changed):
        volatility = forecast.volatility_forecasts(returns, test_days=42)
        results.append(volatility.join(forecast.var_forecasts(returns, volatility)))
    before, after = results
    pd.testing.assert_frame_equal(before.iloc[:33], after.iloc[:33])
    assert not np.allclose(before.iloc[33:], after.iloc[33:])


def test_kupiec():
    assert forecast.kupiec(25, 500) == pytest.approx(1)
    # LR = -2 ln[(0.95^460 * 0.05^40) / (0.92^460 * 0.08^40)] = 8.08 by hand
    ratio = 460 * np.log(0.95 / 0.92) + 40 * np.log(0.05 / 0.08)
    from scipy.stats import chi2

    assert forecast.kupiec(40, 500) == pytest.approx(chi2.sf(-2 * ratio, 1))
    assert forecast.kupiec(0, 500) < 0.001


def test_better_than():
    rng = np.random.default_rng(5)
    loss = rng.normal(1, 0.1, 500)
    assert forecast.better_than(loss - 0.05 + rng.normal(0, 0.1, 500), loss) < 0.01
    assert forecast.better_than(loss + 0.05 + rng.normal(0, 0.1, 500), loss) > 0.99
    assert forecast.better_than(loss, loss) == 1
