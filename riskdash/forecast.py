"""Walk-forward tests: every forecast uses only data from before that day."""

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

from .config import REFIT_EVERY, TEST_DAYS

LAGS = 5


def blocks(n, test_days=TEST_DAYS, step=REFIT_EVERY):
    """(start, end) positions. A model is fitted on [0:start] and tested on [start:end]."""
    return [(s, min(s + step, n)) for s in range(n - test_days, n, step)]


# ---------------------------------------------------------------- price
def price_forecasts(price, test_days=TEST_DAYS):
    """Next-day price forecasts from four methods, for the last `test_days` days."""
    values = price.to_numpy(dtype=float)
    n = len(values)
    returns = np.diff(values) / values[:-1]  # returns[i] is the move from day i to i + 1
    out = {name: [] for name in ("Naive", "ARIMA", "Exp. smoothing", "Random forest")}

    # Row j holds the 5 returns known before returns[j + LAGS] happens.
    features = np.lib.stride_tricks.sliding_window_view(returns, LAGS)[:-1]
    targets = returns[LAGS:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for start, end in blocks(n, test_days):
            train, seen = values[:start], values[:end]
            out["Naive"].extend(values[start - 1 : end - 1])

            # Settings are learned on the training days; each prediction is one day ahead.
            arima = ARIMA(train, order=(5, 1, 0)).fit()
            out["ARIMA"].extend(arima.apply(seen).predict(start, end - 1))

            ets = ETSModel(train, trend="add").fit(disp=False)
            smooth = ETSModel(seen, trend="add").smooth(ets.params)
            out["Exp. smoothing"].extend(np.asarray(smooth.fittedvalues)[start:end])

            forest = RandomForestRegressor(100, min_samples_leaf=20, random_state=42)
            first, last = start - 1 - LAGS, end - 1 - LAGS
            forest.fit(features[:first], targets[:first])
            move = forest.predict(features[first:last])
            out["Random forest"].extend(values[start - 1 : end - 1] * (1 + move))

    return pd.DataFrame(out, index=price.index[-test_days:])


def better_than(loss, base_loss):
    """One-sided Diebold-Mariano test for one-day forecasts.

    A small p-value means the model's loss is lower than the baseline's by more
    than luck would explain.
    """
    diff = np.asarray(loss) - np.asarray(base_loss)
    if np.allclose(diff, 0):
        return 1.0
    t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
    return float(stats.t.cdf(t, len(diff) - 1))


def score_prices(price, forecasts):
    actual = price.loc[forecasts.index]
    errors = forecasts.sub(actual, axis=0)
    base = np.sqrt((errors["Naive"] ** 2).mean())
    rows = []
    for name, error in errors.items():
        rmse = np.sqrt((error**2).mean())
        rows.append(
            {
                "model": name,
                "mae": error.abs().mean(),
                "rmse": rmse,
                "rmse_vs_naive": rmse / base,
                "p_value": better_than(error**2, errors["Naive"] ** 2),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------- volatility
def garch_path(returns, omega, alpha, beta, start_variance):
    """Next-day variance after each return, from the GARCH(1,1) formula."""
    path = np.empty(len(returns))
    variance = start_variance
    for i, r in enumerate(returns):
        variance = omega + alpha * r**2 + beta * variance
        path[i] = variance
    return path


def volatility_forecasts(returns, test_days=TEST_DAYS):
    """Next-day volatility (in %) from four methods, for the last `test_days` days."""
    from arch import arch_model

    r = returns * 100
    squared = r**2
    out = pd.DataFrame(index=r.index)
    # shift(1) moves each estimate to the next day, so no day sees its own return.
    out["Long average"] = np.sqrt(squared.expanding(250).mean().shift(1))
    out["Last 21 days"] = np.sqrt(squared.rolling(21).mean().shift(1))
    out["EWMA"] = np.sqrt(squared.ewm(alpha=0.06, adjust=False).mean().shift(1))

    values = r.to_numpy()
    garch = np.full(len(values), np.nan)
    for start, end in blocks(len(values), test_days):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = arch_model(values[:start], mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(
                disp="off"
            )
        p = fit.params
        path = garch_path(
            values[: end - 1], p["omega"], p["alpha[1]"], p["beta[1]"], values[:start].var()
        )
        garch[start:end] = path[start - 1 : end - 1]
    out["GARCH"] = np.sqrt(garch)
    return out.iloc[-test_days:]


def qlike(returns, volatility):
    """Standard error measure for volatility forecasts. Lower is better."""
    return np.log(volatility**2) + (returns * 100) ** 2 / volatility**2


def score_volatility(returns, forecasts):
    actual = returns.loc[forecasts.index]
    losses = forecasts.apply(lambda column: qlike(actual, column))
    base = losses["Long average"]
    return pd.DataFrame(
        [
            {
                "model": name,
                "qlike": losses[name].mean(),
                "gain": base.mean() - losses[name].mean(),
                "p_value": better_than(losses[name], base),
            }
            for name in losses
        ]
    )


# ------------------------------------------------------------------ VaR
def var_forecasts(returns, volatility, level=0.95, window=250):
    """Next-day VaR (positive fractions). `volatility` comes from volatility_forecasts."""
    simple = -returns.rolling(window).quantile(1 - level).shift(1)
    # Scale past returns by their own volatility, then use today's volatility.
    ewma = np.sqrt((returns**2).ewm(alpha=0.06, adjust=False).mean().shift(1))
    scaled = returns / ewma
    filtered = -scaled.rolling(window).quantile(1 - level).shift(1) * ewma
    normal = -stats.norm.ppf(1 - level) * volatility["EWMA"] / 100
    out = pd.DataFrame(
        {"Past returns": simple, "EWMA, normal curve": normal, "EWMA, past returns": filtered}
    )
    return out.loc[volatility.index]


def kupiec(breaches, days, level=0.95):
    """p-value for 'the number of VaR breaches is right'. Below 0.05 means it is not."""
    expected = 1 - level
    rate = breaches / days

    def log_likelihood(p):
        return stats.binom.logpmf(breaches, days, p)

    return float(stats.chi2.sf(-2 * (log_likelihood(expected) - log_likelihood(rate)), 1))


def score_var(returns, forecasts, level=0.95):
    actual = returns.loc[forecasts.index]
    rows = []
    for name, var in forecasts.items():
        breaches = int((actual < -var).sum())
        days = len(actual)
        rows.append(
            {
                "model": name,
                "level": level,
                "days": days,
                "breaches": breaches,
                "p_value": kupiec(breaches, days, level),
            }
        )
    return pd.DataFrame(rows)
