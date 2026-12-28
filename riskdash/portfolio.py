"""Portfolio risk and a fair test of a low-risk portfolio."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .config import TRADING_COST, TRADING_DAYS


def growth(returns, weights):
    """Value of 1 rupee, with the weights reset to the target every day."""
    return (1 + returns[weights.index] @ weights).cumprod()


def risk_share(returns, weights):
    """Part of the portfolio's risk that comes from each stock. Adds up to 1."""
    cov = returns[weights.index].cov()
    return weights * (cov @ weights) / (weights @ cov @ weights)


def volatility(returns, weights):
    cov = returns[weights.index].cov() * TRADING_DAYS
    return float(np.sqrt(weights @ cov @ weights))


def lowest_risk_weights(returns, cap=0.15):
    """Long-only weights with the lowest estimated risk, at most `cap` per stock."""
    n = returns.shape[1]
    if cap * n < 1:
        raise ValueError("The cap is too small for this number of stocks")
    # Ledoit-Wolf gives a steadier covariance than the plain sample estimate.
    cov = LedoitWolf().fit(returns).covariance_ * TRADING_DAYS
    result = minimize(
        lambda w: w @ cov @ w,
        np.full(n, 1 / n),
        jac=lambda w: 2 * cov @ w,
        bounds=[(0, cap)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-10, "maxiter": 300},
    )
    if not result.success:
        raise RuntimeError(f"Portfolio weights could not be found: {result.message}")
    weights = np.clip(result.x, 0, None)
    return pd.Series(weights / weights.sum(), index=returns.columns)


def backtest(returns, choose, lookback=252, cost=TRADING_COST):
    """Monthly rebalancing. Each month's weights use earlier days only."""
    months = returns.index.to_period("M")
    starts = [i for i in range(lookback, len(returns)) if months[i] != months[i - 1]]
    held = pd.Series(0.0, index=returns.columns)
    daily = []
    for start, end in zip(starts, starts[1:] + [len(returns)], strict=True):
        target = choose(returns.iloc[start - lookback : start])
        fee = (target - held).abs().sum() * cost
        held = target
        for i in range(start, end):
            day = returns.iloc[i]
            total = held @ day
            daily.append((returns.index[i], (1 + total) * (1 - fee) - 1))
            held = held * (1 + day) / (1 + total)  # weights drift until the next month
            fee = 0.0
    return pd.Series(dict(daily))


def equal_weights(returns):
    return pd.Series(1 / returns.shape[1], index=returns.columns)
