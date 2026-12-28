"""Risk and return measures. Results are fractions: 0.12 means 12%."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import RISK_FREE, TRADING_DAYS

RISK_COLUMNS = ["volatility", "max_drawdown", "beta"]
GROUPS = ["Defensive", "Market-like", "High risk"]


def drawdown(prices):
    """How far each price is below its highest value so far."""
    return prices / prices.cummax() - 1


def historical_var(returns, level=0.95):
    """Loss that was exceeded on only (1 - level) of days, as a positive number."""
    return -returns.quantile(1 - level)


def expected_shortfall(returns, level=0.95):
    """Average loss on the days that were at least as bad as the VaR."""
    return -returns[returns <= returns.quantile(1 - level)].mean()


def beta(returns, market):
    """Average move of the stock when the market moves by 1."""
    both = pd.DataFrame({"stock": returns, "market": market.reindex(returns.index)}).dropna()
    return both["stock"].cov(both["market"]) / both["market"].var()


def summarise(price, market_returns, risk_free=RISK_FREE):
    """All measures for one price series."""
    returns = price.pct_change().dropna()
    years = (price.index[-1] - price.index[0]).days / 365.25
    excess = returns - risk_free / TRADING_DAYS
    downside = np.sqrt((excess.clip(upper=0) ** 2).mean())
    growth = price.iloc[-1] / price.iloc[0]
    return {
        "total_return": growth - 1,
        "yearly_return": growth ** (1 / years) - 1,
        "volatility": returns.std() * np.sqrt(TRADING_DAYS),
        "excess": excess.mean() * TRADING_DAYS,
        "sharpe": excess.mean() / returns.std() * np.sqrt(TRADING_DAYS),
        "sortino": excess.mean() / downside * np.sqrt(TRADING_DAYS),
        "max_drawdown": drawdown(price).min(),
        "beta": beta(returns, market_returns),
        "var_95": historical_var(returns),
        "shortfall_95": expected_shortfall(returns),
    }


def summary_table(prices, market_index):
    market = market_index.pct_change().dropna()
    return pd.DataFrame({c: summarise(prices[c], market) for c in prices}).T


def summarise_nifty(fund, index):
    """Return from the fund (it includes dividends), risk from the index itself.

    The fund's own closing price is noisy on some days.
    """
    market = index.pct_change().dropna()
    result, risk = summarise(fund, market), summarise(index, market)
    result |= {
        k: v for k, v in risk.items() if k not in ("total_return", "yearly_return", "excess")
    }
    result["sharpe"] = result["excess"] / risk["volatility"]
    del result["sortino"]  # not used for Nifty, and it would mix the two sources
    return result


def risk_groups(table):
    """Split the stocks into 3 groups with KMeans, using risk measures only.

    Return is left out on purpose: a stock is not safer because it went up.
    The group with the highest volatility is "High risk". Of the other two, the one
    with the lower beta is "Defensive", which means it follows the market less.
    """
    scaled = StandardScaler().fit_transform(table[RISK_COLUMNS])
    labels = KMeans(n_clusters=3, n_init=20, random_state=42).fit_predict(scaled)
    average = table.groupby(labels)[["volatility", "beta"]].mean()
    high = average["volatility"].idxmax()
    defensive, market = average.drop(high)["beta"].sort_values().index
    names = dict(zip([defensive, market, high], GROUPS, strict=True))
    return pd.Series(labels, index=table.index).map(names)


def group_quality(table, choices=range(2, 7)):
    """Silhouette score for different numbers of groups (closer to 1 is clearer)."""
    scaled = StandardScaler().fit_transform(table[RISK_COLUMNS])
    return {
        k: silhouette_score(scaled, KMeans(k, n_init=20, random_state=42).fit_predict(scaled))
        for k in choices
    }
