"""Refresh stocks.db: download prices, then run the slow forecast tests.

python build_data.py            download new prices and run every test
python build_data.py --offline  keep the saved prices and only run the tests
"""

import argparse
import os
import shutil

import pandas as pd
from joblib import Parallel, delayed, parallel_config

from riskdash import data, forecast, portfolio
from riskdash.config import DB_PATH, STOCKS


def test_stock(code, price):
    returns = price.pct_change().dropna()
    prices = forecast.price_forecasts(price)
    volatility = forecast.volatility_forecasts(returns)
    var = [
        forecast.score_var(returns, forecast.var_forecasts(returns, volatility, level), level)
        for level in (0.95, 0.99)
    ]
    tables = {
        "price_test": forecast.score_prices(price, prices),
        "volatility_test": forecast.score_volatility(returns, volatility),
        "var_test": pd.concat(var),
        "volatility_daily": volatility.rename_axis("date").reset_index(),
    }
    return {name: table.assign(stock=code) for name, table in tables.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="keep the saved prices")
    args = parser.parse_args()

    # Work on a copy, so a failed run never leaves a half-built database.
    temp = DB_PATH.with_suffix(".building")
    if args.offline:
        shutil.copy(DB_PATH, temp)
    else:
        temp.unlink(missing_ok=True)
        close, dropped = data.clean(*data.download())
        data.save_prices(close, temp)
        print(f"Saved {len(close)} days. Removed days without real trading: {dropped or 'none'}")

    stocks, _ = data.load_prices(temp)
    jobs = max(1, (os.cpu_count() or 2) // 2)
    # One thread per worker, or the workers slow each other down.
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs)(delayed(test_stock)(c, stocks[c]) for c in STOCKS)
    for name in results[0]:
        table = pd.concat([r[name] for r in results], ignore_index=True)
        if "date" in table:
            table["date"] = table["date"].dt.strftime("%Y-%m-%d")
        data.save_table(table, name, temp)

    returns = stocks.pct_change().dropna()
    test = pd.DataFrame(
        {
            "Equal weights": portfolio.backtest(returns, portfolio.equal_weights),
            "Lowest risk": portfolio.backtest(returns, portfolio.lowest_risk_weights),
        }
    )
    test = test.rename_axis("date").reset_index()
    test["date"] = test["date"].dt.strftime("%Y-%m-%d")
    data.save_table(test, "portfolio_test", temp)

    os.replace(temp, DB_PATH)
    print(f"Done: {DB_PATH.name} is up to date.")


if __name__ == "__main__":
    main()
