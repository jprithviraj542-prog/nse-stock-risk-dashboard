# NSE Stock Risk Dashboard

[![Tests](https://github.com/jprithviraj542-prog/nse-stock-risk-dashboard/actions/workflows/tests.yml/badge.svg)](https://github.com/jprithviraj542-prog/nse-stock-risk-dashboard/actions/workflows/tests.yml)

Measures the risk and return of 25 large NSE stocks over 5 years, and tests whether prices or risk can be forecast. Built with Python, SQL and Streamlit.

![Overview page](docs/overview.jpg)

## What I found
Data: 28 December 2021 to 28 December 2026.

- **14 of 25 stocks beat the Nifty 50**, which returned 55% with dividends. NTPC did best (+206%) and Wipro worst (-43%).
- **More risk did not give more return.** The high-risk group returned 2.9% a year on average and the market-like group 14.8%.
- **No model beat a simple price guess.** "Tomorrow's price = today's price" had a lower average error than ARIMA, exponential smoothing and random forest.
- **Risk was a little easier to forecast.** GARCH was better than the long-run average volatility on 18 of 25 stocks, but only 8 of those results were clear enough to rule out luck.
- **The lowest-risk portfolio had smaller daily moves but a deeper fall.** Its volatility was 11.1% against 12.3% for equal weights, yet its deepest fall was 25% against 14%.

## Results
**Next-day price**, last 500 trading days, all 25 stocks

| Method | Error (simple guess = 1) | Stocks with a lower error | Clearly better |
|---|---|---|---|
| Exponential smoothing | 1.0025 | 5 | 0 |
| ARIMA | 1.0040 | 4 | 0 |
| Random forest | 1.0141 | 1 | 0 |

**1-day loss limit (VaR)**, same days. A good limit is passed as often as planned.

| Method | Planned 5% | Planned 1% | Stocks that failed the test (5% / 1%) |
|---|---|---|---|
| Past returns | 5.6% | 1.4% | 0 / 1 |
| EWMA, normal curve | 4.7% | 1.6% | 1 / 6 |
| EWMA, past returns | 5.4% | 1.2% | 0 / 0 |

**Portfolios on new data**, February 2023 to December 2026, with a 0.1% trading cost

| Portfolio | Return a year | Volatility | Deepest fall | Sharpe |
|---|---|---|---|---|
| Equal weights | 12.9% | 12.3% | -14.0% | 0.54 |
| Lowest risk | 10.2% | 11.1% | -25.3% | 0.37 |
| Nifty 50 | 10.8% | 12.8% | -15.8% | 0.37 |

## Pages
| Page | What it shows |
|---|---|
| Overview | Risk and return of every stock, KMeans risk groups, return in each year |
| One stock | Price, averages, falls and expected daily move |
| Compare | Up to 3 stocks against the Nifty 50, and how closely all stocks move together |
| Portfolio | Risk of your own mix, and which stock the risk comes from |
| Forecast tests | The results above, also for each stock |
| Latest prices | Newest prices from Yahoo Finance |
| Method and limits | How the numbers are made and what they cannot show |

![Portfolio page](docs/portfolio.jpg)

## How the tests stay fair
- **No looking ahead.** Each forecast uses only earlier days, and models are refitted every 21 days. Automated tests change future prices and check that earlier forecasts stay the same.
- **Always a simple baseline.** A model has to beat the simplest guess, and a Diebold-Mariano test checks that the gain is more than luck.
- **Like compared with like.** Stock prices include dividends, so the Nifty 50 return comes from an index fund that reinvests them.
- **Bad data is removed.** Yahoo repeated old prices with no trading on two dates (18 March 2025 and 15 January 2026). Both are dropped.

## Run it
Needs Python 3.12.
```
pip install -r requirements.txt
streamlit run app.py
```
The prices are included in `stocks.db`. `python build_data.py` downloads new ones and repeats all tests, which takes about 5 minutes. The numbers in this README will then differ from the dashboard.

Run the automated tests:
```
pip install -r requirements-dev.txt
pytest
```

## Files
| File | Purpose |
|---|---|
| `app.py` | The dashboard pages |
| `build_data.py` | Refreshes the database |
| `riskdash/data.py` | Download, cleaning and SQL |
| `riskdash/metrics.py` | Risk measures and KMeans groups |
| `riskdash/forecast.py` | Price, volatility and VaR tests |
| `riskdash/portfolio.py` | Portfolio risk and backtest |
| `riskdash/charts.py` | Charts |

## Limits
- These 25 companies are large today. Companies that shrank or failed are missing, so returns look better than a random choice in the past would have been.
- Yahoo Finance is unofficial. When a company splits off a business, it can show up as a price fall (for example ITC in January 2025).
- The risk-free rate (6.5%) and trading cost (0.1%) are assumptions.
- Three risk groups were chosen because they are easy to read. More groups fit slightly better.
- Learning project, not investment advice.

I built the first version during my data science course, then rebuilt it with AI coding tools.
