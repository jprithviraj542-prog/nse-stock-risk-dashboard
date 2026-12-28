# NSE Stock Risk Dashboard

Risk analysis of 25 large NSE stocks over 5 years, with a Streamlit dashboard.

![Next-day forecasts compared with actual prices](forecast_chart.png)

## What it does
Downloads 5 years of daily prices, measures risk and return, groups the stocks into 3 risk profiles, compares them with the Nifty 50, and tests whether forecasting models beat a simple guess.

## Key findings
Data: 1 November 2021 to 29 October 2026.
- **17 of 25 stocks beat the Nifty 50**, which returned 27.9%.
- **Best return:** Bharti Airtel, +186.8%. **Weakest:** Wipro, -36.5%.
- **The high-risk group had the deepest falls:** 43.6% on average from a previous peak. It contains all five IT stocks (TCS, Infosys, Wipro, HCLTech, Tech Mahindra) plus Bajaj Finance, ONGC and Tata Steel.
- **No model clearly beat the naive guess** "tomorrow's price = today's price".

| Model (ICICI Bank, last 60 trading days) | MAE (Rs) | RMSE (Rs) |
|---|---|---|
| Naive | 12.11 | 15.41 |
| ARIMA | 12.21 | 15.41 |
| Exponential Smoothing | 12.14 | 15.42 |
| Random Forest | 13.42 | 16.44 |

![Risk groups](clusters.png)

## Files
| File | Purpose |
|---|---|
| `step2.py` | Downloads prices into SQLite (`stocks.db`) |
| `step3.py`, `step3b.py` | Daily returns and the growth chart |
| `step4.py` | Return, volatility and maximum drawdown |
| `step5.py` | KMeans risk groups |
| `step6a.py`, `step6b.py` | Forecast models compared with the naive guess |
| `step7.py` | Comparison with the Nifty 50 and Sharpe ratio |
| `app.py` | Streamlit dashboard |

`step1.py` is only a small download test.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
`stocks.db` is included, so the dashboard works straight away. To refresh the data, run `step2.py`, `step4.py`, `step6b.py` and `step7.py` in that order.

## Limitations
- The 25 stocks are today's large companies, so their past returns look better than a random choice would.
- Forecasts were tested on one stock only, over 60 days.
- The Nifty 50 figure is the price index, without dividends, while the stock prices are adjusted for dividends. This favours the stocks.
- The Sharpe ratio assumes a 6.5% risk-free rate.
- Yahoo Finance data is unofficial and may be delayed.
- Educational project, not investment advice.

## Tech stack
Python, pandas, SQLite, scikit-learn, statsmodels, yfinance, Streamlit
