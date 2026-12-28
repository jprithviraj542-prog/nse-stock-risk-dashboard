import pandas as pd
import numpy as np
import sqlite3
import yfinance as yf

RF = 0.065  # assumed risk-free rate (6.5% a year), badal sakte ho

conn = sqlite3.connect("stocks.db")
df = pd.read_sql("SELECT * FROM prices", conn)
df["date"] = pd.to_datetime(df["date"])
prices = df.pivot(index="date", columns="stock", values="close")

# Same dates as the saved stock prices, so returns here match the ones from step4
nifty = yf.download("^NSEI", start=prices.index[0], end=prices.index[-1] + pd.Timedelta(days=1),
                    progress=False, auto_adjust=True)["Close"].squeeze()
if nifty.empty:
    raise SystemExit("Nifty 50 data could not be downloaded. Try again later; nothing was changed.")
nifty.index = pd.to_datetime(nifty.index)
nifty = nifty.reindex(prices.index).ffill().dropna()
prices = prices.loc[nifty.index]

years = (prices.index[-1] - prices.index[0]).days / 365.25

def stats(p):
    p = p.dropna()
    r = p.pct_change().dropna()
    total = (p.iloc[-1] / p.iloc[0] - 1) * 100
    cagr = (p.iloc[-1] / p.iloc[0]) ** (1 / years) - 1
    vol = r.std() * np.sqrt(252)
    return total, cagr * 100, vol * 100, (cagr - RF) / vol

rows = []
for name, p in list(prices.items()) + [("NIFTY50", nifty)]:
    total, cagr, vol, sharpe = stats(p)
    rows.append([name, total, cagr, vol, sharpe])

res = pd.DataFrame(rows, columns=["stock", "total_return_pct", "cagr_pct", "volatility_pct", "sharpe"]).round(2)
nifty_total = res.loc[res["stock"] == "NIFTY50", "total_return_pct"].iloc[0]
res["beat_nifty"] = np.where(res["total_return_pct"] > nifty_total, "yes", "no")

print(res.sort_values("sharpe", ascending=False).to_string(index=False))
print(f"\nNifty 50 total return: {nifty_total}%")
print(f"Stocks that beat Nifty: {(res['beat_nifty'] == 'yes').sum()} of {len(res) - 1}")

res.to_sql("benchmark", conn, if_exists="replace", index=False)