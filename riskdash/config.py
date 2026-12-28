"""Settings used by the data build, the tests and the dashboard."""

from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "stocks.db"

STOCKS = {
    "ASIANPAINT": ("Asian Paints", "Consumer"),
    "AXISBANK": ("Axis Bank", "Financials"),
    "BAJFINANCE": ("Bajaj Finance", "Financials"),
    "BHARTIARTL": ("Bharti Airtel", "Telecom"),
    "HCLTECH": ("HCLTech", "IT"),
    "HDFCBANK": ("HDFC Bank", "Financials"),
    "HINDUNILVR": ("Hindustan Unilever", "Consumer"),
    "ICICIBANK": ("ICICI Bank", "Financials"),
    "INFY": ("Infosys", "IT"),
    "ITC": ("ITC", "Consumer"),
    "KOTAKBANK": ("Kotak Mahindra Bank", "Financials"),
    "LT": ("Larsen & Toubro", "Industrials"),
    "MARUTI": ("Maruti Suzuki", "Automobiles"),
    "NESTLEIND": ("Nestle India", "Consumer"),
    "NTPC": ("NTPC", "Energy and power"),
    "ONGC": ("ONGC", "Energy and power"),
    "RELIANCE": ("Reliance Industries", "Energy and power"),
    "SBIN": ("State Bank of India", "Financials"),
    "SUNPHARMA": ("Sun Pharma", "Healthcare"),
    "TATASTEEL": ("Tata Steel", "Materials"),
    "TCS": ("TCS", "IT"),
    "TECHM": ("Tech Mahindra", "IT"),
    "TITAN": ("Titan", "Consumer"),
    "ULTRACEMCO": ("UltraTech Cement", "Materials"),
    "WIPRO": ("Wipro", "IT"),
}
NAMES = {code: name for code, (name, _) in STOCKS.items()}

NIFTY_INDEX = "^NSEI"  # price index, used for beta (dividends left out)
NIFTY_FUND = "NIFTYBEES.NS"  # index fund that reinvests dividends, used for returns

TRADING_DAYS = 252
RISK_FREE = 0.065  # assumed yearly risk-free rate
TEST_DAYS = 500  # days kept aside for testing the forecasts
REFIT_EVERY = 21  # models are refitted about once a month
TRADING_COST = 0.001  # assumed 0.1% cost on every rupee traded
