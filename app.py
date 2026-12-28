"""NSE Stock Risk Dashboard. Run with: streamlit run app.py"""

import numpy as np
import pandas as pd
import streamlit as st

from riskdash import charts, data, metrics, portfolio
from riskdash.config import DB_PATH, NAMES, RISK_FREE, STOCKS, TEST_DAYS

st.set_page_config(page_title="NSE Stock Risk Dashboard", page_icon=":bar_chart:", layout="wide")
THEME = charts.DARK if st.context.theme.type == "dark" else charts.LIGHT
PERCENT, NUMBER = "{:.1%}", "{:.2f}"
FORMATS = dict.fromkeys(
    ["total_return", "yearly_return", "volatility", "max_drawdown", "var_95", "shortfall_95"],
    PERCENT,
) | dict.fromkeys(["sharpe", "sortino", "beta"], NUMBER)
PERIODS = {"5 years": None, "3 years": 3, "1 year": 1}


def pct(value, digits=1):
    return f"{value:.{digits}%}"


# ------------------------------------------------------------- loading
# The file time is part of the cache key, so a refreshed database shows at once.
@st.cache_data
def load(version):
    stocks, bench = data.load_prices()
    tables = {
        name: data.read_sql(f"SELECT * FROM {name}")
        for name in ("price_test", "volatility_test", "var_test")
    }
    tables["portfolio_test"] = data.read_sql(
        "SELECT * FROM portfolio_test", parse_dates=["date"]
    ).set_index("date")
    volatility = data.read_sql("SELECT * FROM volatility_daily", parse_dates=["date"])
    return stocks, bench, tables, volatility, data.yearly_returns()


@st.cache_data
def summarise(version, years):
    stocks, bench, *_ = load(version)
    stocks, bench = cut(stocks, years), cut(bench, years)
    table = metrics.summary_table(stocks, bench["NIFTY_INDEX"])
    table["group"] = metrics.risk_groups(table)
    table.insert(0, "name", table.index.map(NAMES))
    nifty = metrics.summarise_nifty(bench["NIFTY_FUND"], bench["NIFTY_INDEX"])
    return table, nifty


def cut(frame, years):
    if years is None:
        return frame
    return frame.loc[frame.index >= frame.index[-1] - pd.DateOffset(years=years)]


@st.cache_data(ttl=900, show_spinner="Getting the latest prices...")
def latest_prices():
    """Last few daily closes for all stocks, or None when Yahoo Finance is not reachable."""
    import yfinance as yf

    try:
        raw = yf.download(
            [f"{c}.NS" for c in STOCKS], period="7d", progress=False, auto_adjust=True
        )["Close"]
    except Exception:
        return None
    raw.columns = [c.removesuffix(".NS") for c in raw.columns]
    raw = raw.dropna(how="all")
    return raw if len(raw) >= 2 else None


def styled(table, formats):
    """Format numbers by column name, so every table shows them the same way."""
    return table.style.format({c: formats[c] for c in table.columns if c in formats})


def pick_stock(label="Stock", key="stock"):
    return st.selectbox(label, list(STOCKS), format_func=lambda c: f"{NAMES[c]} ({c})", key=key)


def show(fig):
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


# --------------------------------------------------------------- pages
def overview():
    st.title("Risk and return of 25 NSE stocks")
    beat = int((TABLE["total_return"] > NIFTY["total_return"]).sum())
    best, worst = TABLE["total_return"].idxmax(), TABLE["total_return"].idxmin()
    a, b, c, d = st.columns(4)
    a.metric("Nifty 50 return", pct(NIFTY["total_return"], 0), help="With dividends reinvested")
    b.metric("Stocks that beat Nifty 50", f"{beat} of {len(TABLE)}")
    c.metric(f"Best: {NAMES[best]}", pct(TABLE.loc[best, "total_return"], 0))
    d.metric(f"Weakest: {NAMES[worst]}", pct(TABLE.loc[worst, "total_return"], 0))

    st.subheader("Did more risk give more return?")
    average = TABLE.groupby("group")["yearly_return"].mean()
    st.write(
        "Average return a year: "
        + ", ".join(f"{g.lower()} group **{pct(average[g])}**" for g in metrics.GROUPS)
        + "."
    )
    show(charts.risk_return(THEME, TABLE))
    st.caption(
        "Groups come from KMeans on volatility, deepest fall and beta. "
        "High risk has the highest volatility. Defensive has the lower beta of the other two, "
        "so it follows Nifty 50 less. Defensive stocks can still fall a lot."
    )

    st.subheader("All stocks")
    show_table(TABLE.sort_values("sharpe", ascending=False))

    st.subheader("Return in each calendar year")
    years = YEARLY.rename(index=NAMES).sort_index().rename_axis("Stock")
    years.columns = [str(y) for y in years.columns]
    last_day = STOCK_PRICES.index[-1]
    st.dataframe(years.style.format("{:+.1%}"), height=350)
    st.caption(f"{last_day.year} is counted up to {last_day:%d %B}.")


def show_table(table):
    def percent(label, text):
        return st.column_config.NumberColumn(label, help=text)

    def number(label, text):
        return st.column_config.NumberColumn(label, help=text)

    st.dataframe(
        styled(
            table[
                ["name", "group", "total_return", "yearly_return", "volatility", "max_drawdown"]
                + ["sharpe", "sortino", "beta", "var_95", "shortfall_95"]
            ],
            FORMATS,
        ),
        hide_index=True,
        height=min(38 + 35 * len(table), 420),
        column_config={
            "name": st.column_config.TextColumn("Stock", pinned=True),
            "group": "Risk group",
            "total_return": percent("Total return", "Return over the whole period"),
            "yearly_return": percent("Return a year", "Compound yearly return"),
            "volatility": percent("Volatility", "How much the price moves in a year"),
            "max_drawdown": percent("Deepest fall", "Largest fall from an earlier high"),
            "sharpe": number("Sharpe", f"Return above {RISK_FREE:.1%} per unit of volatility"),
            "sortino": number("Sortino", "Like Sharpe, but counts only downward moves as risk"),
            "beta": number("Beta", "Average move when Nifty 50 moves by 1"),
            "var_95": percent("1-day VaR", "Loss passed on only 5% of days"),
            "shortfall_95": percent("Bad-day loss", "Average loss on the worst 5% of days"),
        },
    )


def stock_page():
    st.title("One stock in detail")
    code = pick_stock()
    price, row = cut(STOCK_PRICES[code], YEARS), TABLE.loc[code]
    a, b, c, d = st.columns(4)
    a.metric(
        "Total return",
        pct(row["total_return"], 0),
        f"{(row['total_return'] - NIFTY['total_return']) * 100:+.0f} points vs Nifty 50",
    )
    b.metric("Volatility", pct(row["volatility"]), help=f"Nifty 50: {pct(NIFTY['volatility'])}")
    c.metric("Deepest fall", pct(row["max_drawdown"], 0))
    d.metric("Sharpe ratio", f"{row['sharpe']:.2f}", help=f"Nifty 50: {NIFTY['sharpe']:.2f}")
    st.write(
        f"**{NAMES[code]}** ({STOCKS[code][1]}) is in the **{row['group'].lower()}** group. "
        f"When Nifty 50 moves 1%, it moves about {row['beta']:.2f}% on average. "
        f"On 1 day in 20 it lost more than {pct(row['var_95'])}."
    )

    st.subheader("Price with 50 and 200-day averages")
    # Averages use the full history, so they do not start empty for short periods.
    full = STOCK_PRICES[code]
    frame = pd.DataFrame(
        {
            "Price": full,
            "50-day average": full.rolling(50).mean(),
            "200-day average": full.rolling(200).mean(),
        }
    )
    show(charts.lines(THEME, frame.loc[price.index], title="Rs"))

    st.subheader("Fall from the last high")
    show(charts.area_below_zero(THEME, metrics.drawdown(price).rename("Fall"), None))

    st.subheader("Expected daily move")
    daily = VOLATILITY[VOLATILITY["stock"] == code].set_index("date")[["GARCH", "Last 21 days"]]
    show(charts.lines(THEME, cut(daily, YEARS) / 100, y_format=".1%", hover=".2%", height=280))
    st.caption(
        f"Volatility forecast for each of the last {TEST_DAYS} trading days, made one day before."
    )


def compare_page():
    st.title("Compare stocks")
    codes = st.multiselect(
        "Choose up to 3 stocks",
        list(STOCKS),
        default=["BHARTIARTL", "ICICIBANK", "TCS"],
        max_selections=3,
        format_func=NAMES.get,
    )
    if codes:
        prices = cut(STOCK_PRICES[codes], YEARS).rename(columns=NAMES)
        prices["Nifty 50"] = cut(BENCH["NIFTY_FUND"], YEARS)
        st.subheader("Growth of Rs 100")
        colors = THEME["series"][: len(codes)] + [THEME["muted"]]
        show(charts.lines(THEME, prices / prices.iloc[0] * 100, colors, title="Rs"))
        show_table(TABLE.loc[codes])
    else:
        st.info("Choose at least one stock.")

    st.subheader("How closely the stocks move together")
    returns = cut(STOCK_PRICES, YEARS).pct_change().dropna()
    order = sorted(STOCKS, key=lambda c: (STOCKS[c][1], c))
    corr = returns[order].corr()
    show(charts.correlation(THEME, corr))
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
    high, low = pairs.idxmax(), pairs.idxmin()
    st.write(
        f"Closest pair: **{NAMES[high[0]]} and {NAMES[high[1]]}** ({pairs.max():.2f}). "
        f"Least related: **{NAMES[low[0]]} and {NAMES[low[1]]}** ({pairs.min():.2f}). "
        "Stocks of the same sector sit next to each other."
    )


def portfolio_page():
    st.title("Portfolio risk")
    codes = st.multiselect(
        "Stocks in the portfolio",
        list(STOCKS),
        default=["HDFCBANK", "INFY", "ITC", "NTPC", "SUNPHARMA"],
        format_func=NAMES.get,
    )
    if len(codes) < 2:
        st.info("Choose at least two stocks.")
        return
    st.caption("Set how much goes into each stock. The amounts are scaled to 100%.")
    columns = st.columns(min(len(codes), 5))
    amounts = {
        code: columns[i % len(columns)].number_input(
            NAMES[code], 0, 100, 20, 5, key=f"weight_{code}"
        )
        for i, code in enumerate(codes)
    }
    if sum(amounts.values()) == 0:
        st.warning("Every amount is 0. Give at least one stock some weight.")
        return
    weights = pd.Series(amounts, dtype=float) / sum(amounts.values())
    returns = cut(STOCK_PRICES, YEARS).pct_change().dropna()
    value = portfolio.growth(returns, weights)
    value = pd.concat([pd.Series({cut(STOCK_PRICES, YEARS).index[0]: 1.0}), value])
    result = metrics.summarise(value, cut(BENCH["NIFTY_INDEX"], YEARS).pct_change().dropna())
    average = float(weights @ TABLE.loc[codes, "volatility"])

    a, b, c, d = st.columns(4)
    a.metric(
        "Total return",
        pct(result["total_return"], 0),
        f"{(result['total_return'] - NIFTY['total_return']) * 100:+.0f} points vs Nifty 50",
    )
    b.metric("Volatility", pct(result["volatility"]), help=f"Nifty 50: {pct(NIFTY['volatility'])}")
    c.metric("Deepest fall", pct(result["max_drawdown"], 0))
    d.metric("1-day VaR (95%)", pct(result["var_95"]))
    st.write(
        f"On their own these stocks have an average volatility of {pct(average)}. "
        f"Together it is **{pct(result['volatility'])}**, "
        "because they do not all fall on the same days."
    )

    st.subheader("Growth of Rs 100")
    frame = pd.DataFrame({"Portfolio": value * 100})
    fund = cut(BENCH["NIFTY_FUND"], YEARS)
    frame["Nifty 50"] = fund / fund.iloc[0] * 100
    show(charts.lines(THEME, frame, [THEME["series"][0], THEME["muted"]], title="Rs"))

    st.subheader("Where the risk comes from")
    share = pd.DataFrame(
        {"Share of money": weights, "Share of risk": portfolio.risk_share(returns, weights)}
    ).rename(index=NAMES)
    show(charts.share_bars(THEME, share.sort_values("Share of risk", ascending=False)))
    st.caption("Weights are reset every day and trading costs are left out.")

    st.header("Does a low-risk portfolio work on new data?")
    test = TESTS["portfolio_test"]
    fund = BENCH["NIFTY_FUND"].pct_change().reindex(test.index)
    test = test.assign(**{"Nifty 50": fund})
    levels = (1 + test).cumprod()
    first = STOCK_PRICES.index[STOCK_PRICES.index < test.index[0]][-1]
    levels = pd.concat([pd.DataFrame(1.0, index=[first], columns=levels.columns), levels]) * 100
    colors = [THEME["series"][1], THEME["series"][0], THEME["muted"]]
    show(charts.lines(THEME, levels, colors, title="Rs"))
    index = BENCH["NIFTY_INDEX"].pct_change().dropna()
    rows = {name: metrics.summarise(levels[name], index) for name in levels}
    held = BENCH["NIFTY_INDEX"].loc[levels.index]
    rows["Nifty 50"] = metrics.summarise_nifty(levels["Nifty 50"], held)
    st.dataframe(
        styled(
            pd.DataFrame(rows).T[["yearly_return", "volatility", "max_drawdown", "sharpe"]], FORMATS
        ),
        column_config={
            "yearly_return": st.column_config.NumberColumn("Return a year"),
            "volatility": st.column_config.NumberColumn("Volatility"),
            "max_drawdown": st.column_config.NumberColumn("Deepest fall"),
            "sharpe": st.column_config.NumberColumn("Sharpe"),
        },
    )
    st.caption(
        "Each month the weights are chosen from the previous 252 days only, then held for the next "
        "month. A 0.1% trading cost is included. Lowest risk holds at most 15% in one stock."
    )


def forecast_page():
    st.title("Can prices or risk be forecast?")
    st.write(
        f"Every method was tested on the last {TEST_DAYS} trading days of all 25 stocks. "
        "Each forecast used only earlier days."
    )
    st.header("Tomorrow's price")
    table = TESTS["price_test"]
    model = table[table["model"] != "Naive"]
    result = model.groupby("model").agg(
        error=("rmse_vs_naive", "mean"),
        better=("rmse_vs_naive", lambda s: int((s < 1).sum())),
        clear=("p_value", lambda s: int((s < 0.05).sum())),
    )
    st.dataframe(
        styled(result.sort_values("error"), {"error": "{:.4f}"}),
        column_config={
            "model": "Method",
            "error": st.column_config.NumberColumn("Error (simple guess = 1)"),
            "better": "Stocks with a lower error",
            "clear": "Stocks where it is more than luck",
        },
    )
    st.caption(
        "The simple guess is 'tomorrow's price = today's price'. With 25 stocks, about 1 false "
        "'more than luck' result per method is expected at the 5% level."
    )

    st.header("Tomorrow's risk")
    table = TESTS["volatility_test"]
    model = table[table["model"] != "Long average"]
    result = model.groupby("model").agg(
        gain=("gain", "mean"),
        better=("gain", lambda s: int((s > 0).sum())),
        clear=("p_value", lambda s: int((s < 0.05).sum())),
    )
    st.dataframe(
        styled(result.sort_values("gain", ascending=False), {"gain": "{:+.3f}"}),
        column_config={
            "model": "Method",
            "gain": st.column_config.NumberColumn("Improvement in QLIKE"),
            "better": "Stocks where it is better",
            "clear": "Stocks where it is more than luck",
        },
    )
    st.caption(
        "Compared with using the long-run average volatility every day. QLIKE is a standard error "
        "measure for volatility. A positive number is an improvement."
    )

    st.header("Was the loss limit (VaR) right?")
    table = TESTS["var_test"]
    result = table.groupby(["level", "model"], as_index=False).agg(
        breaches=("breaches", "sum"),
        days=("days", "sum"),
        failed=("p_value", lambda s: int((s < 0.05).sum())),
    )
    result["rate"] = result["breaches"] / result["days"]
    result["expected"] = 1 - result["level"]
    st.dataframe(
        styled(
            result[["model", "expected", "rate", "failed"]], {"expected": PERCENT, "rate": PERCENT}
        ),
        hide_index=True,
        column_config={
            "model": "Method",
            "expected": st.column_config.NumberColumn("Planned bad days"),
            "rate": st.column_config.NumberColumn("Actual bad days"),
            "failed": "Stocks that failed the Kupiec test",
        },
    )
    st.caption("A good limit is passed about as often as planned. Lower is not better here.")

    st.subheader("Results for one stock")
    code = pick_stock(key="forecast_stock")
    prices = TESTS["price_test"].loc[lambda t: t["stock"] == code]
    st.dataframe(
        styled(
            prices[["model", "mae", "rmse", "p_value"]],
            {"mae": NUMBER, "rmse": NUMBER, "p_value": NUMBER},
        ),
        hide_index=True,
        column_config={
            "model": "Method",
            "mae": st.column_config.NumberColumn("Average error (Rs)"),
            "rmse": st.column_config.NumberColumn("RMSE (Rs)"),
            "p_value": st.column_config.NumberColumn("p-value vs simple guess"),
        },
    )


def latest_page():
    st.title("Latest prices")
    recent = latest_prices()
    if recent is None:
        st.info("Yahoo Finance is not reachable now. The other pages use saved prices.")
        return
    # Each stock uses its own last two prices, so one late stock does not blank the page.
    rows = []
    for code in STOCKS:
        prices = recent[code].dropna() if code in recent else []
        if len(prices) >= 2:
            change = prices.iloc[-1] / prices.iloc[-2] - 1
            rows.append((NAMES[code], prices.iloc[-1], change, prices.index[-1].date()))
    table = pd.DataFrame(rows, columns=["name", "price", "change", "day"])
    table = table.sort_values("change", ascending=False)
    a, b, c = st.columns(3)
    a.metric("Price date", f"{table['day'].max():%d %b %Y}")
    b.metric("Stocks up", int((table["change"] > 0).sum()))
    c.metric("Stocks down", int((table["change"] < 0).sum()))
    st.subheader("Change on the latest day")
    show(charts.bars(THEME, table.set_index("name")["change"]))
    st.dataframe(
        styled(table, {"price": "{:,.2f}", "change": "{:+.1%}"}),
        hide_index=True,
        column_config={
            "name": "Stock",
            "price": st.column_config.NumberColumn("Price (Rs)"),
            "change": st.column_config.NumberColumn("Change"),
            "day": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
        },
    )
    st.caption("From Yahoo Finance, checked again after 15 minutes. Prices may be delayed.")


def about_page():
    st.title("Method and limits")
    quality = metrics.group_quality(TABLE)
    scores = ", ".join(f"{k} groups {v:.2f}" for k, v in quality.items())
    st.markdown(
        f"""
- **Prices:** daily closes from Yahoo Finance, adjusted for splits and dividends,
  {STOCK_PRICES.index[0]:%d %B %Y} to {STOCK_PRICES.index[-1]:%d %B %Y}. Days on which Yahoo only
  repeated the old price are removed.
- **Nifty 50 return** comes from an index fund (NIFTYBEES) that reinvests dividends, because the
  stock prices also include dividends. Beta and risk use the index itself.
- **Risk-free rate:** {RISK_FREE:.1%} a year, an assumption.
- **Risk groups:** three groups were chosen because they are easy to read. Silhouette scores for
  this period: {scores}. A higher score means clearer groups.

**Limits**
- The 25 stocks are large companies today. Companies that shrank or failed are missing, so the
  returns look better than a random choice in the past would have been.
- When a company splits off a business, Yahoo may show it as a price fall. ITC in January 2025
  is an example.
- VaR says how often a loss is passed, not how large it can get.
- Past results do not tell what happens next.

This is a learning project and not investment advice.
"""
    )


# ---------------------------------------------------------------- start
if not DB_PATH.exists():
    st.error("stocks.db is missing. Run `python build_data.py` first.")
    st.stop()

VERSION = DB_PATH.stat().st_mtime
STOCK_PRICES, BENCH, TESTS, VOLATILITY, YEARLY = load(VERSION)

page = st.navigation(
    [
        st.Page(overview, title="Overview", icon=":material/monitoring:", default=True),
        st.Page(stock_page, title="One stock", icon=":material/show_chart:", url_path="stock"),
        st.Page(
            compare_page, title="Compare", icon=":material/compare_arrows:", url_path="compare"
        ),
        st.Page(
            portfolio_page, title="Portfolio", icon=":material/pie_chart:", url_path="portfolio"
        ),
        st.Page(forecast_page, title="Forecast tests", icon=":material/science:", url_path="tests"),
        st.Page(latest_page, title="Latest prices", icon=":material/update:", url_path="latest"),
        st.Page(about_page, title="Method and limits", icon=":material/info:", url_path="method"),
    ]
)
with st.sidebar:
    YEARS = PERIODS[st.radio("Period", list(PERIODS), key="period")]
    st.caption(f"Prices up to {STOCK_PRICES.index[-1]:%d %B %Y}. Not investment advice.")
TABLE, NIFTY = summarise(VERSION, YEARS)
page.run()
