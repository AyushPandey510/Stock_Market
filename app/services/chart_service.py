import io
import base64
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend — required for servers
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sqlalchemy.orm import Session

from app.models.orm_models import StockPrice, TechnicalIndicator

sns.set_theme(style="darkgrid")


def _to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    buf.seek(0)
    plt.close(fig)
    return base64.b64encode(buf.read()).decode("utf-8")


def _load_price_df(ticker: str, start_date: str, end_date: str, db: Session) -> pd.DataFrame:
    query = db.query(StockPrice).filter(StockPrice.ticker == ticker.upper())
    if start_date:
        query = query.filter(StockPrice.date >= start_date)
    if end_date:
        query = query.filter(StockPrice.date <= end_date)
    rows = query.order_by(StockPrice.date).all()
    return pd.DataFrame([{"date": r.date, "open": float(r.open), "high": float(r.high),
                           "low": float(r.low), "close": float(r.close), "volume": float(r.volume)} for r in rows])


def _load_indicator_df(ticker: str, start_date: str, end_date: str, db: Session) -> pd.DataFrame:
    query = db.query(TechnicalIndicator).filter(TechnicalIndicator.ticker == ticker.upper())
    if start_date:
        query = query.filter(TechnicalIndicator.date >= start_date)
    if end_date:
        query = query.filter(TechnicalIndicator.date <= end_date)
    rows = query.order_by(TechnicalIndicator.date).all()
    return pd.DataFrame([{
        "date": r.date, "sma_7": r.sma_7, "sma_21": r.sma_21,
        "rsi_14": r.rsi_14, "macd": r.macd, "macd_signal": r.macd_signal,
        "macd_hist": r.macd_hist, "bb_upper": r.bb_upper, "bb_middle": r.bb_middle,
        "bb_lower": r.bb_lower, "daily_return": r.daily_return
    } for r in rows])


def price_with_sma(ticker: str, start_date: str, end_date: str, db: Session) -> str:
    price_df = _load_price_df(ticker, start_date, end_date, db)
    indic_df = _load_indicator_df(ticker, start_date, end_date, db)

    if price_df.empty:
        raise ValueError("No data found. Ingest data first.")

    df = pd.merge(price_df, indic_df, on="date")
    dates = pd.to_datetime(df["date"])

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, df["close"], label="Close", color="#2196F3", linewidth=1.5)
    ax.plot(dates, df["sma_7"].astype(float), label="SMA 7", color="#FF9800", linewidth=1, linestyle="--")
    ax.plot(dates, df["sma_21"].astype(float), label="SMA 21", color="#F44336", linewidth=1, linestyle="--")
    ax.set_title(f"{ticker} — Price with Moving Averages", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    return _to_base64(fig)


def rsi_chart(ticker: str, start_date: str, end_date: str, db: Session) -> str:
    indic_df = _load_indicator_df(ticker, start_date, end_date, db)
    if indic_df.empty:
        raise ValueError("No indicator data found.")

    dates = pd.to_datetime(indic_df["date"])
    rsi = indic_df["rsi_14"].astype(float)

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(dates, rsi, color="#9C27B0", linewidth=1.5, label="RSI 14")
    ax.axhline(70, color="#F44336", linestyle="--", linewidth=1, label="Overbought (70)")
    ax.axhline(30, color="#4CAF50", linestyle="--", linewidth=1, label="Oversold (30)")
    ax.fill_between(dates, rsi, 70, where=(rsi >= 70), alpha=0.2, color="#F44336")
    ax.fill_between(dates, rsi, 30, where=(rsi <= 30), alpha=0.2, color="#4CAF50")
    ax.set_ylim(0, 100)
    ax.set_title(f"{ticker} — RSI (14)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("RSI")
    ax.legend()
    return _to_base64(fig)


def macd_chart(ticker: str, start_date: str, end_date: str, db: Session) -> str:
    indic_df = _load_indicator_df(ticker, start_date, end_date, db)
    if indic_df.empty:
        raise ValueError("No indicator data found.")

    dates    = pd.to_datetime(indic_df["date"])
    macd     = indic_df["macd"].astype(float)
    signal   = indic_df["macd_signal"].astype(float)
    hist     = indic_df["macd_hist"].astype(float)
    colors   = ["#4CAF50" if v >= 0 else "#F44336" for v in hist]

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(dates, hist, color=colors, alpha=0.6, label="Histogram", width=1)
    ax.plot(dates, macd, color="#2196F3", linewidth=1.5, label="MACD")
    ax.plot(dates, signal, color="#FF9800", linewidth=1.5, linestyle="--", label="Signal")
    ax.axhline(0, color="white", linewidth=0.5)
    ax.set_title(f"{ticker} — MACD", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.legend()
    return _to_base64(fig)


def returns_histogram(ticker: str, start_date: str, end_date: str, db: Session) -> str:
    indic_df = _load_indicator_df(ticker, start_date, end_date, db)
    if indic_df.empty:
        raise ValueError("No indicator data found.")

    returns = indic_df["daily_return"].dropna().astype(float)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(returns, bins=60, kde=True, color="#2196F3", ax=ax)
    ax.axvline(returns.mean(), color="#F44336", linestyle="--", label=f"Mean: {returns.mean():.2f}%")
    ax.set_title(f"{ticker} — Daily Returns Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Daily Return (%)")
    ax.set_ylabel("Frequency")
    ax.legend()
    return _to_base64(fig)


def correlation_heatmap(tickers: list[str], db: Session) -> str:
    dfs = {}
    for t in tickers:
        rows = db.query(TechnicalIndicator).filter(TechnicalIndicator.ticker == t).order_by(TechnicalIndicator.date).all()
        if rows:
            dfs[t] = pd.Series(
                [float(r.daily_return) if r.daily_return else None for r in rows],
                index=[r.date for r in rows]
            )

    if len(dfs) < 2:
        raise ValueError("Need at least 2 tickers with data for correlation heatmap.")

    combined = pd.DataFrame(dfs).dropna()
    corr = combined.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, square=True, linewidths=0.5, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Daily Returns Correlation Heatmap", fontsize=14, fontweight="bold")
    return _to_base64(fig)
