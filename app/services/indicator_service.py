import pandas as pd
import numpy as np
from sqlalchemy.orm import Session
from sqlalchemy.dialects.postgresql import insert

from app.models.orm_models import StockPrice, TechnicalIndicator


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all technical indicators from an OHLCV DataFrame.
    Input df must have columns: date, open, high, low, close, volume
    """
    df = df.sort_values("date").copy()
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)

    # ── Moving Averages ──────────────────────────────────────────
    df["sma_7"]  = close.rolling(window=7).mean()
    df["sma_21"] = close.rolling(window=21).mean()
    df["ema_12"] = close.ewm(span=12, adjust=False).mean()
    df["ema_26"] = close.ewm(span=26, adjust=False).mean()

    # ── MACD ─────────────────────────────────────────────────────
    df["macd"]        = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    # ── RSI (14-period) ──────────────────────────────────────────
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=13, adjust=False).mean()
    avg_loss = loss.ewm(com=13, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # ── Bollinger Bands (20-day, 2 std) ──────────────────────────
    rolling = close.rolling(window=20)
    df["bb_middle"] = rolling.mean()
    std             = rolling.std()
    df["bb_upper"]  = df["bb_middle"] + 2 * std
    df["bb_lower"]  = df["bb_middle"] - 2 * std

    # ── Daily Return % ───────────────────────────────────────────
    df["daily_return"] = close.pct_change() * 100

    return df


def compute_and_store_indicators(ticker: str, db: Session):
    """Fetch all stored OHLCV data for a ticker, compute indicators, and upsert."""
    rows = (
        db.query(StockPrice)
        .filter(StockPrice.ticker == ticker)
        .order_by(StockPrice.date)
        .all()
    )

    if not rows:
        return

    df = pd.DataFrame([{
        "date": r.date, "open": float(r.open), "high": float(r.high),
        "low": float(r.low), "close": float(r.close), "volume": float(r.volume)
    } for r in rows])

    df = compute_indicators(df)
    df["ticker"] = ticker

    cols = ["ticker", "date", "sma_7", "sma_21", "ema_12", "ema_26",
            "rsi_14", "macd", "macd_signal", "macd_hist",
            "bb_upper", "bb_middle", "bb_lower", "daily_return"]

    records = df[cols].where(pd.notnull(df[cols]), None).to_dict("records")

    stmt = insert(TechnicalIndicator).values(records)
    stmt = stmt.on_conflict_do_update(
        index_elements=["ticker", "date"],
        set_={c: stmt.excluded[c] for c in cols if c not in ["ticker", "date"]}
    )
    db.execute(stmt)
    db.commit()


def get_indicators(ticker: str, start_date: str, end_date: str, db: Session) -> list[TechnicalIndicator]:
    query = db.query(TechnicalIndicator).filter(TechnicalIndicator.ticker == ticker.upper())
    if start_date:
        query = query.filter(TechnicalIndicator.date >= start_date)
    if end_date:
        query = query.filter(TechnicalIndicator.date <= end_date)
    return query.order_by(TechnicalIndicator.date).all()
