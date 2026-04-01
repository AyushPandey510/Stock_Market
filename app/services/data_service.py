import yfinance as yf
import pandas as pd
from sqlalchemy.orm import Session
from sqlalchemy.dialects.postgresql import insert

from app.models.orm_models import StockPrice
from app.services.indicator_service import compute_and_store_indicators


def fetch_and_store(ticker: str, start_date: str, end_date: str, db: Session) -> int:
    """
    Fetch OHLCV data from yfinance and upsert into PostgreSQL.
    Returns number of rows inserted.
    """
    ticker = ticker.upper()

    df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False, progress=False)

    if df.empty:
        raise ValueError(f"No data found for ticker '{ticker}'. Check if the symbol is valid.")

    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.reset_index(inplace=True)
    df.rename(columns={
        "Date": "date", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Adj Close": "adj_close", "Volume": "volume"
    }, inplace=True)

    df["ticker"] = ticker
    df["date"] = pd.to_datetime(df["date"]).dt.date

    rows = df[["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]].to_dict("records")

    # Upsert: insert and skip duplicates (unique constraint on ticker+date)
    stmt = insert(StockPrice).values(rows)
    stmt = stmt.on_conflict_do_nothing(index_elements=["ticker", "date"])
    result = db.execute(stmt)
    db.commit()

    rows_inserted = result.rowcount if result.rowcount >= 0 else len(rows)

    # Recompute indicators for the full ticker history
    compute_and_store_indicators(ticker, db)

    return rows_inserted


def get_history(ticker: str, start_date: str, end_date: str, limit: int, db: Session) -> list[StockPrice]:
    query = db.query(StockPrice).filter(StockPrice.ticker == ticker.upper())

    if start_date:
        query = query.filter(StockPrice.date >= start_date)
    if end_date:
        query = query.filter(StockPrice.date <= end_date)

    return query.order_by(StockPrice.date.desc()).limit(limit).all()


def get_latest(ticker: str, db: Session) -> StockPrice | None:
    return (
        db.query(StockPrice)
        .filter(StockPrice.ticker == ticker.upper())
        .order_by(StockPrice.date.desc())
        .first()
    )


def get_all_tickers(db: Session) -> list[str]:
    result = db.query(StockPrice.ticker).distinct().order_by(StockPrice.ticker).all()
    return [r[0] for r in result]


def delete_ticker(ticker: str, db: Session) -> int:
    count = db.query(StockPrice).filter(StockPrice.ticker == ticker.upper()).count()
    db.query(StockPrice).filter(StockPrice.ticker == ticker.upper()).delete()
    db.commit()
    return count
