from fastapi import APIRouter, Depends, HTTPException, Query, BackgroundTasks
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.stock import (
    StockPriceOut, IndicatorOut, IngestRequest,
    IngestResponse, TickerListResponse
)
from app.services import data_service, indicator_service

router = APIRouter()


@router.post("/{ticker}/ingest", response_model=IngestResponse)
def ingest_stock_data(
    ticker: str,
    body: IngestRequest,
    db: Session = Depends(get_db)
):
    """Fetch and store OHLCV data from yfinance for a given ticker."""
    try:
        rows = data_service.fetch_and_store(ticker, body.start_date, body.end_date, db)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return IngestResponse(
        ticker=ticker.upper(),
        rows_inserted=rows,
        start_date=body.start_date,
        end_date=body.end_date,
        message=f"Successfully ingested {rows} rows for {ticker.upper()}"
    )


@router.get("/{ticker}/history", response_model=list[StockPriceOut])
def get_history(
    ticker: str,
    start_date: str = Query(None, description="YYYY-MM-DD"),
    end_date:   str = Query(None, description="YYYY-MM-DD"),
    limit:      int = Query(252, ge=1, le=2000),
    db: Session = Depends(get_db)
):
    """Get stored OHLCV history for a ticker."""
    rows = data_service.get_history(ticker, start_date, end_date, limit, db)
    if not rows:
        raise HTTPException(status_code=404, detail=f"No data found for {ticker.upper()}. Try ingesting first.")
    return rows


@router.get("/{ticker}/latest", response_model=StockPriceOut)
def get_latest(ticker: str, db: Session = Depends(get_db)):
    """Get the most recent OHLCV record for a ticker."""
    row = data_service.get_latest(ticker, db)
    if not row:
        raise HTTPException(status_code=404, detail=f"No data for {ticker.upper()}")
    return row


@router.get("/{ticker}/indicators", response_model=list[IndicatorOut])
def get_indicators(
    ticker: str,
    start_date: str = Query(None),
    end_date:   str = Query(None),
    db: Session = Depends(get_db)
):
    """Get all computed technical indicators for a ticker."""
    rows = indicator_service.get_indicators(ticker, start_date, end_date, db)
    if not rows:
        raise HTTPException(status_code=404, detail=f"No indicator data for {ticker.upper()}")
    return rows


@router.get("/list", response_model=TickerListResponse)
def list_tickers(db: Session = Depends(get_db)):
    """List all tickers stored in the database."""
    tickers = data_service.get_all_tickers(db)
    return TickerListResponse(tickers=tickers, total=len(tickers))


@router.delete("/{ticker}")
def delete_ticker(ticker: str, db: Session = Depends(get_db)):
    """Delete all data for a ticker from the database."""
    count = data_service.delete_ticker(ticker, db)
    return {"ticker": ticker.upper(), "rows_deleted": count, "message": "Deleted successfully"}
