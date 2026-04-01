from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.services import chart_service

router = APIRouter()


def chart_response(base64_img: str, chart_type: str):
    return JSONResponse(content={
        "chart_type": chart_type,
        "format": "base64/png",
        "data": base64_img
    })


@router.get("/{ticker}/price")
def price_with_sma(
    ticker: str,
    start_date: str = Query(None),
    end_date:   str = Query(None),
    db: Session = Depends(get_db)
):
    """Price chart with SMA-7 and SMA-21 overlays."""
    try:
        img = chart_service.price_with_sma(ticker.upper(), start_date, end_date, db)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return chart_response(img, "price_sma")


@router.get("/{ticker}/rsi")
def rsi_chart(
    ticker: str,
    start_date: str = Query(None),
    end_date:   str = Query(None),
    db: Session = Depends(get_db)
):
    """RSI chart with overbought/oversold bands."""
    try:
        img = chart_service.rsi_chart(ticker.upper(), start_date, end_date, db)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return chart_response(img, "rsi")


@router.get("/{ticker}/macd")
def macd_chart(
    ticker: str,
    start_date: str = Query(None),
    end_date:   str = Query(None),
    db: Session = Depends(get_db)
):
    """MACD chart with histogram and signal line."""
    try:
        img = chart_service.macd_chart(ticker.upper(), start_date, end_date, db)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return chart_response(img, "macd")


@router.get("/{ticker}/returns")
def returns_histogram(
    ticker: str,
    start_date: str = Query(None),
    end_date:   str = Query(None),
    db: Session = Depends(get_db)
):
    """Daily returns distribution histogram with KDE."""
    try:
        img = chart_service.returns_histogram(ticker.upper(), start_date, end_date, db)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return chart_response(img, "returns_histogram")


@router.get("/correlation")
def correlation_heatmap(
    tickers: str = Query(..., description="Comma-separated tickers e.g. AAPL,MSFT,TSLA"),
    db: Session = Depends(get_db)
):
    """Returns correlation heatmap of daily returns for given tickers."""
    ticker_list = [t.strip().upper() for t in tickers.split(",")]
    try:
        img = chart_service.correlation_heatmap(ticker_list, db)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return chart_response(img, "correlation_heatmap")
