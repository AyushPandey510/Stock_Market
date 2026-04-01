from pydantic import BaseModel, field_validator
from datetime import date
from typing import Optional


class StockPriceOut(BaseModel):
    ticker:    str
    date:      date
    open:      float
    high:      float
    low:       float
    close:     float
    adj_close: Optional[float] = None
    volume:    int

    model_config = {"from_attributes": True}


class IndicatorOut(BaseModel):
    ticker:       str
    date:         date
    sma_7:        Optional[float] = None
    sma_21:       Optional[float] = None
    ema_12:       Optional[float] = None
    ema_26:       Optional[float] = None
    rsi_14:       Optional[float] = None
    macd:         Optional[float] = None
    macd_signal:  Optional[float] = None
    macd_hist:    Optional[float] = None
    bb_upper:     Optional[float] = None
    bb_middle:    Optional[float] = None
    bb_lower:     Optional[float] = None
    daily_return: Optional[float] = None

    model_config = {"from_attributes": True}


class IngestRequest(BaseModel):
    start_date: str = "2022-01-01"
    end_date:   str = "2024-01-01"

    @field_validator("start_date", "end_date")
    @classmethod
    def validate_date_format(cls, v):
        try:
            date.fromisoformat(v)
        except ValueError:
            raise ValueError("Date must be in YYYY-MM-DD format")
        return v


class IngestResponse(BaseModel):
    ticker:        str
    rows_inserted: int
    start_date:    str
    end_date:      str
    message:       str


class TickerListResponse(BaseModel):
    tickers: list[str]
    total:   int
