from pydantic import BaseModel
from datetime import date
from typing import Optional


class PredictRequest(BaseModel):
    model_type: str = "rf"   # rf | xgb


class PredictResponse(BaseModel):
    ticker:        str
    prediction:    str          # UP | DOWN
    confidence:    float
    model_type:    str
    features_used: int
    timestamp:     str


class TrainRequest(BaseModel):
    ticker:     str
    start_date: str = "2020-01-01"
    end_date:   str = "2024-01-01"
    model_type: str = "rf"


class TrainResponse(BaseModel):
    ticker:     str
    model_type: str
    accuracy:   float
    f1_score:   float
    roc_auc:    float
    model_path: str
    message:    str


class ModelMetrics(BaseModel):
    model_type:  str
    ticker:      str
    accuracy:    Optional[float]
    f1_score:    Optional[float]
    roc_auc:     Optional[float]
    train_start: Optional[date]
    train_end:   Optional[date]
    trained_at:  Optional[str]

    model_config = {"from_attributes": True}
