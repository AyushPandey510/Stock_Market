from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.predict import (
    PredictRequest, PredictResponse,
    TrainRequest, TrainResponse, ModelMetrics
)
from app.services import ml_service
from app.models.orm_models import MLModel

router = APIRouter()


@router.post("/{ticker}", response_model=PredictResponse)
def predict(
    ticker: str,
    body: PredictRequest,
    db: Session = Depends(get_db)
):
    """Predict next-day price direction for a ticker using a trained model."""
    try:
        result = ml_service.predict(ticker.upper(), body.model_type, db)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    return result


@router.post("/train", response_model=TrainResponse)
def train(body: TrainRequest, db: Session = Depends(get_db)):
    """Train (or retrain) an ML model for a given ticker and date range."""
    try:
        result = ml_service.train_model(
            body.ticker.upper(), body.start_date, body.end_date, body.model_type, db
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

    return TrainResponse(
        ticker=body.ticker.upper(),
        model_type=body.model_type,
        accuracy=result["accuracy"],
        f1_score=result["f1_score"],
        roc_auc=result["roc_auc"],
        model_path=result["model_path"],
        message="Model trained and saved successfully"
    )


@router.get("/metrics", response_model=list[ModelMetrics])
def get_metrics(db: Session = Depends(get_db)):
    """Return metrics for all active trained models."""
    models = db.query(MLModel).filter(MLModel.is_active == True).all()
    return [
        ModelMetrics(
            model_type=m.model_type, ticker=m.ticker,
            accuracy=float(m.accuracy) if m.accuracy else None,
            f1_score=float(m.f1_score) if m.f1_score else None,
            roc_auc=float(m.roc_auc) if m.roc_auc else None,
            train_start=m.train_start, train_end=m.train_end,
            trained_at=str(m.trained_at)
        )
        for m in models
    ]


@router.get("/models")
def list_models(db: Session = Depends(get_db)):
    """List all models stored in the database."""
    models = db.query(MLModel).order_by(MLModel.trained_at.desc()).all()
    return [
        {
            "id": m.id, "model_name": m.model_name, "model_type": m.model_type,
            "ticker": m.ticker, "is_active": m.is_active,
            "accuracy": float(m.accuracy) if m.accuracy else None,
            "trained_at": str(m.trained_at)
        }
        for m in models
    ]
