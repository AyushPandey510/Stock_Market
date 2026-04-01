import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sqlalchemy.orm import Session

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from app.models.orm_models import StockPrice, TechnicalIndicator, MLModel, PredictionLog
from app.config import settings


FEATURE_COLS = [
    "sma_7", "sma_21", "ema_12", "ema_26",
    "macd", "macd_signal", "macd_hist",
    "rsi_14", "bb_upper", "bb_middle", "bb_lower",
    "daily_return", "volume_norm", "sma_ratio", "bb_position"
]


def _build_feature_df(ticker: str, db: Session) -> pd.DataFrame:
    """Join stock prices and indicators, engineer extra features."""
    prices = db.query(StockPrice).filter(StockPrice.ticker == ticker).order_by(StockPrice.date).all()
    indics = db.query(TechnicalIndicator).filter(TechnicalIndicator.ticker == ticker).order_by(TechnicalIndicator.date).all()

    price_df = pd.DataFrame([{
        "date": r.date, "close": float(r.close), "volume": float(r.volume)
    } for r in prices])

    indic_df = pd.DataFrame([{
        "date": r.date,
        "sma_7": _f(r.sma_7), "sma_21": _f(r.sma_21),
        "ema_12": _f(r.ema_12), "ema_26": _f(r.ema_26),
        "macd": _f(r.macd), "macd_signal": _f(r.macd_signal), "macd_hist": _f(r.macd_hist),
        "rsi_14": _f(r.rsi_14),
        "bb_upper": _f(r.bb_upper), "bb_middle": _f(r.bb_middle), "bb_lower": _f(r.bb_lower),
        "daily_return": _f(r.daily_return),
    } for r in indics])

    df = pd.merge(price_df, indic_df, on="date")

    # Extra engineered features
    df["volume_norm"]  = (df["volume"] - df["volume"].mean()) / (df["volume"].std() + 1e-9)
    df["sma_ratio"]    = df["sma_7"] / (df["sma_21"] + 1e-9)
    bb_range           = df["bb_upper"] - df["bb_lower"]
    df["bb_position"]  = (df["close"] - df["bb_lower"]) / (bb_range + 1e-9)

    # Target: 1 if next day close > today's close, else 0
    df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)

    return df.dropna(subset=FEATURE_COLS + ["target"])


def _f(val):
    return float(val) if val is not None else np.nan


def train_model(ticker: str, start_date: str, end_date: str, model_type: str, db: Session) -> dict:
    df = _build_feature_df(ticker, db)
    df = df[(df["date"] >= pd.to_datetime(start_date).date()) &
            (df["date"] <= pd.to_datetime(end_date).date())]

    if len(df) < 60:
        raise ValueError("Not enough data to train. Need at least 60 rows. Ingest more data first.")

    X = df[FEATURE_COLS].values
    y = df["target"].values

    # Chronological split — no shuffle!
    split = int(len(X) * (1 - settings.TEST_SPLIT_RATIO))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    if model_type == "xgb":
        from xgboost import XGBClassifier
        clf = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=settings.RANDOM_STATE
        )
    else:
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=10,
            min_samples_leaf=5, class_weight="balanced",
            random_state=settings.RANDOM_STATE
        )

    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    pipeline.fit(X_train, y_train)

    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc     = round(float(accuracy_score(y_test, y_pred)), 4)
    f1      = round(float(f1_score(y_test, y_pred)), 4)
    roc_auc = round(float(roc_auc_score(y_test, y_proba)), 4)

    # Save model
    os.makedirs(settings.ML_MODELS_DIR, exist_ok=True)
    filename  = f"{model_type}_{ticker}_{end_date.replace('-', '')}.pkl"
    file_path = os.path.join(settings.ML_MODELS_DIR, filename)
    joblib.dump(pipeline, file_path)

    # Deactivate old models for same ticker+type
    db.query(MLModel).filter(
        MLModel.ticker == ticker, MLModel.model_type == model_type
    ).update({"is_active": False})

    # Store metadata
    ml_model = MLModel(
        model_name=filename, model_type=model_type, ticker=ticker,
        train_start=pd.to_datetime(start_date).date(),
        train_end=pd.to_datetime(end_date).date(),
        accuracy=acc, f1_score=f1, roc_auc=roc_auc,
        file_path=file_path, is_active=True
    )
    db.add(ml_model)
    db.commit()

    return {"accuracy": acc, "f1_score": f1, "roc_auc": roc_auc, "model_path": file_path}


def predict(ticker: str, model_type: str, db: Session) -> dict:
    # Load active model
    ml_model = (
        db.query(MLModel)
        .filter(MLModel.ticker == ticker, MLModel.model_type == model_type, MLModel.is_active == True)
        .order_by(MLModel.trained_at.desc())
        .first()
    )
    if not ml_model:
        raise ValueError(f"No trained {model_type} model found for {ticker}. Train first via POST /predict/train")

    pipeline = joblib.load(ml_model.file_path)

    df = _build_feature_df(ticker, db)
    if df.empty:
        raise ValueError("Not enough indicator data. Ingest data first.")

    latest = df.iloc[-1]
    features = latest[FEATURE_COLS].values.reshape(1, -1)
    features_dict = dict(zip(FEATURE_COLS, [round(float(v), 4) for v in latest[FEATURE_COLS]]))

    proba      = pipeline.predict_proba(features)[0]
    pred_class = int(pipeline.predict(features)[0])
    prediction = "UP" if pred_class == 1 else "DOWN"
    confidence = round(float(max(proba)), 4)

    # Log prediction
    log = PredictionLog(
        ticker=ticker, model_id=ml_model.id,
        prediction=prediction, confidence=confidence,
        features_snapshot=features_dict
    )
    db.add(log)
    db.commit()

    return {
        "ticker": ticker, "prediction": prediction,
        "confidence": confidence, "model_type": model_type,
        "features_used": len(FEATURE_COLS),
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }
