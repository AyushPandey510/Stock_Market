# 📈 Stock Market Prediction & Analysis API

A full-stack data science project combining FastAPI, PostgreSQL, machine learning, and data visualization into a production-style REST API.

---

## 🚀 Quick Start

### 1. Clone & Setup
```bash
git clone <your-repo>
cd stock-ml-api
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env and set your PostgreSQL DATABASE_URL
```

### 3. Start PostgreSQL
```bash
# Using Docker (recommended)
docker run --name stock-db -e POSTGRES_PASSWORD=password -e POSTGRES_DB=stock_db -p 5432:5432 -d postgres:15

# Or use your local PostgreSQL install
createdb stock_db
```

### 4. Run the API
```bash
uvicorn app.main:app --reload
```

Visit **http://localhost:8000/docs** for the interactive Swagger UI.

---

## 📁 Project Structure

```
stock-ml-api/
├── app/
│   ├── main.py                  # FastAPI app + startup
│   ├── config.py                # Pydantic settings
│   ├── database.py              # SQLAlchemy engine & session
│   ├── routes/
│   │   ├── stock.py             # /api/v1/stock endpoints
│   │   ├── predict.py           # /api/v1/predict endpoints
│   │   └── chart.py             # /api/v1/chart endpoints
│   ├── models/
│   │   └── orm_models.py        # SQLAlchemy ORM table definitions
│   ├── schemas/
│   │   ├── stock.py             # Pydantic request/response models
│   │   └── predict.py           # Prediction schemas
│   └── services/
│       ├── data_service.py      # yfinance ingestion
│       ├── indicator_service.py # Technical indicators (RSI, MACD, etc.)
│       ├── ml_service.py        # Train & serve ML models
│       └── chart_service.py     # Matplotlib/Seaborn chart generation
├── ml/
│   └── saved_models/            # Serialized .pkl model files
├── notebooks/                   # Jupyter EDA notebooks
├── tests/
│   └── test_routes.py
├── .env.example
├── requirements.txt
└── README.md
```

---

## 🔌 API Endpoints

### Stock Data
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/stock/{ticker}/ingest` | Fetch & store OHLCV data |
| `GET`  | `/api/v1/stock/{ticker}/history` | Get stored price history |
| `GET`  | `/api/v1/stock/{ticker}/latest` | Get most recent record |
| `GET`  | `/api/v1/stock/{ticker}/indicators` | Get all technical indicators |
| `GET`  | `/api/v1/stock/list` | List all stored tickers |
| `DELETE` | `/api/v1/stock/{ticker}` | Delete all data for a ticker |

### ML Prediction
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/predict/train` | Train RF or XGBoost model |
| `POST` | `/api/v1/predict/{ticker}` | Get next-day direction prediction |
| `GET`  | `/api/v1/predict/metrics` | View model evaluation metrics |
| `GET`  | `/api/v1/predict/models` | List all trained models |

### Visualizations
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/api/v1/chart/{ticker}/price` | Price + SMA chart |
| `GET`  | `/api/v1/chart/{ticker}/rsi` | RSI chart |
| `GET`  | `/api/v1/chart/{ticker}/macd` | MACD chart |
| `GET`  | `/api/v1/chart/{ticker}/returns` | Returns distribution |
| `GET`  | `/api/v1/chart/correlation?tickers=AAPL,MSFT,TSLA` | Correlation heatmap |

---

## 🧪 Example Workflow

```bash
# 1. Ingest 3 years of AAPL data
curl -X POST "http://localhost:8000/api/v1/stock/AAPL/ingest" \
  -H "Content-Type: application/json" \
  -d '{"start_date": "2021-01-01", "end_date": "2024-01-01"}'

# 2. Train ML model
curl -X POST "http://localhost:8000/api/v1/predict/train" \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "start_date": "2021-01-01", "end_date": "2024-01-01", "model_type": "xgb"}'

# 3. Get next-day prediction
curl -X POST "http://localhost:8000/api/v1/predict/AAPL" \
  -H "Content-Type: application/json" \
  -d '{"model_type": "xgb"}'

# Response:
# { "ticker": "AAPL", "prediction": "UP", "confidence": 0.73, ... }
```

---

## 🧠 ML Features Used (15 total)
- `sma_7`, `sma_21` — Simple Moving Averages
- `ema_12`, `ema_26` — Exponential Moving Averages
- `macd`, `macd_signal`, `macd_hist` — MACD components
- `rsi_14` — Relative Strength Index
- `bb_upper`, `bb_middle`, `bb_lower` — Bollinger Bands
- `daily_return` — Percentage daily return
- `volume_norm` — Normalized trading volume
- `sma_ratio` — SMA crossover signal (sma_7 / sma_21)
- `bb_position` — Price position within Bollinger Bands

---

## 🧪 Run Tests
```bash
pytest tests/ -v
```

---

## 🛠 Tech Stack
Python 3.11 · FastAPI · PostgreSQL · SQLAlchemy · Pandas · NumPy · Scikit-learn · XGBoost · Matplotlib · Seaborn · Plotly · Pydantic
