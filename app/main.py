from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.database import engine, Base
from app.routes import stock, predict, chart
from app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create all tables on startup
    Base.metadata.create_all(bind=engine)
    print("✅ Database tables created")
    yield
    print("👋 Shutting down...")


app = FastAPI(
    title="Stock Market Prediction & Analysis API",
    description="End-to-end ML pipeline for stock data ingestion, analysis, and prediction.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(stock.router, prefix="/api/v1/stock", tags=["Stock Data"])
app.include_router(predict.router, prefix="/api/v1/predict", tags=["ML Prediction"])
app.include_router(chart.router, prefix="/api/v1/chart", tags=["Visualizations"])


@app.get("/", tags=["Health"])
def root():
    return {"status": "running", "docs": "/docs", "version": "1.0.0"}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "db": settings.DATABASE_URL.split("@")[-1]}
