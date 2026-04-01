import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app.main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200


def test_list_tickers_empty():
    with patch("app.routes.stock.data_service.get_all_tickers", return_value=[]):
        response = client.get("/api/v1/stock/list")
        assert response.status_code == 200
        assert response.json()["total"] == 0


def test_get_history_not_found():
    with patch("app.routes.stock.data_service.get_history", return_value=[]):
        response = client.get("/api/v1/stock/FAKE/history")
        assert response.status_code == 404


def test_predict_no_model():
    with patch("app.routes.predict.ml_service.predict",
               side_effect=ValueError("No trained model found")):
        response = client.post("/api/v1/predict/AAPL", json={"model_type": "rf"})
        assert response.status_code == 404
