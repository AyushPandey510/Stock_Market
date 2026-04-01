"""
Application configuration using Pydantic BaseSettings.
Loads environment variables from .env file.
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Database (required)
    DATABASE_URL: str

    # App
    APP_ENV: str = "development"
    DEBUG: bool = True

    # Data
    DEFAULT_START_DATE: str = "2020-01-01"
    MAX_TICKERS_BULK: int = 10

    # ML
    ML_MODELS_DIR: str = "ml/saved_models"
    DEFAULT_MODEL_TYPE: str = "rf"
    TEST_SPLIT_RATIO: float = 0.2
    RANDOM_STATE: int = 42

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()