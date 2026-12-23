from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Backend ana dizinini belirler.
BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Uygulamanın merkezi yapılandırma ayarlarını yönetir."""

    # API ayarları
    APP_NAME: str = "ReviewLens API"

    # Model ayarları
    MODEL_NAME: str = "tabularisai/multilingual-sentiment-analysis"
    MAX_TOKENS: int = Field(default=512, ge=1, le=512)
    BATCH_SIZE: int = Field(default=8, ge=1)

    # İzin verilen frontend adresleri
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
    ]

    # Environment variables dosyasını yükler.
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()