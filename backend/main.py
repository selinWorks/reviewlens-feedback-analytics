from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.api.routes import analysis, health
from app.core.config import settings
from app.services.sentiment import SentimentService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Uygulama başlangıcında modeli ve analiz servisini hazırlar."""

    print("ReviewLens: duygu analizi modeli yükleniyor...")

    tokenizer = AutoTokenizer.from_pretrained(settings.MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        settings.MODEL_NAME
    )

    model.eval()

    # Merkezi yapılandırma üzerinden analiz servisini oluşturur.
    app.state.sentiment_service = SentimentService(
        model=model,
        tokenizer=tokenizer,
        model_name=settings.MODEL_NAME,
        max_tokens=settings.MAX_TOKENS,
        batch_size=settings.BATCH_SIZE,
    )

    print("ReviewLens: model hazır!")

    yield


# FastAPI uygulamasını oluşturur.
app = FastAPI(
    title=settings.APP_NAME,
    lifespan=lifespan,
)


# İzin verilen frontend adreslerini yapılandırmadan alır.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# API router'larını ana uygulamaya kaydeder.
app.include_router(health.router)
app.include_router(analysis.router)