from fastapi import APIRouter, HTTPException, Request

from app.schemas.review import (
    BatchReviewRequest,
    BatchReviewResponse,
    ReviewRequest,
    ReviewResponse,
    SentimentCounts,
)
from app.services.sentiment import (
    SentimentService,
    TokenLimitExceededError,
)
from app.services.topic import summarize_topics


router = APIRouter(tags=["Analysis"])


def predict_reviews(
    request: Request,
    reviews: list[ReviewRequest],
) -> list[ReviewResponse]:
    """Analiz servisini çağırır ve token sınırı hatasını yönetir."""

    service: SentimentService = request.app.state.sentiment_service

    try:
        return service.predict_reviews(reviews)

    except TokenLimitExceededError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc


@router.post("/analyze", response_model=ReviewResponse)
def analyze_review(
    review: ReviewRequest,
    request: Request,
):
    """Tek bir müşteri yorumunu analiz eder."""

    return predict_reviews(request, [review])[0]


@router.post("/analyze-batch", response_model=BatchReviewResponse)
def analyze_batch(
    payload: BatchReviewRequest,
    request: Request,
):
    """Birden fazla müşteri yorumunu analiz eder."""

    results = predict_reviews(request, payload.reviews)

    counts = {
        "negative": 0,
        "neutral": 0,
        "positive": 0,
    }

    # Duygu sınıflarının dağılımını hesaplar.
    for result in results:
        counts[result.sentiment] += 1

    return BatchReviewResponse(
        total=len(results),
        counts=SentimentCounts(**counts),
        results=results,
        topic_summary=summarize_topics(results),
        unmatched_topic_count=sum(
            not result.topics for result in results
        ),
    )