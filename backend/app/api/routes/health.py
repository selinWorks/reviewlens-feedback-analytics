from fastapi import APIRouter


router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check():
    """API'nin erişilebilir olduğunu kontrol eder."""

    return {
        "status": "ok",
        "message": "ReviewLens API is running",
    }