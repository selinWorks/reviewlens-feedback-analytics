from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


Sentiment = Literal["negative", "neutral", "positive"]


class ReviewRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=10000)


class BatchReviewRequest(BaseModel):
    reviews: list[ReviewRequest] = Field(min_length=1, max_length=50)


class SentimentScores(BaseModel):
    negative: float
    neutral: float
    positive: float


class TopicMatch(BaseModel):
    topic: str
    label: str
    matched_keywords: list[str]
    method: Literal["keyword_rules"] = "keyword_rules"


class ReviewResponse(BaseModel):
    text: str
    sentiment: Sentiment
    confidence: float
    scores: SentimentScores
    model: str
    topics: list[TopicMatch]


class SentimentCounts(BaseModel):
    negative: int
    neutral: int
    positive: int


class TopicEvidence(BaseModel):
    review_index: int
    text: str
    review_sentiment: Sentiment
    matched_keywords: list[str]


class TopicSummary(BaseModel):
    topic: str
    label: str
    count: int
    percentage: float
    evidence: list[TopicEvidence]


class BatchReviewResponse(BaseModel):
    total: int
    counts: SentimentCounts
    results: list[ReviewResponse]
    topic_summary: list[TopicSummary]
    unmatched_topic_count: int
    topic_method: Literal["keyword_rules"] = "keyword_rules"