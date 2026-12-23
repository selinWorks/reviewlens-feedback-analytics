from threading import Lock

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from app.schemas.review import (
    ReviewRequest,
    ReviewResponse,
    SentimentScores,
)
from app.services.topic import detect_topics


class TokenLimitExceededError(ValueError):
    """Yorumların modelin token sınırını aşması durumunda oluşur."""


class SentimentService:
    """Müşteri yorumlarının duygu analizini gerçekleştirir."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        model_name: str,
        max_tokens: int = 512,
        batch_size: int = 8,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.inference_lock = Lock()

    def predict_reviews(
        self,
        reviews: list[ReviewRequest],
    ) -> list[ReviewResponse]:
        """Yorumları analiz ederek duygu ve konu sonuçlarını döndürür."""

        texts = [review.text for review in reviews]

        # Yorumları token dizilerine dönüştürür.
        encoded = self.tokenizer(
            texts,
            truncation=False,
            padding=False,
        )

        # Token sınırını aşan yorumların sıra numaralarını belirler.
        too_long = [
            index + 1
            for index, token_ids in enumerate(encoded["input_ids"])
            if len(token_ids) > self.max_tokens
        ]

        if too_long:
            positions = ", ".join(
                str(position) for position in too_long
            )

            raise TokenLimitExceededError(
                f"Şu yorumlar çok uzun: {positions}. "
                "Lütfen bu yorumları kısaltın. "
                f"Her yorum en fazla {self.max_tokens} token olabilir."
            )

        results: list[ReviewResponse] = []

        # Aynı servis üzerinden eş zamanlı model çalıştırılmasını önler.
        with self.inference_lock:

            # Bellek kullanımını kontrol etmek için yorumları gruplar halinde işler.
            for start in range(0, len(texts), self.batch_size):
                batch_texts = texts[start : start + self.batch_size]

                # Gruptaki token dizilerini eşit uzunluğa getirir.
                batch_inputs = self.tokenizer.pad(
                    {
                        key: values[start : start + self.batch_size]
                        for key, values in encoded.items()
                    },
                    padding=True,
                    return_tensors="pt",
                )

                # Tahmin sırasında gradient hesaplamalarını devre dışı bırakır.
                with torch.inference_mode():
                    logits = self.model(**batch_inputs).logits

                    # Model çıktısını olasılık değerlerine dönüştürür.
                    probabilities = torch.softmax(
                        logits,
                        dim=-1,
                    ).tolist()

                for text, probability in zip(
                    batch_texts,
                    probabilities,
                ):
                    # Mevcut modelin beş duygu sınıfını üç sınıfta birleştirir.
                    scores = {
                        "negative": probability[0] + probability[1],
                        "neutral": probability[2],
                        "positive": probability[3] + probability[4],
                    }

                    # En yüksek olasılığa sahip duygu sınıfını seçer.
                    sentiment = max(scores, key=scores.__getitem__)

                    results.append(
                        ReviewResponse(
                            text=text,
                            sentiment=sentiment,
                            confidence=scores[sentiment],
                            scores=SentimentScores(**scores),
                            model=self.model_name,
                            topics=detect_topics(text),
                        )
                    )

        return results