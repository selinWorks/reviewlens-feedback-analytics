import re

from app.schemas.review import (
    ReviewResponse,
    TopicEvidence,
    TopicMatch,
    TopicSummary,
)
from app.utils.text import normalize_text


# Konular ve bu konularla ilişkili Türkçe ve İngilizce anahtar kelimeler.
# Eşleşmeler, yorumda ilgili konuya değinildiğini gösterir.
TOPIC_RULES = {
    "delivery": {
        "label": "Delivery",
        "keywords": [
            "kargo", "teslimat", "teslimatta", "teslimatı", "teslimatın",
            "teslim", "kurye",
            "delivery", "shipping", "shipment", "courier",
            "arrived", "late delivery",
        ],
    },
    "product_quality": {
        "label": "Product quality",
        "keywords": [
            "kalite", "kalitesi", "kalitesini", "kalitesine",
            "kalitesinden", "kalitesinin", "kaliteleri",
            "kaliteli", "kalitesiz",
            "kırık", "kırıldı", "bozuk", "bozuldu",
            "kusurlu", "dayanıklı", "dayanıksız", "hasarlı",
            "quality", "broken", "defective", "damaged",
            "durable", "faulty", "stopped working",
        ],
    },
    "customer_service": {
        "label": "Customer service",
        "keywords": [
            "müşteri hizmetleri", "müşteri hizmetlerinden", "destek ekibi",
            "destek hattı", "satıcı", "iletişim",
            "customer service", "customer support",
            "support team", "seller",
        ],
    },
    "price": {
        "label": "Price",
        "keywords": [
            "fiyat", "fiyatı", "fiyatına", "fiyatlar", "fiyatının",
            "pahalı", "ucuz", "ücret", "ücreti", "indirim",
            "price", "pricing", "expensive", "cheap",
            "cost", "discount", "value for money",
        ],
    },
    "packaging": {
        "label": "Packaging",
        "keywords": [
            "paket", "paketin", "paketi", "paketleme", "paketlemesi",
            "ambalaj", "ambalajı", "kutu", "kutusu",
            "packaging", "package", "box", "wrapped",
        ],
    },
    "returns_refunds": {
        "label": "Returns and refunds",
        "keywords": [
            "iade", "iadesi", "iadesini", "değişim", "geri ödeme",
            "para iadesi", "refund", "refunded",
            "return", "returns", "exchange", "money back",
        ],
    },
}


# Regex desenlerini her yorum için yeniden oluşturmak yerine
# modül yüklenirken bir kez derliyoruz.
TOPIC_PATTERNS = {
    topic_id: [
        (
            keyword,
            re.compile(
                r"(?<!\w)"
                + re.escape(normalize_text(keyword))
                + r"(?!\w)"
            ),
        )
        for keyword in rule["keywords"]
    ]
    for topic_id, rule in TOPIC_RULES.items()
}


def detect_topics(text: str) -> list[TopicMatch]:
    """Yorumdaki konuları anahtar kelime eşleşmeleriyle tespit eder."""

    normalized = normalize_text(text)
    matches: list[TopicMatch] = []

    for topic_id, patterns in TOPIC_PATTERNS.items():
        keywords = [
            keyword
            for keyword, pattern in patterns
            if pattern.search(normalized)
        ]

        if keywords:
            matches.append(
                TopicMatch(
                    topic=topic_id,
                    label=TOPIC_RULES[topic_id]["label"],
                    matched_keywords=keywords,
                )
            )

    return matches


def summarize_topics(
    results: list[ReviewResponse],
) -> list[TopicSummary]:
    """Tespit edilen konuların dağılımını ve ilgili yorumları özetler."""

    evidence_by_topic: dict[str, list[TopicEvidence]] = {}

    # Her konu için eşleşen yorumları ve anahtar kelimeleri gruplandırır.
    for index, result in enumerate(results, start=1):
        for match in result.topics:
            evidence_by_topic.setdefault(match.topic, []).append(
                TopicEvidence(
                    review_index=index,
                    text=result.text,
                    review_sentiment=result.sentiment,
                    matched_keywords=match.matched_keywords,
                )
            )

    # Her konunun toplam yorumlar içerisindeki oranını hesaplar.
    summaries = [
        TopicSummary(
            topic=topic_id,
            label=TOPIC_RULES[topic_id]["label"],
            count=len(evidence),
            percentage=round(len(evidence) / len(results) * 100, 1),
            evidence=evidence,
        )
        for topic_id, evidence in evidence_by_topic.items()
    ]

    # Konuları görülme sıklığına göre azalan sırada döndürür.
    return sorted(
        summaries,
        key=lambda item: (-item.count, item.topic),
    )