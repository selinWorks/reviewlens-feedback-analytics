import re
import unicodedata


def normalize_text(text: str) -> str:
    text = text.replace("İ", "i").replace("I", "ı").lower()
    text = text.translate(str.maketrans("ıçğöşü", "icgosu"))
    text = unicodedata.normalize("NFKD", text)
    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return re.sub(r"\s+", " ", text).strip()