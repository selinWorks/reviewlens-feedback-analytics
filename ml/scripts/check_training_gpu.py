import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "dbmdz/bert-base-turkish-cased"


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA kullanılamıyor.")

    torch.manual_seed(42)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Model indiriliyor / yükleniyor...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label={0: "negative", 1: "neutral", 2: "positive"},
        label2id={"negative": 0, "neutral": 1, "positive": 2},
    )

    model.gradient_checkpointing_enable()
    model.to("cuda")
    model.train()

    inputs = tokenizer(
        "Ürün güzel ve teslimat hızlıydı.",
        return_tensors="pt",
        truncation=True,
        max_length=128,
    ).to("cuda")

    labels = torch.tensor([2], device="cuda")

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = model(**inputs, labels=labels)

    if not torch.isfinite(output.loss):
        raise RuntimeError("Sonlu bir loss değeri üretilemedi.")

    output.loss.backward()
    torch.cuda.synchronize()

    print("Loss:", round(output.loss.item(), 4))
    print(
        "En yüksek ayrılan GPU belleği:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "GB",
    )
    print("İleri ve geri hesaplama başarılı!")
    print("Bu bir uyumluluk denemesidir; model kaydedilmedi.")


if __name__ == "__main__":
    main()