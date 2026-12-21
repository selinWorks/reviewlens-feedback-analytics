from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

ML_DIR = Path(__file__).resolve().parents[1]
MODEL_NAME = "dbmdz/bert-base-turkish-cased"

LABELS = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}

BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 1
MAX_LENGTH = 128
MAX_STEPS = 20
SEED = 42


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA kullanılamıyor.")

    set_seed(SEED)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Hesaplama: FP32")
    print("Batch boyutu:", BATCH_SIZE)
    print("Gradient biriktirme:", GRADIENT_ACCUMULATION_STEPS)

    # Yalnızca train verisi kullanılır.
    path = ML_DIR / "data" / "processed" / "trsav1" / "train.csv"

    if not path.is_file():
        raise FileNotFoundError(f"Eğitim verisi bulunamadı: {path}")

    frame = pd.read_csv(
        path,
        encoding="utf-8-sig",
        keep_default_na=False,
    )

    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError("CSV içinde text ve label sütunları bulunmalı.")

    if not frame["label"].isin(LABELS).all():
        raise ValueError("Bilinmeyen etiket bulundu.")

    valid_texts = frame["text"].map(
        lambda text: isinstance(text, str) and bool(text.strip())
    )

    if not valid_texts.all():
        raise ValueError("Boş veya geçersiz yorum bulundu.")

    for label in LABELS:
        if (frame["label"] == label).sum() < 32:
            raise ValueError(
                f"{label} sınıfında en az 32 yorum bulunmalı."
            )

    # Her sınıftan 32 örnek; yalnızca eğitim akışı denemesi.
    sample = pd.concat(
        [
            frame.loc[frame["label"] == label].sample(
                n=32,
                random_state=SEED,
            )
            for label in LABELS
        ],
        ignore_index=True,
    )

    sample = sample.sample(
        frac=1,
        random_state=SEED,
    ).reset_index(drop=True)

    sample["labels"] = sample["label"].map(LABELS)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    dataset = Dataset.from_pandas(
        sample[["text", "labels"]],
        preserve_index=False,
    )

    dataset = dataset.map(
        lambda batch: tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
        ),
        batched=True,
        remove_columns=["text"],
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        label2id=LABELS,
        id2label={
            value: key
            for key, value in LABELS.items()
        },
    )

    model.config.use_cache = False

    args = TrainingArguments(
        output_dir=str(
            ML_DIR / "models" / "berturk_pipeline_check_fp32"
        ),
        max_steps=MAX_STEPS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=2e-5,
        optim="adamw_torch",
        fp16=False,
        bf16=False,
        gradient_checkpointing=True,
        max_grad_norm=1.0,
        logging_steps=1,
        logging_first_step=True,
        logging_nan_inf_filter=False,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        dataloader_num_workers=0,
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(
            tokenizer=tokenizer,
            pad_to_multiple_of=8,
        ),
    )

    torch.cuda.reset_peak_memory_stats()

    print(
        f"\nGerçek train verisiyle "
        f"{MAX_STEPS} adımlık FP32 denemesi başlıyor..."
    )

    trainer.train()
    torch.cuda.synchronize()

    print(
        "\nEn yüksek ayrılan GPU belleği:",
        round(
            torch.cuda.max_memory_allocated() / 1024**3,
            2,
        ),
        "GB",
    )
    print("Eğitim akışı denemesi tamamlandı.")
    print("Loglardaki loss ve grad_norm değerlerini kontrol edin.")
    print("Bu sonuç model başarısını ölçmez.")
    print("Validation ve test verisi kullanılmadı.")
    print("Model kaydedilmedi.")


if __name__ == "__main__":
    main()