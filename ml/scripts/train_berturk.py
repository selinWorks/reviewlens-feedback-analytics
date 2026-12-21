import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

ML_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ML_DIR / "data" / "processed" / "trsav1"
MODEL_DIR = ML_DIR / "models" / "berturk"
REPORT_DIR = ML_DIR / "reports" / "berturk"

MODEL_NAME = "dbmdz/bert-base-turkish-cased"
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {label: index for index, label in enumerate(LABELS)}

SEED = 42
MAX_LENGTH = 128


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_split(name):
    path = DATA_DIR / f"{name}.csv"
    frame = pd.read_csv(
        path,
        encoding="utf-8-sig",
        keep_default_na=False,
    )

    required = {"text", "label", "text_hash"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{name}: gerekli sütunlar eksik.")

    if set(frame["label"]) != set(LABELS):
        raise ValueError(f"{name}: sınıf etiketleri geçersiz.")

    valid = frame["text"].map(
        lambda text: isinstance(text, str) and bool(text.strip())
    )
    if not valid.all():
        raise ValueError(f"{name}: boş veya geçersiz yorum var.")

    hashes = frame["text"].map(
        lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()
    )

    if not hashes.eq(frame["text_hash"]).all():
        raise ValueError(f"{name}: metin hash kontrolü başarısız.")

    if hashes.duplicated().any():
        raise ValueError(f"{name}: tekrarlanan yorum var.")

    frame["labels"] = frame["label"].map(LABEL2ID)
    return frame, file_hash(path)


def prepare_dataset(frame, tokenizer):
    dataset = Dataset.from_pandas(
        frame[["text", "labels"]],
        preserve_index=False,
    )

    def tokenize(batch):
        encoded = tokenizer(
            batch["text"],
            truncation=False,
            padding=False,
        )
        lengths = [len(ids) for ids in encoded["input_ids"]]

        result = tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )
        result["was_truncated"] = [
            length > MAX_LENGTH for length in lengths
        ]
        return result

    dataset = dataset.map(
        tokenize,
        batched=True,
        remove_columns=["text"],
    )

    truncated = sum(dataset["was_truncated"])
    dataset = dataset.remove_columns(["was_truncated"])
    return dataset, truncated


def compute_metrics(prediction):
    logits = prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]

    predicted = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(
            prediction.label_ids,
            predicted,
        ),
        "macro_f1": f1_score(
            prediction.label_ids,
            predicted,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        default=None,
        help="Devam edilecek checkpoint klasörünün yolu.",
    )
    cli = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA kullanılamıyor.")

    if cli.resume and not Path(cli.resume).is_dir():
        raise ValueError("Checkpoint klasörü bulunamadı.")

    if (
        MODEL_DIR.exists()
        and any(MODEL_DIR.iterdir())
        and not cli.resume
    ):
        raise RuntimeError(
            "Model klasörü boş değil. Mevcut eğitime devam etmek "
            "için --resume ile checkpoint yolunu belirtin."
        )

    set_seed(SEED)

    train_frame, train_hash = read_split("train")
    validation_frame, validation_hash = read_split("validation")

    overlap = set(train_frame["text_hash"]) & set(
        validation_frame["text_hash"]
    )
    if overlap:
        raise ValueError("Train ve validation arasında ortak metin var.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset, train_truncated = prepare_dataset(
        train_frame,
        tokenizer,
    )
    validation_dataset, validation_truncated = prepare_dataset(
        validation_frame,
        tokenizer,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        label2id=LABEL2ID,
        id2label=dict(enumerate(LABELS)),
    )
    model.config.use_cache = False

    args = TrainingArguments(
        output_dir=str(MODEL_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=500,
        optim="adamw_torch",
        fp16=False,
        bf16=False,
        gradient_checkpointing=True,
        max_grad_norm=1.0,
        logging_steps=500,
        logging_first_step=True,
        logging_nan_inf_filter=False,
        eval_strategy="steps",
        eval_steps=10000,
        save_strategy="steps",
        save_steps=10000,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        dataloader_num_workers=0,
        seed=SEED,
        data_seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(
            tokenizer=tokenizer,
            pad_to_multiple_of=8,
        ),
        compute_metrics=compute_metrics,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model": MODEL_NAME,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "train_rows": len(train_frame),
        "validation_rows": len(validation_frame),
        "train_sha256": train_hash,
        "validation_sha256": validation_hash,
        "train_truncated": int(train_truncated),
        "validation_truncated": int(validation_truncated),
        "test_used": False,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "training_arguments": args.to_dict(),
    }

    (REPORT_DIR / "training_config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nGPU:", metadata["gpu"])
    print("Train yorum sayısı:", len(train_frame))
    print("Validation yorum sayısı:", len(validation_frame))
    print("128 token sınırında kısaltılan train:", train_truncated)
    print("128 token sınırında kısaltılan validation:", validation_truncated)
    print("Eğitim başlıyor. Test verisi kullanılmayacak.\n")

    trainer.train(resume_from_checkpoint=cli.resume)

    # Eğitim sonunda validation'a göre en iyi kayıt yüklenir.
    prediction = trainer.predict(validation_dataset)
    logits = prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]

    predicted = np.argmax(logits, axis=-1)
    actual = prediction.label_ids

    report = classification_report(
        actual,
        predicted,
        labels=[0, 1, 2],
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    results = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_split": "validation",
        "test_used": False,
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(
            actual,
            predicted,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        ),
        "label_order": LABELS,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=[0, 1, 2],
        ).tolist(),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_macro_f1": trainer.state.best_metric,
    }

    trainer.save_model(str(MODEL_DIR / "final"))
    tokenizer.save_pretrained(str(MODEL_DIR / "final"))

    (REPORT_DIR / "validation_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    (REPORT_DIR / "training_history.json").write_text(
        json.dumps(
            trainer.state.log_history,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    pd.DataFrame(report).transpose().to_csv(
        REPORT_DIR / "validation_classification_report.csv",
        encoding="utf-8-sig",
    )

    print("\nEğitim tamamlandı!")
    print(f"Validation accuracy: {results['accuracy']:.4f}")
    print(f"Validation macro-F1: {results['macro_f1']:.4f}")
    print("Model:", MODEL_DIR / "final")
    print("Raporlar:", REPORT_DIR)
    print("Test verisi kullanılmadı.")


if __name__ == "__main__":
    main()