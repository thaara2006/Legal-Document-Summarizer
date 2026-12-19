import os
import re
import time
import argparse

import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "sshleifer/distilbart-cnn-12-6"

SAVE_DIR = "./fine_tuned_legal_model"

DATASET_TRAIN_DIR = "./dataset/IN-Abs/train-data"

MAX_TARGET_LENGTH = 256

# ============================================================
# CLEAN TEXT
# ============================================================

def clean_legal_text(text):

    if not text:
        return ""

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(
        r"(?m)^\s*(?:page\s*)?\d+\s*$",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# LOAD DATASET
# ============================================================

def load_in_abs_dataset(
    data_dir,
    max_samples=None
):

    judgement_dir = os.path.join(
        data_dir,
        "judgement"
    )

    summary_dir = os.path.join(
        data_dir,
        "summary"
    )

    if not os.path.exists(judgement_dir):
        raise FileNotFoundError(
            f"Judgement folder not found: {judgement_dir}"
        )

    if not os.path.exists(summary_dir):
        raise FileNotFoundError(
            f"Summary folder not found: {summary_dir}"
        )

    pairs = []

    filenames = sorted(
        os.listdir(judgement_dir)
    )

    for filename in filenames:

        if not filename.lower().endswith(".txt"):
            continue

        judgement_path = os.path.join(
            judgement_dir,
            filename
        )

        summary_path = os.path.join(
            summary_dir,
            filename
        )

        if not os.path.exists(summary_path):
            continue

        try:

            with open(
                judgement_path,
                "r",
                encoding="utf-8",
                errors="ignore"
            ) as f:

                judgement = clean_legal_text(
                    f.read()
                )

            with open(
                summary_path,
                "r",
                encoding="utf-8",
                errors="ignore"
            ) as f:

                summary = clean_legal_text(
                    f.read()
                )

        except Exception as e:

            print(
                f"[WARNING] Failed to read "
                f"{filename}: {e}"
            )

            continue

        if len(judgement) < 100:
            continue

        if len(summary) < 30:
            continue

        pairs.append(
            {
                "input_text": judgement,
                "target_text": summary,
                "filename": filename
            }
        )

        if (
            max_samples is not None
            and len(pairs) >= max_samples
        ):
            break

    if not pairs:

        raise ValueError(
            "No valid IN-Abs judgment-summary pairs found."
        )

    print(
        f"[INFO] Loaded {len(pairs)} training pairs."
    )

    return pairs


# ============================================================
# TRAIN
# ============================================================

def train(
    max_train_samples=500,
    epochs=1,
    batch_size=4,
    learning_rate=3e-5
):

    start = time.perf_counter()

    use_cuda = torch.cuda.is_available()

    print("=" * 70)
    print("LEGAL DOCUMENT SUMMARIZATION - DISTILBART")
    print("=" * 70)

    print(f"Device       : {'CUDA' if use_cuda else 'CPU'}")
    print(f"Base model   : {MODEL_NAME}")
    print(f"Samples      : {max_train_samples}")
    print(f"Epochs       : {epochs}")
    print(f"Batch size   : {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME
    )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    pairs = load_in_abs_dataset(
        DATASET_TRAIN_DIR,
        max_samples=max_train_samples
    )

    dataset = Dataset.from_list(
        [
            {
                "input_text": x["input_text"],
                "target_text": x["target_text"]
            }
            for x in pairs
        ]
    )

    # --------------------------------------------------------
    # TOKENIZATION
    # --------------------------------------------------------

    def preprocess(examples):

        inputs = [
            "summarize legal judgment: " + text
            for text in examples["input_text"]
        ]

        model_inputs = tokenizer(
            inputs,
            truncation=True
        )

        labels = tokenizer(
            text_target=examples["target_text"],
            max_length=MAX_TARGET_LENGTH,
            truncation=True
        )

        model_inputs["labels"] = labels["input_ids"]

        return model_inputs

    print("[INFO] Tokenizing dataset...")

    tokenized = dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset.column_names
    )

    # --------------------------------------------------------
    # TRAIN / VALIDATION SPLIT
    # --------------------------------------------------------

    split = tokenized.train_test_split(
        test_size=0.1,
        seed=42
    )

    train_dataset = split["train"]
    validation_dataset = split["test"]

    print(
        f"Training samples   : {len(train_dataset)}"
    )

    print(
        f"Validation samples : {len(validation_dataset)}"
    )

    # --------------------------------------------------------
    # COLLATOR
    # --------------------------------------------------------

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )

    # --------------------------------------------------------
    # TRAINING ARGUMENTS
    # --------------------------------------------------------

    training_args = Seq2SeqTrainingArguments(

        output_dir="./training_results",

        eval_strategy="epoch",

        save_strategy="epoch",

        save_total_limit=1,

        learning_rate=learning_rate,

        per_device_train_batch_size=batch_size,

        per_device_eval_batch_size=batch_size,

        weight_decay=0.01,

        num_train_epochs=epochs,

        logging_steps=20,

        fp16=use_cuda,

        report_to="none",

        predict_with_generate=False,

        remove_unused_columns=True,

        dataloader_num_workers=0,

        load_best_model_at_end=False
    )

    # --------------------------------------------------------
    # TRAINER
    # --------------------------------------------------------

    trainer = Seq2SeqTrainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset,

        processing_class=tokenizer,

        data_collator=data_collator
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print("\n[INFO] Starting fine-tuning...")

    trainer.train()

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    os.makedirs(
        SAVE_DIR,
        exist_ok=True
    )

    trainer.save_model(
        SAVE_DIR
    )

    tokenizer.save_pretrained(
        SAVE_DIR
    )

    elapsed = (
        time.perf_counter() - start
    ) / 60

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)

    print(
        f"Model saved to: {os.path.abspath(SAVE_DIR)}"
    )

    print(
        f"Training time : {elapsed:.2f} minutes"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=500
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-5
    )

    args = parser.parse_args()

    train(
        max_train_samples=args.max_train_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )