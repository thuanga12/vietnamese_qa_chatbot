import os

import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_PATH = os.path.join(BASE_DIR, "data", "train.csv")
VAL_PATH = os.path.join(BASE_DIR, "data", "val.csv")

MODEL_OUTPUT_DIR = os.path.join(BASE_DIR, "model", "best_vit5_chatbot")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "model", "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "results", "logs")

# Dùng model nhẹ hơn để train local bằng CPU
MODEL_NAME = "t5-small"
MAX_INPUT_LENGTH = 48
MAX_TARGET_LENGTH = 48


def preprocess_function(examples, tokenizer):
    inputs = ["question: " + str(q) for q in examples["question"]]
    targets = [str(a) for a in examples["answer"]]

    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
    )

    labels = tokenizer(
        text_target=targets,
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
    )

    model_inputs["labels"] = labels["input_ids"]

    return model_inputs


def main():
    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(
            "Chưa có train.csv. Hãy chạy scripts/01_clean_data.py trước."
        )

    if not os.path.exists(VAL_PATH):
        raise FileNotFoundError(
            "Chưa có val.csv. Hãy chạy scripts/01_clean_data.py trước."
        )

    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
    val_df = pd.read_csv(VAL_PATH, encoding="utf-8-sig")

    print("Train samples:", len(train_df))
    print("Validation samples:", len(val_df))

    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)

    print("Loading tokenizer and model...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=False,
        legacy=True,
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    tokenized_train = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=train_dataset.column_names,
    )

    tokenized_val = val_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=val_dataset.column_names,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
    )

    training_args = Seq2SeqTrainingArguments(
    output_dir=CHECKPOINT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",

    learning_rate=5e-5,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    num_train_epochs=5,

    weight_decay=0.01,
    predict_with_generate=True,

    logging_dir=LOG_DIR,
    logging_steps=1,
    save_total_limit=1,
    report_to="none",

    fp16=False,
    dataloader_pin_memory=False,

    optim="adafactor",
)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("Start training...")
    trainer.train()

    print("Saving model...")
    trainer.save_model(MODEL_OUTPUT_DIR)
    tokenizer.save_pretrained(MODEL_OUTPUT_DIR)

    print("Training completed.")
    print(f"Model saved at: {MODEL_OUTPUT_DIR}")


if __name__ == "__main__":
    main()