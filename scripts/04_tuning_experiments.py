import os
import shutil

import evaluate
import pandas as pd
import torch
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
TEST_PATH = os.path.join(BASE_DIR, "data", "test.csv")

RESULT_DIR = os.path.join(BASE_DIR, "results")
TUNING_RESULT_PATH = os.path.join(RESULT_DIR, "tuning_comparison.csv")
LOSS_CURVE_PATH = os.path.join(RESULT_DIR, "loss_curve.csv")

MODEL_BASE_DIR = os.path.join(BASE_DIR, "model")
BEST_MODEL_DIR = os.path.join(MODEL_BASE_DIR, "best_vit5_chatbot")

MODEL_NAME = "t5-small"

MAX_INPUT_LENGTH = 48
MAX_TARGET_LENGTH = 48


EXPERIMENTS = [
    {
        "config": "C1",
        "learning_rate": 1e-4,
        "batch_size": 1,
        "epochs": 3,
    },
    {
        "config": "C2",
        "learning_rate": 5e-5,
        "batch_size": 1,
        "epochs": 3,
    },
    {
        "config": "C3",
        "learning_rate": 3e-5,
        "batch_size": 1,
        "epochs": 3,
    },
]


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


def generate_answer(question, tokenizer, model, device):
    input_text = "question: " + str(question).strip()

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=MAX_TARGET_LENGTH,
            num_beams=3,
            early_stopping=True,
            no_repeat_ngram_size=3,
            repetition_penalty=1.5,
        )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = answer.replace("▁", " ")
    answer = " ".join(answer.split())

    return answer


def evaluate_model(model_dir, test_df, device):
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        use_fast=False,
        legacy=True,
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    predictions = []
    references = []

    for _, row in test_df.iterrows():
        question = row["question"]
        reference = str(row["answer"])

        prediction = generate_answer(question, tokenizer, model, device)

        predictions.append(prediction)
        references.append(reference)

    bleu_metric = evaluate.load("sacrebleu")
    rouge_metric = evaluate.load("rouge")

    bleu_result = bleu_metric.compute(
        predictions=predictions,
        references=[[ref] for ref in references],
    )

    rouge_result = rouge_metric.compute(
        predictions=predictions,
        references=references,
    )

    return {
        "bleu": bleu_result["score"],
        "rouge_1": rouge_result["rouge1"],
        "rouge_2": rouge_result["rouge2"],
        "rouge_l": rouge_result["rougeL"],
    }


def extract_loss_logs(trainer_state_log_history, config_name):
    rows = []

    for item in trainer_state_log_history:
        row = {"config": config_name}

        if "epoch" in item:
            row["epoch"] = item["epoch"]
        else:
            row["epoch"] = None

        if "loss" in item:
            row["train_loss"] = item["loss"]
        else:
            row["train_loss"] = None

        if "eval_loss" in item:
            row["eval_loss"] = item["eval_loss"]
        else:
            row["eval_loss"] = None

        if row["train_loss"] is not None or row["eval_loss"] is not None:
            rows.append(row)

    return rows


def train_one_experiment(exp, train_dataset, val_dataset, test_df, device):
    config_name = exp["config"]
    learning_rate = exp["learning_rate"]
    batch_size = exp["batch_size"]
    epochs = exp["epochs"]

    print("=" * 80)
    print(f"Start experiment {config_name}")
    print(f"LR={learning_rate}, Batch={batch_size}, Epochs={epochs}")
    print("=" * 80)

    output_dir = os.path.join(MODEL_BASE_DIR, f"tuning_{config_name}")
    checkpoint_dir = os.path.join(MODEL_BASE_DIR, f"checkpoints_{config_name}")
    log_dir = os.path.join(RESULT_DIR, f"logs_{config_name}")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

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
        output_dir=checkpoint_dir,
        eval_strategy="epoch",
        save_strategy="epoch",

        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,

        weight_decay=0.01,
        predict_with_generate=True,

        logging_dir=log_dir,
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

    trainer.train()

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    eval_scores = evaluate_model(output_dir, test_df, device)

    eval_loss = None
    for item in reversed(trainer.state.log_history):
        if "eval_loss" in item:
            eval_loss = item["eval_loss"]
            break

    loss_rows = extract_loss_logs(trainer.state.log_history, config_name)

    result = {
        "config": config_name,
        "model": MODEL_NAME,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs": epochs,
        "validation_loss": eval_loss,
        "bleu": eval_scores["bleu"],
        "rouge_1": eval_scores["rouge_1"],
        "rouge_2": eval_scores["rouge_2"],
        "rouge_l": eval_scores["rouge_l"],
        "model_dir": output_dir,
    }

    print(f"Finished {config_name}")
    print(result)

    return result, loss_rows


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(MODEL_BASE_DIR, exist_ok=True)

    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError("Chưa có train.csv. Hãy chạy scripts/01_clean_data.py trước.")
    if not os.path.exists(VAL_PATH):
        raise FileNotFoundError("Chưa có val.csv. Hãy chạy scripts/01_clean_data.py trước.")
    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError("Chưa có test.csv. Hãy chạy scripts/01_clean_data.py trước.")

    train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
    val_df = pd.read_csv(VAL_PATH, encoding="utf-8-sig")
    test_df = pd.read_csv(TEST_PATH, encoding="utf-8-sig")

    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    all_results = []
    all_loss_rows = []

    for exp in EXPERIMENTS:
        result, loss_rows = train_one_experiment(
            exp=exp,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_df=test_df,
            device=device,
        )

        all_results.append(result)
        all_loss_rows.extend(loss_rows)

    result_df = pd.DataFrame(all_results)

    # Chọn model tốt nhất theo ROUGE-L, nếu bằng nhau thì xét BLEU
    result_df = result_df.sort_values(
        by=["rouge_l", "bleu"],
        ascending=False,
    )

    best_model_dir = result_df.iloc[0]["model_dir"]

    if os.path.exists(BEST_MODEL_DIR):
        shutil.rmtree(BEST_MODEL_DIR)

    shutil.copytree(best_model_dir, BEST_MODEL_DIR)

    result_df["is_best"] = result_df["model_dir"] == best_model_dir

    result_df.to_csv(TUNING_RESULT_PATH, index=False, encoding="utf-8-sig")

    loss_df = pd.DataFrame(all_loss_rows)
    loss_df.to_csv(LOSS_CURVE_PATH, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("Tuning completed.")
    print("Best model:", best_model_dir)
    print("Saved best model to:", BEST_MODEL_DIR)
    print("Saved tuning result:", TUNING_RESULT_PATH)
    print("Saved loss curve:", LOSS_CURVE_PATH)
    print("=" * 80)


if __name__ == "__main__":
    main()