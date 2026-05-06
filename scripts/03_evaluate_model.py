import os
import pandas as pd
import evaluate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_PATH = os.path.join(BASE_DIR, "data", "test.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "best_vit5_chatbot")

RESULT_DIR = os.path.join(BASE_DIR, "results")
SCORE_PATH = os.path.join(RESULT_DIR, "bleu_rouge_scores.csv")
PREDICTION_PATH = os.path.join(RESULT_DIR, "test_predictions.csv")


def generate_answer(question, tokenizer, model):
    input_text = "question: " + str(question).strip()

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=64,
        truncation=True
    )

    outputs = model.generate(
        **inputs,
        max_length=64,
        num_beams=3,
        early_stopping=True,
        no_repeat_ngram_size=3,
        repetition_penalty=1.5
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = answer.replace("▁", " ")
    answer = " ".join(answer.split())

    return answer


def main():
    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError("Chưa có test.csv. Hãy chạy scripts/01_clean_data.py trước.")

    if not os.path.exists(MODEL_PATH) or not os.listdir(MODEL_PATH):
        raise FileNotFoundError("Chưa có model. Hãy chạy scripts/02_train_model.py trước.")

    os.makedirs(RESULT_DIR, exist_ok=True)

    test_df = pd.read_csv(TEST_PATH, encoding="utf-8-sig")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        use_fast=False,
        legacy=True
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)

    predictions = []
    references = []

    for _, row in test_df.iterrows():
        question = row["question"]
        reference = str(row["answer"])

        prediction = generate_answer(question, tokenizer, model)

        predictions.append(prediction)
        references.append(reference)

    pred_df = test_df.copy()
    pred_df["predicted_answer"] = predictions
    pred_df.to_csv(PREDICTION_PATH, index=False, encoding="utf-8-sig")

    bleu_metric = evaluate.load("sacrebleu")
    rouge_metric = evaluate.load("rouge")

    bleu_result = bleu_metric.compute(
        predictions=predictions,
        references=[[ref] for ref in references]
    )

    rouge_result = rouge_metric.compute(
        predictions=predictions,
        references=references
    )

    score_df = pd.DataFrame([
        {"metric": "BLEU", "score": bleu_result["score"]},
        {"metric": "ROUGE-1", "score": rouge_result["rouge1"]},
        {"metric": "ROUGE-2", "score": rouge_result["rouge2"]},
        {"metric": "ROUGE-L", "score": rouge_result["rougeL"]},
    ])

    score_df.to_csv(SCORE_PATH, index=False, encoding="utf-8-sig")

    print("Evaluation completed.")
    print(score_df)
    print(f"Saved: {SCORE_PATH}")
    print(f"Saved: {PREDICTION_PATH}")


if __name__ == "__main__":
    main()