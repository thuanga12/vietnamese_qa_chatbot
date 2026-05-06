import os
import difflib

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LOCAL_MODEL_PATH = os.path.join(BASE_DIR, "model", "best_vit5_chatbot")
DATASET_PATH = os.path.join(BASE_DIR, "data", "clean_dialogue.csv")

PRETRAINED_MODEL_NAME = "t5-small"

tokenizer = None
model = None
qa_data = None

device = "cuda" if torch.cuda.is_available() else "cpu"


def normalize_text(text):
    text = str(text).lower().strip()
    text = " ".join(text.split())
    return text


def load_qa_data():
    global qa_data

    if qa_data is not None:
        return qa_data

    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
        df["question_norm"] = df["question"].apply(normalize_text)
        qa_data = df
    else:
        qa_data = pd.DataFrame(columns=["question", "answer", "question_norm"])

    return qa_data


def find_answer_from_dataset(question, threshold=0.65):
    df = load_qa_data()

    if df.empty:
        return None

    question_norm = normalize_text(question)

    # Ưu tiên nếu câu hỏi trùng hoàn toàn
    exact_match = df[df["question_norm"] == question_norm]
    if not exact_match.empty:
        return exact_match.iloc[0]["answer"]

    # Nếu không trùng, tìm câu gần giống nhất
    questions = df["question_norm"].tolist()
    best_matches = difflib.get_close_matches(
        question_norm,
        questions,
        n=1,
        cutoff=threshold
    )

    if best_matches:
        best_question = best_matches[0]
        answer = df[df["question_norm"] == best_question].iloc[0]["answer"]
        return answer

    return None


def get_model_path():
    if os.path.exists(LOCAL_MODEL_PATH) and os.listdir(LOCAL_MODEL_PATH):
        return LOCAL_MODEL_PATH

    return PRETRAINED_MODEL_NAME


def load_chatbot_model():
    global tokenizer, model

    if tokenizer is not None and model is not None:
        return tokenizer, model

    model_path = get_model_path()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=False,
        legacy=True,
        trust_remote_code=True
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    model.to(device)
    model.eval()

    return tokenizer, model


def generate_by_model(question):
    tokenizer, model = load_chatbot_model()

    input_text = "question: " + question.strip()

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=64,
        truncation=True
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=64,
            min_length=5,
            num_beams=3,
            do_sample=False,
            early_stopping=True,
            no_repeat_ngram_size=3,
            repetition_penalty=1.5
        )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = answer.replace("▁", " ")
    answer = " ".join(answer.split())

    return answer


def generate_answer(question):
    # Bước 1: tìm câu trả lời trong dataset nếu câu hỏi gần giống
    dataset_answer = find_answer_from_dataset(question)

    if dataset_answer is not None:
        return dataset_answer

    # Bước 2: nếu không có trong dataset thì dùng model sinh
    model_answer = generate_by_model(question)

    return model_answer