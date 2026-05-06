import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_PATH = os.path.join(BASE_DIR, "data", "raw_dialogue.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "clean_dialogue.csv")
TRAIN_PATH = os.path.join(BASE_DIR, "data", "train.csv")
VAL_PATH = os.path.join(BASE_DIR, "data", "val.csv")
TEST_PATH = os.path.join(BASE_DIR, "data", "test.csv")


def clean_text(text):
    text = str(text)
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"Không tìm thấy file: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH, encoding="utf-8-sig")

    required_columns = ["question", "answer"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"File raw_dialogue.csv phải có cột: {col}")

    df["question"] = df["question"].apply(clean_text)
    df["answer"] = df["answer"].apply(clean_text)

    df = df.dropna()
    df = df.drop_duplicates()
    df = df[df["question"].str.len() > 1]
    df = df[df["answer"].str.len() > 1]

    os.makedirs(os.path.join(BASE_DIR, "data"), exist_ok=True)

    df.to_csv(CLEAN_PATH, index=False, encoding="utf-8-sig")

    if len(df) < 10:
        raise ValueError(
            f"Dataset hiện chỉ có {len(df)} dòng. "
            "Nên có ít nhất 10 dòng để chia train/val/test."
        )

    train_df, temp_df = train_test_split(
        df,
        test_size=0.3,
        random_state=42,
        shuffle=True
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=42,
        shuffle=True
    )

    train_df.to_csv(TRAIN_PATH, index=False, encoding="utf-8-sig")
    val_df.to_csv(VAL_PATH, index=False, encoding="utf-8-sig")
    test_df.to_csv(TEST_PATH, index=False, encoding="utf-8-sig")

    print("Clean data completed.")
    print(f"Raw file: {RAW_PATH}")
    print(f"Total samples: {len(df)}")
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"Saved: {CLEAN_PATH}")
    print(f"Saved: {TRAIN_PATH}")
    print(f"Saved: {VAL_PATH}")
    print(f"Saved: {TEST_PATH}")


if __name__ == "__main__":
    main()