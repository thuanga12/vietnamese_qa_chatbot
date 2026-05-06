import pandas as pd


def history_to_dataframe(rows):
    return pd.DataFrame(
        rows,
        columns=["ID", "Question", "Answer", "Feedback", "Created At"]
    )


def calculate_basic_stats(df):
    total = len(df)

    if total == 0:
        return {
            "total_questions": 0,
            "good_feedback": 0,
            "bad_feedback": 0,
            "none_feedback": 0
        }

    return {
        "total_questions": total,
        "good_feedback": len(df[df["Feedback"] == "good"]),
        "bad_feedback": len(df[df["Feedback"] == "bad"]),
        "none_feedback": len(df[df["Feedback"] == "none"])
    }