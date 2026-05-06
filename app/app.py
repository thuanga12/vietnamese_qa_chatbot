import os
import sys

import pandas as pd
import streamlit as st

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)

sys.path.append(CURRENT_DIR)

from chatbot import generate_answer
from database import (
    init_db,
    save_chat,
    get_history,
    update_feedback,
    delete_all_history,
)
from visualization import history_to_dataframe, calculate_basic_stats


def read_csv_safe(file_path):
    """
    Đọc file CSV an toàn.
    Nếu file không tồn tại, file rỗng hoặc lỗi format thì trả về None.
    """
    if not os.path.exists(file_path):
        return None

    if os.path.getsize(file_path) == 0:
        return None

    try:
        return pd.read_csv(file_path)
    except pd.errors.EmptyDataError:
        return None
    except Exception as e:
        st.error(f"Lỗi khi đọc file {file_path}: {e}")
        return None


init_db()

st.set_page_config(
    page_title="Vietnamese QA Chatbot",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Vietnamese QA Chatbot using Fine-tuned T5")
st.write("Demo chatbot hỏi đáp tiếng Việt, có lưu lịch sử hội thoại bằng SQLite.")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Chatbot",
        "Lịch sử hội thoại",
        "Thống kê",
        "Evaluation",
    ]
)

# =========================
# TAB 1: CHATBOT
# =========================
with tab1:
    st.subheader("Hỏi đáp với chatbot")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_question = st.chat_input("Nhập câu hỏi tiếng Việt...")

    if user_question:
        with st.chat_message("user"):
            st.write(user_question)

        try:
            answer = generate_answer(user_question)
        except Exception as e:
            answer = f"Lỗi khi sinh câu trả lời: {e}"

        with st.chat_message("assistant"):
            st.write(answer)

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_question,
            }
        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

        save_chat(user_question, answer)

# =========================
# TAB 2: HISTORY
# =========================
with tab2:
    st.subheader("Lịch sử hội thoại")

    rows = get_history()

    if rows:
        df = history_to_dataframe(rows)
        st.dataframe(df, use_container_width=True)

        st.markdown("### Cập nhật feedback")

        chat_id = st.number_input(
            "Nhập ID câu trả lời",
            min_value=1,
            step=1,
        )

        feedback = st.selectbox(
            "Chọn feedback",
            ["good", "bad", "none"],
        )

        col_save, col_delete = st.columns(2)

        with col_save:
            if st.button("Lưu feedback"):
                update_feedback(chat_id, feedback)
                st.success("Đã lưu feedback. Hãy reload trang nếu bảng chưa cập nhật.")

        with col_delete:
            if st.button("Xóa toàn bộ lịch sử"):
                delete_all_history()
                st.warning("Đã xóa toàn bộ lịch sử.")
    else:
        st.info("Chưa có lịch sử hội thoại.")

# =========================
# TAB 3: STATISTICS
# =========================
with tab3:
    st.subheader("Dashboard thống kê")

    rows = get_history()

    if rows:
        df = history_to_dataframe(rows)
        stats = calculate_basic_stats(df)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Tổng câu hỏi", stats["total_questions"])
        col2.metric("Feedback tốt", stats["good_feedback"])
        col3.metric("Feedback chưa tốt", stats["bad_feedback"])
        col4.metric("Chưa đánh giá", stats["none_feedback"])

        st.markdown("### Biểu đồ feedback")
        feedback_count = df["Feedback"].value_counts()
        st.bar_chart(feedback_count)

        st.markdown("### Dữ liệu lịch sử")
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Chưa có dữ liệu thống kê.")

# =========================
# TAB 4: EVALUATION
# =========================
with tab4:
    st.subheader("Kết quả Evaluation")

    bleu_rouge_path = os.path.join(BASE_DIR, "results", "bleu_rouge_scores.csv")
    tuning_path = os.path.join(BASE_DIR, "results", "tuning_comparison.csv")
    prediction_path = os.path.join(BASE_DIR, "results", "test_predictions.csv")
    loss_curve_path = os.path.join(BASE_DIR, "results", "loss_curve.csv")

    score_df = read_csv_safe(bleu_rouge_path)
    tuning_df = read_csv_safe(tuning_path)
    pred_df = read_csv_safe(prediction_path)
    loss_df = read_csv_safe(loss_curve_path)

    if score_df is not None:
        st.markdown("### BLEU / ROUGE Scores")
        st.dataframe(score_df, use_container_width=True)
    else:
        st.warning("Chưa có file results/bleu_rouge_scores.csv hoặc file đang rỗng.")

    if tuning_df is not None:
        st.markdown("### Tuning Comparison")
        st.dataframe(tuning_df, use_container_width=True)

        numeric_cols = ["validation_loss", "bleu", "rouge_l"]
        existing_numeric_cols = [
            col for col in numeric_cols
            if col in tuning_df.columns
        ]

        if existing_numeric_cols and "config" in tuning_df.columns:
            chart_df = tuning_df[["config"] + existing_numeric_cols].copy()

            for col in existing_numeric_cols:
                chart_df[col] = pd.to_numeric(chart_df[col], errors="coerce")

            st.markdown("### Biểu đồ so sánh tuning")
            st.bar_chart(chart_df.set_index("config")[existing_numeric_cols])
    else:
        st.warning("Chưa có file results/tuning_comparison.csv hoặc file đang rỗng.")

    if loss_df is not None:
        st.markdown("### Loss Curve")
        st.dataframe(loss_df, use_container_width=True)

        chart_df = loss_df.copy()
        chart_df["step"] = range(1, len(chart_df) + 1)

        loss_columns = []
        if "train_loss" in chart_df.columns:
            chart_df["train_loss"] = pd.to_numeric(chart_df["train_loss"], errors="coerce")
            loss_columns.append("train_loss")

        if "eval_loss" in chart_df.columns:
            chart_df["eval_loss"] = pd.to_numeric(chart_df["eval_loss"], errors="coerce")
            loss_columns.append("eval_loss")

        if loss_columns:
            st.markdown("### Biểu đồ Loss")
            st.line_chart(chart_df.set_index("step")[loss_columns])
        else:
            st.info("File loss_curve.csv chưa có cột train_loss hoặc eval_loss.")
    else:
        st.warning("Chưa có file results/loss_curve.csv hoặc file đang rỗng.")

    if pred_df is not None:
        st.markdown("### Test Predictions")
        st.dataframe(pred_df, use_container_width=True)
    else:
        st.warning("Chưa có file results/test_predictions.csv hoặc file đang rỗng.")