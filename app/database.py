import sqlite3
from datetime import datetime
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "chat_history.db")


def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        feedback TEXT DEFAULT 'none',
        created_at TEXT NOT NULL
    )
    """)

    conn.commit()
    conn.close()


def save_chat(question, answer):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO chat_history (question, answer, feedback, created_at)
    VALUES (?, ?, ?, ?)
    """, (
        question,
        answer,
        "none",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


def get_history():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT id, question, answer, feedback, created_at
    FROM chat_history
    ORDER BY id DESC
    """)

    rows = cursor.fetchall()
    conn.close()
    return rows


def update_feedback(chat_id, feedback):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    UPDATE chat_history
    SET feedback = ?
    WHERE id = ?
    """, (feedback, chat_id))

    conn.commit()
    conn.close()


def delete_all_history():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_history")
    conn.commit()
    conn.close()