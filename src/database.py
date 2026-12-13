
import sqlite3
from pathlib import Path
from datetime import datetime

# Project's database location
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "bugpredict.db"


def get_connection():
    """Create a connection to the SQLite database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    """Create the predictions table if it does not exist."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            bug_description TEXT NOT NULL,
            predicted_severity TEXT NOT NULL,
            recommended_priority TEXT NOT NULL,
            confidence REAL,
            priority_reason TEXT,
            suggested_action TEXT,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def save_prediction(
    bug_description,
    predicted_severity,
    recommended_priority,
    confidence,
    priority_reason,
    suggested_action
):
    """Save one bug prediction in the database."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            bug_description,
            predicted_severity,
            recommended_priority,
            confidence,
            priority_reason,
            suggested_action,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        bug_description,
        predicted_severity,
        recommended_priority,
        confidence,
        priority_reason,
        suggested_action,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


def get_prediction_history():
    """Retrieve saved predictions, newest first."""
    conn = get_connection()

    cursor = conn.cursor()
    cursor.execute("""
        SELECT *
        FROM predictions
        ORDER BY prediction_id DESC
    """)

    records = cursor.fetchall()
    conn.close()

    return records
