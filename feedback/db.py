"""
Yerel SQLite geri bildirim deposu (feedback/feedback.db).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "feedback" / "feedback.db"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources TEXT NOT NULL DEFAULT '[]',
    model_name TEXT NOT NULL,
    rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    comment TEXT NOT NULL DEFAULT '',
    timestamp TEXT NOT NULL
);
"""


def normalize_rating(raw: Any) -> Optional[str]:
    """'up'/'down' veya '👍'/'👎' değerlerini normalize eder."""
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if val in ("up", "👍", "like", "positive", "1", "+1"):
        return "up"
    if val in ("down", "👎", "dislike", "negative", "-1"):
        return "down"
    return None


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.commit()


def save_feedback(
    question: str,
    answer: str,
    sources: List[str],
    model_name: str,
    rating: str,
    comment: str = "",
    timestamp: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    norm_rating = normalize_rating(rating)
    if norm_rating is None:
        raise ValueError("Geçersiz değerlendirme: 'up' veya 'down' olmalıdır.")

    ts = timestamp or datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    sources_json = json.dumps(list(sources or []), ensure_ascii=False)
    clean_comment = (comment or "").strip()

    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO feedback (question, answer, sources, model_name, rating, comment, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                question.strip(),
                answer.strip(),
                sources_json,
                (model_name or "unknown").strip(),
                norm_rating,
                clean_comment,
                ts,
            ),
        )
        conn.commit()
        row_id = cursor.lastrowid

    return {
        "id": row_id,
        "rating": norm_rating,
        "comment": clean_comment,
        "timestamp": ts,
    }


def update_feedback(
    feedback_id: int,
    rating: Optional[str] = None,
    comment: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> bool:
    updates = []
    params: List[Any] = []

    if rating is not None:
        norm_rating = normalize_rating(rating)
        if norm_rating is None:
            raise ValueError("Geçersiz değerlendirme: 'up' veya 'down' olmalıdır.")
        updates.append("rating = ?")
        params.append(norm_rating)

    if comment is not None:
        updates.append("comment = ?")
        params.append(comment.strip())

    if not updates:
        return False

    params.append(feedback_id)
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            f"UPDATE feedback SET {', '.join(updates)} WHERE id = ?",
            params,
        )
        conn.commit()
        return cursor.rowcount > 0


def fetch_all_feedback(db_path: Path | str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    path = Path(db_path)
    if not path.exists():
        return []
    init_db(path)
    with get_connection(path) as conn:
        rows = conn.execute(
            """
            SELECT id, question, answer, sources, model_name, rating, comment, timestamp
            FROM feedback
            ORDER BY id ASC
            """
        ).fetchall()

    items: List[Dict[str, Any]] = []
    for row in rows:
        try:
            parsed_sources = json.loads(row["sources"]) if row["sources"] else []
        except json.JSONDecodeError:
            parsed_sources = []
        items.append(
            {
                "id": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "sources": parsed_sources,
                "model_name": row["model_name"],
                "rating": row["rating"],
                "comment": row["comment"],
                "timestamp": row["timestamp"],
            }
        )
    return items
