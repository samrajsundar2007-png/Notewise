"""Optional local SQLite usage analytics (Bonus #3)."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "analytics.db"
_DB_LOCK = threading.Lock()


def _init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                question_preview TEXT NOT NULL,
                best_score REAL NOT NULL,
                declined INTEGER NOT NULL,
                threshold_blocked INTEGER NOT NULL,
                retrieval_time_s REAL NOT NULL,
                generation_time_s REAL NOT NULL,
                total_time_s REAL NOT NULL,
                total_tokens INTEGER NOT NULL,
                approx_cost_usd REAL NOT NULL
            )
            """
        )
        conn.commit()


def log_query(
    question: str,
    best_score: float,
    declined: bool,
    threshold_blocked: bool,
    retrieval_time_s: float,
    generation_time_s: float,
    total_time_s: float,
    total_tokens: int,
    approx_cost_usd: float,
) -> None:
    """Record one Q&A event to local SQLite without ever storing secrets."""
    try:
        with _DB_LOCK:
            _init_db()
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            preview = (question or "").strip()[:120]
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute(
                    """
                    INSERT INTO query_logs (
                        timestamp, question_preview, best_score, declined,
                        threshold_blocked, retrieval_time_s, generation_time_s,
                        total_time_s, total_tokens, approx_cost_usd
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        preview,
                        float(best_score),
                        1 if declined else 0,
                        1 if threshold_blocked else 0,
                        float(retrieval_time_s),
                        float(generation_time_s),
                        float(total_time_s),
                        int(total_tokens),
                        float(approx_cost_usd),
                    ),
                )
                conn.commit()
    except Exception:
        # Analytics is optional and must never break chat responses.
        pass


def get_summary_stats() -> dict:
    """Return aggregate usage stats for the Gradio analytics panel."""
    try:
        with _DB_LOCK:
            _init_db()
            with sqlite3.connect(DB_PATH) as conn:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*),
                        COALESCE(AVG(total_time_s), 0.0),
                        COALESCE(AVG(declined), 0.0),
                        COALESCE(SUM(total_tokens), 0),
                        COALESCE(SUM(approx_cost_usd), 0.0)
                    FROM query_logs
                    """
                ).fetchone()
        count = int(row[0] or 0)
        return {
            "total_questions": count,
            "avg_latency_s": float(row[1] or 0.0),
            "unanswered_share": float(row[2] or 0.0) * 100.0,
            "total_tokens": int(row[3] or 0),
            "total_cost_usd": float(row[4] or 0.0),
        }
    except Exception:
        return {
            "total_questions": 0,
            "avg_latency_s": 0.0,
            "unanswered_share": 0.0,
            "total_tokens": 0,
            "total_cost_usd": 0.0,
        }


def get_recent_queries(limit: int = 10) -> list[list]:
    """Return recent query log rows for display in a Gradio Dataframe."""
    try:
        with _DB_LOCK:
            _init_db()
            with sqlite3.connect(DB_PATH) as conn:
                rows = conn.execute(
                    """
                    SELECT timestamp, question_preview, ROUND(best_score, 3),
                           CASE WHEN declined = 1 THEN 'Yes' ELSE 'No' END,
                           ROUND(total_time_s, 2), total_tokens
                    FROM query_logs
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [list(r) for r in rows]
    except Exception:
        return []
