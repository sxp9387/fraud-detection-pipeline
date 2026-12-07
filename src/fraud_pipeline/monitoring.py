"""Read-side queries over the alert store, used by the dashboard."""

from __future__ import annotations

import json
import sqlite3

import pandas as pd


def connect(path: str) -> sqlite3.Connection:
    # Read-only URI so the dashboard can never modify what the scorer wrote.
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)


def live_summary(conn: sqlite3.Connection, now: float, window_seconds: int = 60) -> dict[str, float]:
    """Totals plus precision and recall against the simulator's labels.

    Labels are only available because the data is simulated; a real system would
    learn outcomes later from chargebacks and analyst reviews.
    """
    scored, flagged, true_positive, fraud, recent = conn.execute(
        """
        SELECT count(*), coalesce(sum(flagged), 0), coalesce(sum(flagged AND is_fraud), 0),
               coalesce(sum(is_fraud), 0), coalesce(sum(scored_at >= ?), 0)
          FROM scored
        """,
        (now - window_seconds,),
    ).fetchone()
    return {
        "scored": scored,
        "flagged": flagged,
        "alert_rate": flagged / scored if scored else 0.0,
        "precision": true_positive / flagged if flagged else float("nan"),
        "recall": true_positive / fraud if fraud else float("nan"),
        "throughput_per_second": recent / window_seconds,
    }


def per_minute(conn: sqlite3.Connection, now: float, minutes: int = 30) -> pd.DataFrame:
    """Transactions scored and alerts raised per wall-clock minute, including empty minutes."""
    rows = conn.execute(
        """
        SELECT CAST(scored_at / 60 AS INTEGER) AS minute, count(*), sum(flagged)
          FROM scored WHERE scored_at >= ? GROUP BY minute
        """,
        (now - minutes * 60,),
    ).fetchall()
    counts = {minute: (scored, flagged) for minute, scored, flagged in rows}
    current = int(now // 60)
    index = range(current - minutes + 1, current + 1)
    frame = pd.DataFrame(
        [(m, *counts.get(m, (0, 0))) for m in index], columns=["minute", "scored", "alerts"]
    ).set_index("minute")
    frame.index = pd.to_datetime(frame.index * 60, unit="s", utc=True)
    return frame


def recent_alerts(conn: sqlite3.Connection, limit: int = 50) -> pd.DataFrame:
    rows = conn.execute(
        """
        SELECT event_time, card_id, amount, category, score, reasons, is_fraud, fraud_type
          FROM scored WHERE flagged ORDER BY rowid DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    frame = pd.DataFrame(
        rows, columns=["event_time", "card_id", "amount", "category", "score", "reasons", "is_fraud", "fraud_type"]
    )
    frame["event_time"] = pd.to_datetime(frame["event_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    frame["reasons"] = frame["reasons"].map(lambda r: "; ".join(json.loads(r)) if r else "")
    frame["outcome"] = [
        f"Fraud ({kind.replace('_', ' ')})" if is_fraud else "False positive"
        for is_fraud, kind in zip(frame["is_fraud"], frame["fraud_type"], strict=True)
    ]
    return frame.drop(columns=["is_fraud", "fraud_type"])
