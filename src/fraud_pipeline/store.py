"""SQLite store the scorer writes and the dashboard reads.

Writes are keyed by transaction id with INSERT OR IGNORE, so a batch that Kafka
redelivers after a crash (at-least-once delivery) is not counted twice.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS scored (
    txn_id      TEXT PRIMARY KEY,
    card_id     TEXT NOT NULL,
    event_time  TEXT NOT NULL,
    scored_at   REAL NOT NULL,
    amount      REAL NOT NULL,
    category    TEXT NOT NULL,
    score       REAL NOT NULL,
    flagged     INTEGER NOT NULL,
    is_fraud    INTEGER NOT NULL,
    fraud_type  TEXT,
    reasons     TEXT
);
CREATE INDEX IF NOT EXISTS idx_scored_flagged ON scored (flagged, scored_at);
CREATE INDEX IF NOT EXISTS idx_scored_at ON scored (scored_at);
"""


@dataclass(frozen=True)
class ScoredTxn:
    txn_id: str
    card_id: str
    event_time: str
    scored_at: float
    amount: float
    category: str
    score: float
    flagged: bool
    is_fraud: bool
    fraud_type: str | None
    reasons: list[str]


class AlertStore:
    def __init__(self, path: Path | str, keep_rows: int = 500_000):
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        # WAL lets the dashboard read while the scorer writes.
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        self._keep_rows = keep_rows

    def save(self, rows: Iterable[ScoredTxn]) -> int:
        with self._conn:
            cursor = self._conn.executemany(
                "INSERT OR IGNORE INTO scored VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        r.txn_id,
                        r.card_id,
                        r.event_time,
                        r.scored_at,
                        r.amount,
                        r.category,
                        r.score,
                        int(r.flagged),
                        int(r.is_fraud),
                        r.fraud_type,
                        json.dumps(r.reasons) if r.flagged else None,
                    )
                    for r in rows
                ],
            )
            return cursor.rowcount

    def prune(self) -> None:
        """Keeps the newest ``keep_rows`` transactions so a long-running demo doesn't fill the disk."""
        with self._conn:
            # rowid follows insertion order; scored_at can't be used because a whole batch shares one value.
            self._conn.execute(
                "DELETE FROM scored WHERE rowid <= (SELECT max(rowid) FROM scored) - ?", (self._keep_rows,)
            )

    def counts(self) -> dict[str, int]:
        row = self._conn.execute(
            """
            SELECT count(*), coalesce(sum(flagged), 0), coalesce(sum(flagged AND is_fraud), 0),
                   coalesce(sum(is_fraud), 0)
              FROM scored
            """
        ).fetchone()
        return dict(zip(("scored", "flagged", "true_positives", "fraud"), row, strict=True))

    def close(self) -> None:
        self._conn.close()
