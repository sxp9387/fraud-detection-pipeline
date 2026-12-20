"""Kafka producer and the streaming scorer.

Messages are keyed by card id. Kafka keeps each key on one partition and preserves
order within a partition, so every transaction for a card reaches the same scorer
in the order it happened. That is what keeps per-card features (velocity, last
location, known devices) correct when the scorer is scaled out.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from confluent_kafka import Consumer, KafkaError, Producer
from confluent_kafka.admin import AdminClient, NewTopic

from fraud_pipeline.features import FEATURE_NAMES, FeatureBuilder, explain
from fraud_pipeline.generator import Transaction, TransactionSimulator
from fraud_pipeline.model import Detector
from fraud_pipeline.store import AlertStore, ScoredTxn

TRANSACTIONS_TOPIC = "transactions"
ALERTS_TOPIC = "fraud-alerts"
DEAD_LETTER_TOPIC = "transactions-dlq"
log = logging.getLogger(__name__)


def ensure_topics(bootstrap: str, partitions: int = 3, timeout: float = 30) -> None:
    admin = AdminClient({"bootstrap.servers": bootstrap})
    existing = set(admin.list_topics(timeout=timeout).topics)
    missing = [
        NewTopic(topic, num_partitions=partitions, replication_factor=1)
        for topic in (TRANSACTIONS_TOPIC, ALERTS_TOPIC, DEAD_LETTER_TOPIC)
        if topic not in existing
    ]
    for topic, future in admin.create_topics(missing).items() if missing else []:
        try:
            future.result()
        except Exception as exc:  # another process may have created it first
            if "TOPIC_ALREADY_EXISTS" not in str(exc):
                raise
        log.info("Created topic %s", topic)


def run_producer(
    bootstrap: str,
    rate: float,
    cards: int,
    seed: int,
    start: datetime,
    days: float,
    max_events: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Replays simulated transactions into Kafka at about ``rate`` events per second."""
    producer = Producer({"bootstrap.servers": bootstrap, "linger.ms": 20, "enable.idempotence": True})
    sent = 0
    interval = 1 / rate if rate > 0 else 0
    next_send = time.monotonic()
    for txn in TransactionSimulator(cards=cards, seed=seed).stream(start, days):
        producer.produce(TRANSACTIONS_TOPIC, key=txn.card_id, value=json.dumps(txn.to_message()))
        producer.poll(0)
        sent += 1
        if max_events and sent >= max_events:
            break
        if interval:
            next_send += interval
            delay = next_send - time.monotonic()
            if delay > 0:
                sleep(delay)
    producer.flush(30)
    log.info("Produced %d transactions", sent)
    return sent


@dataclass
class Scorer:
    """Feature building and scoring for a batch of transactions. Knows nothing about Kafka."""

    detector: Detector
    features: FeatureBuilder

    def score_batch(self, transactions: list[Transaction], now: float | None = None) -> list[ScoredTxn]:
        if not transactions:
            return []
        rows = [self.features.transform(txn) for txn in transactions]
        matrix = np.array([[row[name] for name in FEATURE_NAMES] for row in rows])
        scores = self.detector.score(matrix)
        scored_at = time.time() if now is None else now
        return [
            ScoredTxn(
                txn_id=txn.txn_id,
                card_id=txn.card_id,
                event_time=txn.timestamp.isoformat(),
                scored_at=scored_at,
                amount=txn.amount,
                category=txn.category,
                score=float(score),
                flagged=bool(score >= self.detector.threshold),
                is_fraud=txn.is_fraud,
                fraud_type=txn.fraud_type,
                reasons=explain(row) if score >= self.detector.threshold else [],
            )
            for txn, row, score in zip(transactions, rows, scores, strict=True)
        ]


def run_scorer(
    bootstrap: str,
    scorer: Scorer,
    store: AlertStore,
    group_id: str = "fraud-scorer",
    batch_size: int = 500,
    max_messages: int | None = None,
    idle_timeout: float | None = None,
) -> int:
    """Consume, score, store, publish alerts, then commit offsets (at-least-once).

    A message that can't be parsed into a Transaction goes to the dead-letter topic with the
    error in a header, and its offset is committed like any other. Without that, one bad
    message would crash the scorer, and every restart would crash on it again.

    Returns the number of transactions processed. ``max_messages`` and ``idle_timeout``
    let tests and benchmarks stop the otherwise endless loop.
    """
    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    alerts = Producer({"bootstrap.servers": bootstrap, "linger.ms": 20})
    consumer.subscribe([TRANSACTIONS_TOPIC])
    processed = 0
    last_message = time.monotonic()
    try:
        while max_messages is None or processed < max_messages:
            messages = consumer.consume(num_messages=batch_size, timeout=1.0)
            batch = []
            dead_letters = 0
            for message in messages:
                if message.error():
                    if message.error().code() != KafkaError._PARTITION_EOF:
                        log.error("Kafka error: %s", message.error())
                    continue
                try:
                    batch.append(Transaction.from_message(json.loads(message.value())))
                except (ValueError, KeyError, TypeError) as exc:
                    log.warning(
                        "Unreadable message at %s[%d]@%d sent to %s: %s",
                        message.topic(),
                        message.partition(),
                        message.offset(),
                        DEAD_LETTER_TOPIC,
                        exc,
                    )
                    alerts.produce(
                        DEAD_LETTER_TOPIC,
                        key=message.key(),
                        value=message.value(),
                        headers={"error": f"{type(exc).__name__}: {exc}"},
                    )
                    dead_letters += 1
            if not batch and not dead_letters:
                if idle_timeout is not None and time.monotonic() - last_message > idle_timeout:
                    break
                continue
            last_message = time.monotonic()

            results = scorer.score_batch(batch)
            store.save(results)
            for result in results:
                if result.flagged:
                    alert = {
                        "txn_id": result.txn_id,
                        "card_id": result.card_id,
                        "amount": result.amount,
                        "score": result.score,
                        "reasons": result.reasons,
                    }
                    alerts.produce(ALERTS_TOPIC, key=result.card_id, value=json.dumps(alert))
            alerts.poll(0)
            # Commit only after results are stored, so a crash replays the batch instead of losing it.
            consumer.commit(asynchronous=False)
            processed += len(batch)
            if processed % 50_000 < len(batch):
                store.prune()
    finally:
        alerts.flush(10)
        consumer.close()
    return processed
