"""Produce -> Kafka -> score -> store + alerts topic, against a real single-node broker."""

import json
import socket
from datetime import datetime

import pytest
from confluent_kafka import Consumer, Producer
from testcontainers.core.container import DockerContainer
from testcontainers.core.wait_strategies import LogMessageWaitStrategy

from fraud_pipeline.features import FeatureBuilder
from fraud_pipeline.model import load_detector, run_training
from fraud_pipeline.store import AlertStore
from fraud_pipeline.stream import (
    ALERTS_TOPIC,
    DEAD_LETTER_TOPIC,
    TRANSACTIONS_TOPIC,
    Scorer,
    ensure_topics,
    run_producer,
    run_scorer,
)

pytestmark = pytest.mark.integration

KAFKA_IMAGE = "apache/kafka-native:4.4.0"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def bootstrap():
    # Kafka hands clients the advertised address, so it must match the host port before startup.
    port = free_port()
    container = (
        DockerContainer(KAFKA_IMAGE)
        .with_bind_ports(9092, port)
        .with_env("KAFKA_NODE_ID", "1")
        .with_env("KAFKA_PROCESS_ROLES", "broker,controller")
        .with_env("KAFKA_LISTENERS", "PLAINTEXT://:9092,CONTROLLER://:9093")
        .with_env("KAFKA_ADVERTISED_LISTENERS", f"PLAINTEXT://localhost:{port}")
        .with_env("KAFKA_CONTROLLER_LISTENER_NAMES", "CONTROLLER")
        .with_env("KAFKA_LISTENER_SECURITY_PROTOCOL_MAP", "CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT")
        .with_env("KAFKA_CONTROLLER_QUORUM_VOTERS", "1@localhost:9093")
        .with_env("KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR", "1")
        .with_env("KAFKA_TRANSACTION_STATE_LOG_REPLICATION_FACTOR", "1")
        .with_env("KAFKA_TRANSACTION_STATE_LOG_MIN_ISR", "1")
        .with_env("KAFKA_GROUP_INITIAL_REBALANCE_DELAY_MS", "0")
        .waiting_for(LogMessageWaitStrategy("Kafka Server started").with_startup_timeout(90))
    )
    with container:
        yield f"localhost:{port}"


@pytest.fixture(scope="module")
def detector(tmp_path_factory):
    directory = tmp_path_factory.mktemp("model")
    run_training(cards=300, days=20, seed=11, model_dir=directory, report_path=directory / "r.json", fraud_rate=0.01)
    return load_detector(directory)


def test_transactions_flow_through_kafka_into_alerts(bootstrap, detector, tmp_path):
    ensure_topics(bootstrap, partitions=3)
    ensure_topics(bootstrap, partitions=3)  # idempotent

    sent = run_producer(bootstrap, rate=0, cards=300, seed=5, start=datetime(2026, 3, 1), days=10, max_events=3_000)
    store = AlertStore(tmp_path / "alerts.sqlite")
    processed = run_scorer(
        bootstrap, Scorer(detector, FeatureBuilder()), store, group_id="it-scorer", max_messages=sent, idle_timeout=15
    )

    assert sent == 3_000
    assert processed == sent
    counts = store.counts()
    assert counts["scored"] == sent
    assert counts["flagged"] > 0

    alerts = Consumer({"bootstrap.servers": bootstrap, "group.id": "it-alert-reader", "auto.offset.reset": "earliest"})
    alerts.subscribe([ALERTS_TOPIC])
    received = []
    for _ in range(30):
        message = alerts.poll(1.0)
        if message is not None and not message.error():
            received.append(json.loads(message.value()))
        if len(received) == counts["flagged"]:
            break
    alerts.close()
    assert len(received) == counts["flagged"]
    assert all(alert["reasons"] for alert in received)

    # Offsets were committed: a restarted scorer in the same group has nothing to redo.
    again = run_scorer(
        bootstrap, Scorer(detector, FeatureBuilder()), store, group_id="it-scorer", max_messages=1, idle_timeout=5
    )
    assert again == 0
    store.close()


def test_unreadable_messages_go_to_the_dead_letter_topic(bootstrap, detector, tmp_path):
    ensure_topics(bootstrap, partitions=3)
    producer = Producer({"bootstrap.servers": bootstrap})
    producer.produce(TRANSACTIONS_TOPIC, key="card-bad-1", value=b"not json")
    producer.produce(TRANSACTIONS_TOPIC, key="card-bad-2", value=json.dumps({"txn_id": "missing-fields"}))
    producer.flush(10)
    sent = run_producer(bootstrap, rate=0, cards=50, seed=8, start=datetime(2026, 4, 1), days=1, max_events=100)

    store = AlertStore(tmp_path / "alerts.sqlite")
    processed = run_scorer(
        bootstrap, Scorer(detector, FeatureBuilder()), store, group_id="it-dlq-scorer", idle_timeout=10
    )

    # The scorer survived both bad messages and scored the good ones after them. The topic is
    # shared with the other test in this module, so it may also hold that test's transactions.
    assert processed >= sent
    assert store.counts()["scored"] == processed

    dead = Consumer({"bootstrap.servers": bootstrap, "group.id": "it-dlq-reader", "auto.offset.reset": "earliest"})
    dead.subscribe([DEAD_LETTER_TOPIC])
    received = []
    for _ in range(30):
        message = dead.poll(1.0)
        if message is not None and not message.error():
            received.append(message)
        if len(received) == 2:
            break
    dead.close()
    assert sorted(m.key() for m in received) == [b"card-bad-1", b"card-bad-2"]
    errors = [dict(m.headers())["error"].decode() for m in received]
    assert any(error.startswith("JSONDecodeError") for error in errors)
    assert any(error.startswith("KeyError") for error in errors)

    # The bad offsets were committed too, so a restart doesn't dead-letter them again.
    again = run_scorer(
        bootstrap, Scorer(detector, FeatureBuilder()), store, group_id="it-dlq-scorer", max_messages=1, idle_timeout=5
    )
    assert again == 0
    store.close()
