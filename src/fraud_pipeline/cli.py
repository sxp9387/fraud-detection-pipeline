"""Command line entry point: ``fraud-pipeline train | produce | score | benchmark``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from fraud_pipeline.features import FeatureBuilder
from fraud_pipeline.generator import TransactionSimulator
from fraud_pipeline.model import load_detector, run_training
from fraud_pipeline.store import AlertStore
from fraud_pipeline.stream import Scorer, ensure_topics, run_producer, run_scorer

log = logging.getLogger("fraud_pipeline")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def benchmark(model_dir: Path, events: int, batch_size: int, seed: int) -> dict:
    """Measures in-process throughput of feature building + scoring + SQLite writes, without Kafka."""
    stream = TransactionSimulator(cards=2_000, seed=seed).stream(datetime(2026, 6, 1), days=30)
    transactions = [txn for _, txn in zip(range(events), stream, strict=False)]
    scorer = Scorer(load_detector(model_dir), FeatureBuilder())
    store_path = model_dir / "benchmark.sqlite"
    store_path.unlink(missing_ok=True)
    store = AlertStore(store_path)

    started = time.perf_counter()
    for i in range(0, len(transactions), batch_size):
        store.save(scorer.score_batch(transactions[i : i + batch_size]))
    elapsed = time.perf_counter() - started
    store.close()
    for suffix in ("", "-wal", "-shm"):
        Path(f"{store_path}{suffix}").unlink(missing_ok=True)
    return {
        "events": len(transactions),
        "batch_size": batch_size,
        "seconds": round(elapsed, 3),
        "events_per_second": round(len(transactions) / elapsed),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fraud-pipeline", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="simulate history, train both models, write the evaluation report")
    train.add_argument("--cards", type=int, default=2_000)
    train.add_argument("--days", type=float, default=60)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--fraud-rate", type=float, default=0.0015, help="chance a transaction starts a fraud episode")
    train.add_argument("--if-missing", action="store_true", help="skip if a trained model already exists")

    produce = commands.add_parser("produce", help="stream simulated transactions into Kafka")
    produce.add_argument("--rate", type=float, default=float(_env("PRODUCER_RATE", "50")))
    produce.add_argument("--cards", type=int, default=2_000)
    produce.add_argument("--seed", type=int, default=2026, help="differs from training so live data is unseen")
    produce.add_argument("--days", type=float, default=365)
    produce.add_argument("--max-events", type=int)

    commands.add_parser("score", help="consume transactions, score them, store and publish alerts")

    bench = commands.add_parser("benchmark", help="measure scoring throughput without Kafka")
    bench.add_argument("--events", type=int, default=100_000)
    bench.add_argument("--batch-size", type=int, default=500)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    model_dir = Path(_env("MODEL_DIR", "models"))
    report_path = Path(_env("REPORT_PATH", "reports/evaluation.json"))
    bootstrap = _env("KAFKA_BOOTSTRAP", "localhost:9092")

    if args.command == "train":
        if args.if_missing and (model_dir / "detector.joblib").exists():
            log.info("Model already trained in %s", model_dir)
            return 0
        report = run_training(args.cards, args.days, args.seed, model_dir, report_path, args.fraud_rate)
        for model in report["models"]:
            log.info(
                "%s: precision %.3f recall %.3f f1 %.3f pr_auc %.3f",
                model["model"],
                model["precision"],
                model["recall"],
                model["f1"],
                model["pr_auc"],
            )
        log.info("Deployed %s; report written to %s", report["deployed_model"], report_path)
    elif args.command == "produce":
        ensure_topics(bootstrap)
        run_producer(bootstrap, args.rate, args.cards, args.seed, datetime(2026, 6, 1), args.days, args.max_events)
    elif args.command == "score":
        ensure_topics(bootstrap)
        store = AlertStore(Path(_env("ALERT_DB", "data/alerts.sqlite")))
        run_scorer(bootstrap, Scorer(load_detector(model_dir), FeatureBuilder()), store)
    else:
        print(json.dumps(benchmark(model_dir, args.events, args.batch_size, seed=99), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
