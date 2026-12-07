import json
from datetime import datetime

import joblib
import numpy as np
import pytest

from fraud_pipeline import cli
from fraud_pipeline.features import FeatureBuilder
from fraud_pipeline.generator import TransactionSimulator
from fraud_pipeline.model import (
    Detector,
    best_f1_threshold,
    build_dataset,
    evaluate,
    load_detector,
    run_training,
    time_split,
    train,
)
from fraud_pipeline.store import AlertStore, ScoredTxn
from fraud_pipeline.stream import Scorer


@pytest.fixture(scope="module")
def dataset():
    # A higher fraud rate than production gives the small test set enough fraud to tune thresholds on.
    return build_dataset(cards=300, days=20, seed=11, fraud_rate=0.01)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    directory = tmp_path_factory.mktemp("model")
    report = run_training(
        cards=300, days=20, seed=11, model_dir=directory, report_path=directory / "report.json", fraud_rate=0.01
    )
    return directory, report


def test_time_split_never_puts_future_rows_in_training(dataset):
    train_df, validation_df, test_df = time_split(dataset)
    assert len(train_df) + len(validation_df) + len(test_df) == len(dataset)
    assert train_df["timestamp"].max() <= validation_df["timestamp"].min()
    assert validation_df["timestamp"].max() <= test_df["timestamp"].min()


def test_best_f1_threshold_on_a_toy_problem():
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert best_f1_threshold(labels, scores) == pytest.approx(0.8)


def test_both_models_beat_chance_on_held_out_data(dataset):
    train_df, validation_df, test_df = time_split(dataset)
    detectors = train(train_df, validation_df, seed=0)
    fraud_rate = test_df["is_fraud"].mean()

    results = {d.name: evaluate(d, test_df) for d in detectors}
    assert set(results) == {"isolation_forest", "gradient_boosting"}
    for result in results.values():
        # Average precision of a random scorer equals the fraud rate.
        assert result["pr_auc"] > 5 * fraud_rate
        confusion = result["confusion"]
        assert sum(confusion.values()) == len(test_df)
        assert 0 <= result["precision"] <= 1 and 0 <= result["recall"] <= 1
    assert results["gradient_boosting"]["pr_auc"] >= results["isolation_forest"]["pr_auc"]


def test_training_writes_a_report_and_the_best_model(trained):
    directory, report = trained
    saved = json.loads((directory / "report.json").read_text())
    assert saved["deployed_model"] == max(saved["models"], key=lambda m: m["f1"])["model"]
    assert saved["data"]["train_rows"] > saved["data"]["test_rows"] > 0
    assert load_detector(directory).name == report["deployed_model"]


def test_loading_a_model_with_different_features_fails(tmp_path, trained):
    directory, _ = trained
    bundle = joblib.load(directory / "detector.joblib")
    bundle["features"] = ["something_else"]
    joblib.dump(bundle, tmp_path / "detector.joblib")
    with pytest.raises(RuntimeError, match="retrain"):
        load_detector(tmp_path)


def test_scorer_flags_and_explains(trained):
    directory, _ = trained
    scorer = Scorer(load_detector(directory), FeatureBuilder())
    transactions = list(TransactionSimulator(cards=300, fraud_rate=0.01, seed=5).stream(datetime(2026, 3, 1), 5))

    results = scorer.score_batch(transactions, now=123.0)

    assert len(results) == len(transactions)
    flagged = [r for r in results if r.flagged]
    assert flagged and all(r.reasons for r in flagged)
    assert all(not r.reasons for r in results if not r.flagged)
    caught = sum(r.is_fraud for r in flagged) / max(sum(r.is_fraud for r in results), 1)
    assert caught > 0.5
    assert scorer.score_batch([]) == []


def scored(txn_id, flagged=False, is_fraud=False, at=1.0):
    return ScoredTxn(txn_id, "c", "2026-01-01T00:00:00", at, 10.0, "grocery", 0.5, flagged, is_fraud, None, ["r"])


def test_store_ignores_redelivered_transactions_and_counts(tmp_path):
    store = AlertStore(tmp_path / "a.sqlite")
    assert store.save([scored("t1", flagged=True, is_fraud=True), scored("t2")]) == 2
    assert store.save([scored("t1", flagged=True, is_fraud=True)]) == 0  # Kafka redelivery
    assert store.counts() == {"scored": 2, "flagged": 1, "true_positives": 1, "fraud": 1}
    store.close()


def test_store_prunes_the_oldest_rows(tmp_path):
    store = AlertStore(tmp_path / "a.sqlite", keep_rows=3)
    store.save([scored(f"t{i}", at=float(i)) for i in range(10)])
    store.prune()
    assert store.counts()["scored"] == 3
    store.close()


def test_cli_train_if_missing_and_benchmark(trained, monkeypatch, capsys):
    directory, _ = trained
    monkeypatch.setenv("MODEL_DIR", str(directory))
    assert cli.main(["train", "--if-missing"]) == 0

    assert cli.main(["benchmark", "--events", "2000", "--batch-size", "250"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["events"] == 2000
    assert result["events_per_second"] > 0
    assert not (directory / "benchmark.sqlite").exists()


def test_detector_score_direction():
    class Stub:
        def predict_proba(self, x):
            return np.column_stack([1 - x[:, 0], x[:, 0]])

    detector = Detector("stub", Stub(), threshold=0.5)
    assert detector.flag(np.array([[0.2], [0.7]])).tolist() == [False, True]
