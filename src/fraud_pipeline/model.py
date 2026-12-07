"""Train and evaluate two detectors on simulated history.

* Isolation Forest is unsupervised: it never sees labels and flags transactions that
  are easy to isolate from the rest. It needs no fraud history, which matters for a
  new product or a new fraud pattern.
* Gradient-boosted trees (scikit-learn's HistGradientBoostingClassifier, the same
  algorithm family as XGBoost) learn from labeled fraud.

The split is by time, never random: train on the first 60% of days, tune each model's
alert threshold on the next 20%, and report metrics once on the final 20%. That
mirrors production, where a model is always scoring transactions newer than anything
it trained on.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from fraud_pipeline.features import FEATURE_NAMES, FeatureBuilder
from fraud_pipeline.generator import TransactionSimulator

TRAIN_SHARE, VALIDATION_SHARE = 0.6, 0.2


@dataclass
class Detector:
    """A fitted model plus the alert threshold chosen on validation data."""

    name: str
    estimator: object
    threshold: float

    def score(self, features: np.ndarray) -> np.ndarray:
        """Higher means more suspicious, for both model types."""
        if isinstance(self.estimator, IsolationForest):
            return -self.estimator.score_samples(features)
        return self.estimator.predict_proba(features)[:, 1]

    def flag(self, features: np.ndarray) -> np.ndarray:
        return self.score(features) >= self.threshold


def build_dataset(
    cards: int, days: float, seed: int, fraud_rate: float = 0.0015, start: datetime = datetime(2026, 1, 1)
) -> pd.DataFrame:
    builder = FeatureBuilder()
    rows = []
    for txn in TransactionSimulator(cards=cards, fraud_rate=fraud_rate, seed=seed).stream(start, days):
        features = builder.transform(txn)
        features.update(timestamp=txn.timestamp, is_fraud=txn.is_fraud, fraud_type=txn.fraud_type)
        rows.append(features)
    return pd.DataFrame(rows)


def time_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rows are already in time order; cut by position so no future data leaks backwards."""
    n = len(data)
    a, b = int(n * TRAIN_SHARE), int(n * (TRAIN_SHARE + VALIDATION_SHARE))
    return data.iloc[:a], data.iloc[a:b], data.iloc[b:]


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # The last precision/recall point has no threshold.
    return float(thresholds[int(np.argmax(f1[:-1]))])


def train(train_df: pd.DataFrame, validation_df: pd.DataFrame, seed: int = 0) -> list[Detector]:
    x_train = train_df[list(FEATURE_NAMES)].to_numpy()
    y_train = train_df["is_fraud"].to_numpy()
    x_val = validation_df[list(FEATURE_NAMES)].to_numpy()
    y_val = validation_df["is_fraud"].to_numpy()

    forest = IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1)
    forest.fit(x_train)  # labels are deliberately not used

    # Fraud is rare, so weight it up to balance the classes during training.
    positive_weight = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)
    boosted = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed
    )
    boosted.fit(x_train, y_train, sample_weight=np.where(y_train, positive_weight, 1.0))

    detectors = []
    for name, estimator in (("isolation_forest", forest), ("gradient_boosting", boosted)):
        detector = Detector(name, estimator, threshold=0.0)
        detector.threshold = best_f1_threshold(y_val, detector.score(x_val))
        detectors.append(detector)
    return detectors


def evaluate(detector: Detector, test_df: pd.DataFrame) -> dict:
    x = test_df[list(FEATURE_NAMES)].to_numpy()
    y = test_df["is_fraud"].to_numpy()
    started = time.perf_counter()
    scores = detector.score(x)
    elapsed = time.perf_counter() - started
    flags = scores >= detector.threshold
    tn, fp, fn, tp = confusion_matrix(y, flags, labels=[False, True]).ravel()

    precision_curve, recall_curve, _ = precision_recall_curve(y, scores)
    step = max(len(precision_curve) // 200, 1)  # thin the curve for the report
    by_type = {
        kind: float(flags[(test_df["fraud_type"] == kind).to_numpy()].mean())
        for kind in sorted(test_df["fraud_type"].dropna().unique())
    }
    return {
        "model": detector.name,
        "threshold": detector.threshold,
        "precision": float(precision_score(y, flags, zero_division=0)),
        "recall": float(recall_score(y, flags)),
        "f1": float(f1_score(y, flags)),
        "pr_auc": float(average_precision_score(y, scores)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "recall_by_fraud_type": by_type,
        "batch_scoring_rows_per_second": float(len(x) / elapsed),
        "pr_curve": {
            "precision": precision_curve[::step].round(4).tolist(),
            "recall": recall_curve[::step].round(4).tolist(),
        },
    }


def run_training(
    cards: int, days: float, seed: int, model_dir: Path, report_path: Path, fraud_rate: float = 0.0015
) -> dict:
    """Alert thresholds are tuned on the validation slice, so it needs enough fraud cases to be stable."""
    data = build_dataset(cards, days, seed, fraud_rate)
    train_df, validation_df, test_df = time_split(data)
    detectors = train(train_df, validation_df, seed)
    results = [evaluate(d, test_df) for d in detectors]

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data": {
            "cards": cards,
            "simulated_days": days,
            "seed": seed,
            "fraud_episode_rate": fraud_rate,
            "transactions": len(data),
            "fraud_rate": float(data["is_fraud"].mean()),
            "validation_fraud_rows": int(validation_df["is_fraud"].sum()),
            "train_rows": len(train_df),
            "validation_rows": len(validation_df),
            "test_rows": len(test_df),
            "test_fraud_rows": int(test_df["is_fraud"].sum()),
        },
        "features": list(FEATURE_NAMES),
        "models": results,
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    best = max(detectors, key=lambda d: next(r["f1"] for r in results if r["model"] == d.name))
    joblib.dump({"detector": best, "features": list(FEATURE_NAMES)}, model_dir / "detector.joblib")
    report["deployed_model"] = best.name
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_detector(model_dir: Path) -> Detector:
    bundle = joblib.load(model_dir / "detector.joblib")
    if bundle["features"] != list(FEATURE_NAMES):
        raise RuntimeError("Model was trained on a different feature set; retrain with `fraud-pipeline train`.")
    return bundle["detector"]
