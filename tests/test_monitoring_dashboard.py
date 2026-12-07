import json
import math
from pathlib import Path

import pandas as pd
import pytest

from fraud_pipeline import monitoring
from fraud_pipeline.store import AlertStore, ScoredTxn

NOW = 1_800_000_000.0  # a fixed wall-clock instant


def row(txn_id, at, flagged=False, is_fraud=False, kind=None):
    reasons = ["new device for this card"] if flagged else []
    return ScoredTxn(
        txn_id, "card-1", "2026-06-01T10:00:00", at, 42.0, "electronics", 0.9, flagged, is_fraud, kind, reasons
    )


@pytest.fixture
def store_path(tmp_path):
    path = tmp_path / "alerts.sqlite"
    store = AlertStore(path)
    store.save(
        [
            row("t1", NOW - 30, flagged=True, is_fraud=True, kind="card_testing"),
            row("t2", NOW - 20, flagged=True),  # false positive
            row("t3", NOW - 10, is_fraud=True, kind="account_takeover"),  # missed
            row("t4", NOW - 300),
        ]
    )
    store.close()
    return path


def test_live_summary_against_simulator_labels(store_path):
    conn = monitoring.connect(str(store_path))
    summary = monitoring.live_summary(conn, NOW)
    assert summary["scored"] == 4
    assert summary["flagged"] == 2
    assert summary["precision"] == 0.5
    assert summary["recall"] == 0.5
    assert summary["throughput_per_second"] == pytest.approx(3 / 60)


def test_live_summary_with_no_alerts_is_undefined_not_zero(tmp_path):
    store = AlertStore(tmp_path / "a.sqlite")
    store.save([row("t1", NOW)])
    store.close()
    summary = monitoring.live_summary(monitoring.connect(str(tmp_path / "a.sqlite")), NOW)
    assert math.isnan(summary["precision"])
    assert math.isnan(summary["recall"])


def test_per_minute_fills_empty_minutes(store_path):
    frame = monitoring.per_minute(monitoring.connect(str(store_path)), NOW, minutes=10)
    assert len(frame) == 10
    assert frame["scored"].sum() == 4
    assert frame["alerts"].sum() == 2
    assert frame.index[-1] == pd.Timestamp(int(NOW // 60) * 60, unit="s", tz="UTC")


def test_recent_alerts_are_newest_first_with_readable_outcomes(store_path):
    alerts = monitoring.recent_alerts(monitoring.connect(str(store_path)))
    assert alerts["outcome"].tolist() == ["False positive", "Fraud (card testing)"]
    assert alerts["reasons"].iloc[0] == "new device for this card"


def test_dashboard_is_read_only(store_path):
    conn = monitoring.connect(str(store_path))
    with pytest.raises(Exception, match="readonly"):
        conn.execute("DELETE FROM scored")


st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parents[1] / "dashboard" / "app.py")


def test_dashboard_renders_live_and_offline_sections(store_path, tmp_path, monkeypatch):
    report = {
        "deployed_model": "gradient_boosting",
        "data": {
            "transactions": 1000,
            "cards": 10,
            "simulated_days": 5,
            "fraud_rate": 0.01,
            "test_rows": 200,
            "test_fraud_rows": 2,
        },
        "models": [
            {
                "model": name,
                "precision": 0.9,
                "recall": 0.8,
                "f1": 0.85,
                "pr_auc": 0.9,
                "confusion": {"tn": 1, "fp": 1, "fn": 1, "tp": 1},
                "recall_by_fraud_type": {"card_testing": 1.0},
                "pr_curve": {"precision": [1, 0.5], "recall": [0, 1]},
            }
            for name in ("isolation_forest", "gradient_boosting")
        ],
    }
    report_path = tmp_path / "evaluation.json"
    report_path.write_text(json.dumps(report))
    monkeypatch.setenv("ALERT_DB", str(store_path))
    monkeypatch.setenv("REPORT_PATH", str(report_path))

    app = AppTest.from_file(APP, default_timeout=60)
    app.run()

    assert not app.exception
    assert [m.label for m in app.metric][:2] == ["Transactions scored", "Alerts raised"]
    assert app.metric[0].value == "4"
    assert app.metric[2].value == "50.0%"
    assert [h.value for h in app.header] == ["Offline evaluation"]
    assert len(app.get("plotly_chart")) == 3


def test_dashboard_waits_for_the_scorer(tmp_path, monkeypatch):
    monkeypatch.setenv("ALERT_DB", str(tmp_path / "missing.sqlite"))
    monkeypatch.setenv("REPORT_PATH", str(tmp_path / "missing.json"))
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception
    assert "Waiting for the scorer" in app.info[0].value
