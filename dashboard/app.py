"""Live fraud alert dashboard: ``streamlit run dashboard/app.py``."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fraud_pipeline import monitoring

st.set_page_config(page_title="Fraud Detection", layout="wide")

ALERT_DB = os.environ.get("ALERT_DB", "data/alerts.sqlite")
REPORT_PATH = Path(os.environ.get("REPORT_PATH", "reports/evaluation.json"))
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LAYOUT = dict(
    paper_bgcolor="#ffffff",
    plot_bgcolor="#ffffff",
    font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=12, color=TEXT),
    hoverlabel=dict(bgcolor="#ffffff", font_color=TEXT, bordercolor=AXIS),
    margin=dict(l=8, r=16, t=40, b=8),
)


def styled(fig: go.Figure, title: str, height: int = 300) -> go.Figure:
    fig.update_layout(**LAYOUT, height=height, title=dict(text=title, font=dict(size=14, color=TEXT)))
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont_color=TEXT_SECONDARY)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickfont_color=TEXT_SECONDARY)
    return fig


def pct(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:.1%}"


st.title("Real-time Fraud Detection")
st.caption(
    "Simulated card transactions stream through Kafka, are scored by a gradient-boosted model with per-card "
    "behavioral features, and raise alerts. All data is synthetic; nothing here is a real cardholder."
)


@st.fragment(run_every=5)
def live_section() -> None:
    if not Path(ALERT_DB).exists():
        st.info("Waiting for the scorer to write its first results…")
        return
    conn = monitoring.connect(ALERT_DB)
    now = time.time()
    summary = monitoring.live_summary(conn, now)

    cols = st.columns(5)
    cols[0].metric("Transactions scored", f"{summary['scored']:,}")
    cols[1].metric("Alerts raised", f"{summary['flagged']:,}", help=f"Alert rate {pct(summary['alert_rate'])}")
    cols[2].metric("Live precision", pct(summary["precision"]), help="Share of alerts that were simulated fraud")
    cols[3].metric("Live recall", pct(summary["recall"]), help="Share of simulated fraud that raised an alert")
    cols[4].metric("Throughput (last 60s)", f"{summary['throughput_per_second']:.0f}/s")

    minutes = monitoring.per_minute(conn, now)
    left, right = st.columns(2)
    with left:
        fig = go.Figure(
            go.Bar(
                x=minutes.index,
                y=minutes["scored"],
                marker_color=BLUE,
                hovertemplate="%{x|%H:%M}: %{y:,} scored<extra></extra>",
            )
        )
        st.plotly_chart(styled(fig, "Transactions scored per minute", 260), use_container_width=True)
    with right:
        fig = go.Figure(
            go.Bar(
                x=minutes.index,
                y=minutes["alerts"],
                marker_color=ORANGE,
                hovertemplate="%{x|%H:%M}: %{y:,} alerts<extra></extra>",
            )
        )
        st.plotly_chart(styled(fig, "Alerts per minute", 260), use_container_width=True)

    st.subheader("Latest alerts")
    alerts = monitoring.recent_alerts(conn, limit=25)
    if alerts.empty:
        st.write("No alerts yet.")
    else:
        st.dataframe(
            alerts,
            use_container_width=True,
            hide_index=True,
            column_config={
                "event_time": "Time (simulated)",
                "card_id": "Card",
                "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
                "category": "Category",
                "score": st.column_config.NumberColumn("Score", format="%.3f"),
                "reasons": "Why it was flagged",
                "outcome": "Simulator label",
            },
        )
    conn.close()


live_section()

st.header("Offline evaluation")
if not REPORT_PATH.exists():
    st.info("Run `fraud-pipeline train` to produce the evaluation report.")
    st.stop()

report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
data = report["data"]
st.caption(
    f"{data['transactions']:,} simulated transactions from {data['cards']:,} cards over {data['simulated_days']:g} "
    f"days ({data['fraud_rate']:.2%} fraud). Split by time: train on the first 60%, tune each alert threshold on "
    f"the next 20%, measure once on the last 20% ({data['test_rows']:,} transactions, "
    f"{data['test_fraud_rows']} fraud). Deployed model: **{report['deployed_model'].replace('_', ' ')}**."
)

models = {m["model"]: m for m in report["models"]}
names = {"isolation_forest": "Isolation Forest (unsupervised)", "gradient_boosting": "Gradient boosting (supervised)"}
table = pd.DataFrame(
    [
        {
            "Model": names[m],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1": r["f1"],
            "PR-AUC": r["pr_auc"],
            "False positives": r["confusion"]["fp"],
            "Missed fraud": r["confusion"]["fn"],
        }
        for m, r in models.items()
    ]
)
st.dataframe(
    table.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "PR-AUC": "{:.3f}"}),
    use_container_width=True,
    hide_index=True,
)

left, right = st.columns(2)
with left:
    fig = go.Figure()
    for (model, result), color in zip(models.items(), (ORANGE, BLUE), strict=True):
        fig.add_trace(
            go.Scatter(
                x=result["pr_curve"]["recall"],
                y=result["pr_curve"]["precision"],
                name=names[model],
                line=dict(color=color, width=2),
                hovertemplate="recall %{x:.2f}, precision %{y:.2f}<extra></extra>",
            )
        )
    fig.update_layout(
        xaxis_title="Recall",
        yaxis_title="Precision",
        legend=dict(orientation="h", yanchor="bottom", y=-0.35, x=0, font_color=TEXT_SECONDARY),
    )
    st.plotly_chart(styled(fig, "Precision-recall curve (test set)", 360), use_container_width=True)
with right:
    rows = []
    for model, result in models.items():
        for kind, recall in result["recall_by_fraud_type"].items():
            rows.append({"Model": names[model], "Fraud pattern": kind.replace("_", " "), "Recall": recall})
    by_type = pd.DataFrame(rows).pivot(index="Fraud pattern", columns="Model", values="Recall")
    st.subheader("Recall by fraud pattern")
    st.dataframe(by_type.style.format("{:.1%}"), use_container_width=True)
    st.caption(
        "Isolation Forest never sees labels, so it is the fallback for patterns with no fraud history. "
        "Gradient boosting learns the known patterns from labeled examples."
    )

st.caption("Personal project for learning. Metrics are from simulated data and do not predict real-world results.")
