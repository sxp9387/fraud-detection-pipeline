# syntax=docker/dockerfile:1
FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src src
RUN pip install ".[dashboard]"

COPY dashboard dashboard
COPY .streamlit .streamlit

RUN useradd --system --no-create-home fraud && mkdir -p /models /data && chown fraud /models /data
USER fraud
ENV MODEL_DIR=/models REPORT_PATH=/models/evaluation.json ALERT_DB=/data/alerts.sqlite

CMD ["fraud-pipeline", "--help"]
