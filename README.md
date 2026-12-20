# Real-time Fraud Detection Pipeline

[![CI](https://github.com/sxp9387/fraud-detection-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/sxp9387/fraud-detection-pipeline/actions/workflows/ci.yml)

A personal project that streams simulated card transactions through Kafka, scores each one with a machine learning model, and raises explained alerts on a live dashboard. A simulator generates normal spending for 2,000 cards and injects three labeled fraud patterns. A scorer builds per-card behavioral features as events arrive and flags suspicious ones. Because the simulator knows the true labels, the dashboard can show live precision and recall next to the offline evaluation.

All data is synthetic. This is a learning project, not a production system, and the numbers below describe simulated data only.

![Dashboard](docs/dashboard.png)

## Features

- **Transaction simulator** with per-card home cities, spending habits and devices. It injects three fraud patterns: card testing (bursts of tiny online charges), account takeover (new device, gift cards and electronics) and stolen-card sprees (rapid in-person purchases far from home).
- **Streaming features** computed per card from its own history: 1-hour and 24-hour velocity, spend z-score, time since the last charge, distance and implied travel speed, new device, merchant risk and time of day. Training and live scoring share one `FeatureBuilder`, so the two can't drift apart.
- **Two models, compared honestly.** An unsupervised Isolation Forest and a supervised gradient-boosted tree model are trained on a time-ordered split. Each alert threshold is tuned on a validation slice, and the test slice is touched once.
- **Kafka pipeline.** Messages are keyed by card, so each card's events stay ordered on one partition. The scorer micro-batches, writes results, publishes alerts to a `fraud-alerts` topic, and only then commits offsets (at-least-once). Writes are idempotent on transaction id, so redelivered batches are not double counted. A message that can't be parsed goes to a `transactions-dlq` dead-letter topic instead of crashing the scorer.
- **Explained alerts**, for example "17 other charges in the last hour; high-risk merchant category".
- **Live dashboard** showing throughput, alert volume, latest alerts with reasons, live precision and recall, PR curves and recall by fraud pattern.

## Results (measured in this repo)

From `fraud-pipeline train` with the defaults: 272,747 simulated transactions (2,000 cards, 60 days, 0.74% fraud), split by time 60/20/20. The test slice holds 54,550 transactions, 416 of them fraud. The full report is in [`reports/evaluation.json`](reports/evaluation.json).

| Model | Precision | Recall | F1 | PR-AUC | False positives | Missed fraud |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest (unsupervised) | 0.641 | 0.776 | 0.702 | 0.728 | 181 | 93 |
| Gradient boosting (supervised, deployed) | 0.965 | 0.981 | 0.973 | 0.996 | 15 | 8 |

Recall by pattern for the deployed model: account takeover 100%, card testing 100%, stolen-card spree 92.9%.

Live check: I streamed 100,000 transactions from a simulator seed the model never trained on through the Docker stack. The alerts on that stream had precision 0.954 and recall 0.972.

Throughput, measured on my laptop:

| What | Result |
|---|---|
| Feature building + scoring + SQLite writes, in process, 500-event batches (`fraud-pipeline benchmark`, 100k events) | 16,302 events/s |
| Same, one event at a time (5k events) | 164 events/s |
| End to end through Kafka in Docker Desktop, one scorer, 100k-event backlog | 5,472 events/s |

The gap between batch and single-event scoring is why the scorer consumes in micro-batches.

Caveat: the simulator's fraud patterns are cleaner than real fraud, which is why the supervised model scores so high. The more useful finding is the relative one. Without labels, Isolation Forest catches account takeovers but misses a third of stolen-card sprees.

## Tech stack

Python 3.12, Apache Kafka 4.4 (KRaft, `apache/kafka-native`), confluent-kafka, scikit-learn (IsolationForest, HistGradientBoostingClassifier), pandas, NumPy, SQLite (WAL), Streamlit, Plotly, Docker Compose, pytest, Testcontainers, Ruff, GitHub Actions.

## Architecture

```mermaid
flowchart LR
    sim[Transaction simulator] -->|produce, key = card id| tx[(Kafka topic<br/>transactions)]
    tx --> scorer[Scorer<br/>FeatureBuilder + model]
    model[(models/detector.joblib)] --> scorer
    trainer[Trainer<br/>simulate history, train, evaluate] --> model
    trainer --> report[(evaluation.json)]
    scorer -->|flagged + reasons| alerts[(Kafka topic<br/>fraud-alerts)]
    scorer -->|all scored txns| db[(SQLite)]
    db --> dash[Streamlit dashboard]
    report --> dash
```

## Run it

You need Docker. No API keys are needed.

```bash
git clone https://github.com/sxp9387/fraud-detection-pipeline.git
cd fraud-detection-pipeline
docker compose up --build
```

On the first start, the trainer simulates history and trains the models (about 30 seconds). Then the producer starts streaming 50 transactions per second. Open <http://localhost:8501>. To change the rate, copy `.env.example` to `.env` and set `PRODUCER_RATE`.

Run without Docker (you still need a Kafka broker for `produce` and `score`):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dashboard,dev]"
fraud-pipeline train          # writes models/ and reports/evaluation.json
fraud-pipeline benchmark      # in-process throughput, no Kafka needed
fraud-pipeline produce        # KAFKA_BOOTSTRAP defaults to localhost:9092
fraud-pipeline score
streamlit run dashboard/app.py
```

## Tests

```bash
pytest --cov=fraud_pipeline        # 26 tests, 96% line coverage
pytest -m "not integration"        # skip the Kafka test if Docker isn't running
```

- The unit tests cover the simulator's fraud signatures, every feature (velocity windows, z-score warm-up, impossible travel), time-split leakage, threshold tuning, model loading, idempotent writes and pruning.
- The dashboard tests render the app headless with Streamlit's AppTest.
- The integration test starts a real Kafka broker in Testcontainers. It produces 3,000 events, scores them, and checks the alerts topic. It also checks that a restarted scorer finds its offsets already committed.

## Screenshots

`docs/dashboard.png` was captured from the running Docker stack. Add more views here, such as a scorer scaled to several replicas.

## What I learned

- **Evaluate on future data.** A random split leaks a card's later transactions into training. Splitting by time and tuning thresholds on a separate slice gave numbers I trust more.
- **Train/serve skew is easy to create.** Building features through one class for both the training set and the live stream removed a whole class of bugs.
- **Kafka's delivery guarantee shapes the storage layer.** Committing offsets after writes means a crash can replay a batch, so writes had to be idempotent. I found a real bug this way: transaction ids repeated across simulator seeds, and the store silently dropped a second run as duplicates.
- **Batching matters more than model speed.** The model scores over 700k rows/s in bulk, but one-at-a-time scoring managed 164 events/s. Micro-batching closed most of that gap.
- **Supervised and unsupervised models answer different questions.** Gradient boosting wins on known patterns. Isolation Forest is what you'd have on day one, before any fraud is labeled.

## License

MIT
