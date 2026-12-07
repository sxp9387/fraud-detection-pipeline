"""Per-card behavioral features, computed one transaction at a time.

The same ``FeatureBuilder`` runs during offline training and inside the streaming
scorer, so the model sees identically computed features in both places (no
training/serving skew). Each transaction's features use only that card's earlier
history, then the transaction is added to the history.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

from fraud_pipeline.generator import HIGH_RISK_CATEGORIES, Transaction

FEATURE_NAMES: tuple[str, ...] = (
    "log_amount",
    "amount_zscore",
    "txn_count_1h",
    "txn_count_24h",
    "amount_sum_1h",
    "minutes_since_last",
    "km_from_last",
    "implied_speed_kmh",
    "new_device",
    "is_online",
    "high_risk_category",
    "hour_sin",
    "hour_cos",
    "card_history_len",
)
# Until a card has this many transactions its spending baseline is too noisy to compare against.
MIN_HISTORY_FOR_ZSCORE = 5
NO_PREVIOUS_MINUTES = 7 * 24 * 60.0
EARTH_RADIUS_KM = 6371.0


@dataclass
class CardState:
    recent: deque[tuple[datetime, float]] = field(default_factory=deque)  # last 24 hours
    count: int = 0
    mean_log_amount: float = 0.0
    m2_log_amount: float = 0.0  # Welford running sum of squared deviations
    devices: set[str] = field(default_factory=set)
    last_time: datetime | None = None
    last_location: tuple[float, float] | None = None


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


class FeatureBuilder:
    def __init__(self) -> None:
        self._cards: dict[str, CardState] = {}

    def transform(self, txn: Transaction) -> dict[str, float]:
        """Features for ``txn`` from the card's history so far, then records ``txn`` in that history."""
        state = self._cards.setdefault(txn.card_id, CardState())
        features = self._features(state, txn)
        self._update(state, txn)
        return features

    def _features(self, state: CardState, txn: Transaction) -> dict[str, float]:
        while state.recent and (txn.timestamp - state.recent[0][0]).total_seconds() > 24 * 3600:
            state.recent.popleft()
        last_hour = [amount for when, amount in state.recent if (txn.timestamp - when).total_seconds() <= 3600]

        log_amount = math.log1p(txn.amount)
        if state.count >= MIN_HISTORY_FOR_ZSCORE:
            std = math.sqrt(state.m2_log_amount / (state.count - 1)) or 1e-6
            zscore = (log_amount - state.mean_log_amount) / max(std, 0.1)
        else:
            zscore = 0.0

        if state.last_time is None:
            minutes = NO_PREVIOUS_MINUTES
            km = 0.0
        else:
            minutes = max((txn.timestamp - state.last_time).total_seconds() / 60, 0.0)
            km = haversine_km(state.last_location, (txn.lat, txn.lon))
        # Floor the time gap at one minute so back-to-back charges don't divide by zero.
        speed = km / max(minutes / 60, 1 / 60)

        hour = txn.timestamp.hour + txn.timestamp.minute / 60
        return {
            "log_amount": log_amount,
            "amount_zscore": zscore,
            "txn_count_1h": float(len(last_hour)),
            "txn_count_24h": float(len(state.recent)),
            "amount_sum_1h": float(sum(last_hour)),
            "minutes_since_last": minutes,
            "km_from_last": km,
            "implied_speed_kmh": speed,
            "new_device": float(state.count > 0 and txn.device_id not in state.devices),
            "is_online": float(txn.channel == "online"),
            "high_risk_category": float(txn.category in HIGH_RISK_CATEGORIES),
            "hour_sin": math.sin(2 * math.pi * hour / 24),
            "hour_cos": math.cos(2 * math.pi * hour / 24),
            "card_history_len": float(min(state.count, 200)),
        }

    @staticmethod
    def _update(state: CardState, txn: Transaction) -> None:
        log_amount = math.log1p(txn.amount)
        state.count += 1
        delta = log_amount - state.mean_log_amount
        state.mean_log_amount += delta / state.count
        state.m2_log_amount += delta * (log_amount - state.mean_log_amount)
        state.recent.append((txn.timestamp, txn.amount))
        state.devices.add(txn.device_id)
        state.last_time = txn.timestamp
        state.last_location = (txn.lat, txn.lon)


def explain(features: dict[str, float]) -> list[str]:
    """Plain-language reasons an analyst can act on, listed for alerted transactions."""
    reasons = []
    if features["new_device"]:
        reasons.append("new device for this card")
    if features["txn_count_1h"] >= 4:
        reasons.append(f"{int(features['txn_count_1h'])} other charges in the last hour")
    if features["amount_zscore"] >= 3:
        reasons.append(f"amount {features['amount_zscore']:.1f} std devs above this card's usual")
    if features["implied_speed_kmh"] >= 900:
        reasons.append(f"{features['km_from_last']:,.0f} km from the previous charge (impossible travel)")
    if features["high_risk_category"]:
        reasons.append("high-risk merchant category")
    return reasons or ["unusual combination of features"]
