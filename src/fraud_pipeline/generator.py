"""Simulated card transactions with labeled fraud.

Each card has a home city, a typical spend level, a few usual merchant categories,
a usual device and active hours. Legitimate activity follows those habits. Fraud is
injected as three patterns that card networks commonly report:

* card_testing: a burst of tiny online charges to check that a stolen number works,
  followed by one large purchase.
* account_takeover: a login from a new device in another city, then a high-value
  online purchase in a resale-friendly category.
* stolen_card_spree: several in-person purchases in quick succession, far from home.

Every event carries ``is_fraud`` and ``fraud_type`` so models can be evaluated. The
scorer never uses these fields to make decisions.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

import numpy as np

CITIES: dict[str, tuple[float, float]] = {
    "Dallas": (32.78, -96.80),
    "Houston": (29.76, -95.37),
    "Austin": (30.27, -97.74),
    "Chicago": (41.88, -87.63),
    "New York": (40.71, -74.01),
    "Boston": (42.36, -71.06),
    "Denver": (39.74, -104.99),
    "Seattle": (47.61, -122.33),
    "Miami": (25.76, -80.19),
    "Los Angeles": (34.05, -118.24),
}
FOREIGN_CITIES: dict[str, tuple[float, float]] = {
    "Lagos": (6.52, 3.38),
    "Bucharest": (44.43, 26.10),
    "Manila": (14.60, 120.98),
    "Sao Paulo": (-23.55, -46.63),
}
CATEGORIES = (
    "grocery",
    "restaurant",
    "fuel",
    "pharmacy",
    "retail",
    "travel",
    "entertainment",
    "electronics",
    "jewelry",
    "gift_cards",
)
HIGH_RISK_CATEGORIES = frozenset({"electronics", "jewelry", "gift_cards"})
FRAUD_TYPES = ("card_testing", "account_takeover", "stolen_card_spree")


@dataclass(frozen=True)
class Transaction:
    txn_id: str
    card_id: str
    timestamp: datetime
    amount: float
    merchant_id: str
    category: str
    channel: str  # "pos" (in person) or "online"
    lat: float
    lon: float
    device_id: str
    is_fraud: bool
    fraud_type: str | None

    def to_message(self) -> dict:
        message = asdict(self)
        message["timestamp"] = self.timestamp.isoformat()
        return message

    @classmethod
    def from_message(cls, message: dict) -> Transaction:
        return cls(**{**message, "timestamp": datetime.fromisoformat(message["timestamp"])})


@dataclass(frozen=True)
class CardProfile:
    card_id: str
    home: tuple[float, float]
    spend_median: float
    categories: tuple[str, ...]
    device_id: str
    active_hours: tuple[int, int]
    daily_rate: float


class TransactionSimulator:
    def __init__(self, cards: int = 2_000, fraud_rate: float = 0.0015, seed: int = 7):
        """``fraud_rate`` is the chance that any given legitimate transaction is followed by a fraud episode."""
        self._rng = np.random.default_rng(seed)
        self._seed = seed
        self._fraud_rate = fraud_rate
        self._sequence = 0
        self.cards = [self._make_card(i) for i in range(cards)]
        self._by_id = {card.card_id: card for card in self.cards}

    def _make_card(self, index: int) -> CardProfile:
        rng = self._rng
        city = list(CITIES.values())[rng.integers(len(CITIES))]
        start = int(rng.integers(6, 11))
        return CardProfile(
            card_id=f"card-{index:05d}",
            home=(city[0] + rng.normal(0, 0.05), city[1] + rng.normal(0, 0.05)),
            spend_median=float(rng.lognormal(3.4, 0.5)),  # median spend around $30
            categories=tuple(rng.choice(CATEGORIES[:7], size=3, replace=False)),
            device_id=f"dev-{index:05d}-a",
            active_hours=(start, start + int(rng.integers(10, 15))),
            daily_rate=float(rng.uniform(0.5, 4.0)),
        )

    def stream(self, start: datetime, days: float) -> Iterator[Transaction]:
        """Yields transactions in timestamp order across all cards.

        Generates one simulated day at a time, so memory stays flat however long it runs.
        Fraud episodes that start late in a day carry over into the next one.
        """
        end = start + timedelta(days=days)
        queue: list[tuple[datetime, int, Transaction]] = []
        day = start
        while day < end:
            day_end = min(day + timedelta(days=1), end)
            for card in self.cards:
                for txn in self._legit_between(card, day, day_end):
                    heapq.heappush(queue, (txn.timestamp, self._sequence, txn))
            while queue and queue[0][0] < day_end:
                _, _, txn = heapq.heappop(queue)
                yield txn
                if not txn.is_fraud and self._rng.random() < self._fraud_rate:
                    for fraud in self._fraud_episode(self._by_id[txn.card_id], txn.timestamp):
                        if fraud.timestamp < end:
                            heapq.heappush(queue, (fraud.timestamp, self._sequence, fraud))
            day = day_end

    def _legit_between(self, card: CardProfile, start: datetime, end: datetime) -> Iterator[Transaction]:
        rng = self._rng
        span_days = (end - start).total_seconds() / 86_400
        midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
        for _ in range(rng.poisson(card.daily_rate * span_days)):
            hour = float(rng.uniform(*card.active_hours) % 24)
            when = midnight + timedelta(hours=hour)
            if when < start:
                when += timedelta(days=1)
            if start <= when < end:
                yield self._legit(card, when)

    def _legit(self, card: CardProfile, when: datetime) -> Transaction:
        rng = self._rng
        travelling = rng.random() < 0.02
        location = list(CITIES.values())[rng.integers(len(CITIES))] if travelling else card.home
        category = str(rng.choice(card.categories)) if rng.random() < 0.9 else str(rng.choice(CATEGORIES))
        online = rng.random() < 0.25
        return self._txn(
            card,
            when,
            amount=card.spend_median * float(rng.lognormal(0, 0.6)),
            category=category,
            channel="online" if online else "pos",
            location=self._jitter(location),
            # People occasionally buy on a new phone or laptop.
            device=card.device_id if rng.random() < 0.97 else f"{card.card_id}-new-{rng.integers(1_000_000)}",
            fraud_type=None,
        )

    def _fraud_episode(self, card: CardProfile, after: datetime) -> list[Transaction]:
        rng = self._rng
        kind = FRAUD_TYPES[rng.integers(len(FRAUD_TYPES))]
        when = after + timedelta(minutes=float(rng.uniform(5, 240)))
        events: list[Transaction] = []

        if kind == "card_testing":
            device = f"fraud-dev-{rng.integers(1_000_000)}"
            location = self._jitter(list(FOREIGN_CITIES.values())[rng.integers(len(FOREIGN_CITIES))])
            for _ in range(int(rng.integers(4, 12))):
                events.append(
                    self._txn(card, when, float(rng.uniform(0.5, 4.0)), "gift_cards", "online", location, device, kind)
                )
                when += timedelta(seconds=float(rng.uniform(10, 90)))
            events.append(
                self._txn(card, when, float(rng.uniform(300, 1500)), "electronics", "online", location, device, kind)
            )
        elif kind == "account_takeover":
            device = f"fraud-dev-{rng.integers(1_000_000)}"
            location = self._jitter(list(CITIES.values())[rng.integers(len(CITIES))])
            for _ in range(int(rng.integers(1, 3))):
                category = str(rng.choice(sorted(HIGH_RISK_CATEGORIES)))
                amount = card.spend_median * float(rng.uniform(8, 40))
                events.append(self._txn(card, when, amount, category, "online", location, device, kind))
                when += timedelta(minutes=float(rng.uniform(2, 30)))
        else:
            city = list(CITIES.values())[rng.integers(len(CITIES))]
            for _ in range(int(rng.integers(3, 7))):
                category = str(rng.choice(["electronics", "jewelry", "retail", "fuel"]))
                amount = card.spend_median * float(rng.uniform(3, 15))
                events.append(self._txn(card, when, amount, category, "pos", self._jitter(city), card.device_id, kind))
                when += timedelta(minutes=float(rng.uniform(3, 25)))
        return events

    def _txn(self, card, when, amount, category, channel, location, device, fraud_type) -> Transaction:
        self._sequence += 1
        return Transaction(
            # The seed is part of the id: two simulator runs must never reuse ids, or the store would
            # treat the second run's transactions as redeliveries and drop them.
            txn_id=f"txn-{self._seed}-{self._sequence:09d}",
            card_id=card.card_id,
            timestamp=when,
            amount=round(max(amount, 0.5), 2),
            merchant_id=f"m-{category}-{self._rng.integers(500):03d}",
            category=category,
            channel=channel,
            lat=round(location[0], 4),
            lon=round(location[1], 4),
            device_id=device,
            is_fraud=fraud_type is not None,
            fraud_type=fraud_type,
        )

    def _jitter(self, location: tuple[float, float]) -> tuple[float, float]:
        return (location[0] + self._rng.normal(0, 0.03), location[1] + self._rng.normal(0, 0.03))
