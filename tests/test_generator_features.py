import itertools
from datetime import datetime, timedelta

import pytest

from fraud_pipeline.features import FEATURE_NAMES, FeatureBuilder, explain, haversine_km
from fraud_pipeline.generator import CITIES, HIGH_RISK_CATEGORIES, Transaction, TransactionSimulator

START = datetime(2026, 1, 1)


def txn(card="c1", minutes=0.0, amount=25.0, lat=32.78, lon=-96.80, device="d1", channel="pos", category="grocery"):
    return Transaction(
        txn_id=f"t-{minutes}",
        card_id=card,
        timestamp=START + timedelta(minutes=minutes),
        amount=amount,
        merchant_id="m",
        category=category,
        channel=channel,
        lat=lat,
        lon=lon,
        device_id=device,
        is_fraud=False,
        fraud_type=None,
    )


@pytest.fixture(scope="module")
def sample():
    return list(TransactionSimulator(cards=300, fraud_rate=0.01, seed=3).stream(START, days=10))


def test_stream_is_time_ordered_repeatable_and_labeled(sample):
    assert all(a.timestamp <= b.timestamp for a, b in itertools.pairwise(sample))
    assert all(START <= t.timestamp < START + timedelta(days=10) for t in sample)
    again = list(TransactionSimulator(cards=300, fraud_rate=0.01, seed=3).stream(START, days=10))
    assert [t.txn_id for t in again] == [t.txn_id for t in sample]
    assert len({t.txn_id for t in sample}) == len(sample)
    other_seed = TransactionSimulator(cards=300, fraud_rate=0.01, seed=4).stream(START, days=1)
    assert not {t.txn_id for t in other_seed} & {t.txn_id for t in sample}

    fraud = [t for t in sample if t.is_fraud]
    assert {t.fraud_type for t in fraud} == {"card_testing", "account_takeover", "stolen_card_spree"}
    assert all(t.fraud_type is None for t in sample if not t.is_fraud)


def test_fraud_patterns_have_their_signatures(sample):
    testing = [t for t in sample if t.fraud_type == "card_testing"]
    assert sum(t.amount < 5 for t in testing) > len(testing) / 2
    assert all(t.channel == "online" for t in testing)

    takeover = [t for t in sample if t.fraud_type == "account_takeover"]
    assert all(t.category in HIGH_RISK_CATEGORIES and t.device_id.startswith("fraud-dev") for t in takeover)

    spree = [t for t in sample if t.fraud_type == "stolen_card_spree"]
    assert all(t.channel == "pos" for t in spree)


def test_messages_round_trip_through_json():
    original = txn(minutes=5)
    assert Transaction.from_message(original.to_message()) == original


def test_haversine_matches_a_known_distance():
    # Dallas to Houston is about 362 km in a straight line.
    assert haversine_km(CITIES["Dallas"], CITIES["Houston"]) == pytest.approx(362, abs=5)


def test_velocity_counts_only_the_cards_own_recent_history():
    builder = FeatureBuilder()
    for minute in (0, 10, 20, 30):
        builder.transform(txn(minutes=minute))
    builder.transform(txn(card="other", minutes=35))

    features = builder.transform(txn(minutes=40))
    assert features["txn_count_1h"] == 4
    assert features["amount_sum_1h"] == 100
    assert features["minutes_since_last"] == 10

    later = builder.transform(txn(minutes=40 + 25 * 60))  # more than 24 hours after the first five
    assert later["txn_count_24h"] == 0
    assert set(later) == set(FEATURE_NAMES)


def test_amount_zscore_waits_for_enough_history():
    builder = FeatureBuilder()
    for i in range(4):
        assert builder.transform(txn(minutes=i * 600, amount=20 + i))["amount_zscore"] == 0
    builder.transform(txn(minutes=3000, amount=22))
    spike = builder.transform(txn(minutes=3600, amount=900))
    assert spike["amount_zscore"] > 3


def test_new_device_and_impossible_travel():
    builder = FeatureBuilder()
    first = builder.transform(txn(minutes=0))
    assert first["new_device"] == 0  # a card's first device is not "new"

    lagos = builder.transform(txn(minutes=30, lat=6.52, lon=3.38, device="d2", channel="online"))
    assert lagos["new_device"] == 1
    assert lagos["km_from_last"] > 10_000
    assert lagos["implied_speed_kmh"] > 900
    assert lagos["is_online"] == 1


def test_explain_lists_actionable_reasons():
    builder = FeatureBuilder()
    builder.transform(txn(minutes=0))
    features = builder.transform(txn(minutes=5, lat=6.52, lon=3.38, device="d9", category="gift_cards"))
    reasons = explain(features)
    assert "new device for this card" in reasons
    assert any("impossible travel" in r for r in reasons)
    assert "high-risk merchant category" in reasons
    assert explain(dict.fromkeys(FEATURE_NAMES, 0.0)) == ["unusual combination of features"]
