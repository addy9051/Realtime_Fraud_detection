"""Tests for the feature engineering layer (Phase 2)."""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from src.features.transaction_features import (
    compute_amount_features,
    compute_structuring_features,
    compute_balance_anomaly_features,
)
from src.features.graph_features import (
    build_transaction_graph,
    compute_centrality_features,
    compute_community_features,
    compute_neighbourhood_features,
    extract_all_graph_features,
    merge_graph_features_with_transactions,
)
from src.features.behavioural_features import (
    compute_temporal_features,
    compute_geo_risk_features,
    compute_recency_features,
)
from src.features.geo_risk_data import (
    get_country_risk_score,
    is_high_risk_jurisdiction,
    get_risk_category,
    list_all_high_risk_countries,
)
from src.features.imbalance import (
    compute_class_weights,
    print_class_distribution,
    get_stratified_sample,
)


# ── Helper ──────────────────────────────────────────────────────────

def _make_sample_df(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Create a sample transaction DataFrame for testing."""
    np.random.seed(seed)
    base_time = datetime(2024, 6, 1, 10, 0, 0)

    senders = [f"C{i:04d}" for i in range(20)]
    receivers = [f"M{i:04d}" for i in range(15)]

    records = []
    for i in range(n):
        sender = senders[i % len(senders)]
        receiver = receivers[i % len(receivers)]
        amount = float(np.random.lognormal(mean=7, sigma=1.5))
        old_bal = float(np.random.uniform(5000, 500000))
        records.append({
            "step": i // 10,
            "transaction_type": np.random.choice(["CASH_IN", "CASH_OUT", "TRANSFER", "PAYMENT"]),
            "amount": round(amount, 2),
            "sender_id": sender,
            "receiver_id": receiver,
            "sender_old_balance": round(old_bal, 2),
            "sender_new_balance": round(max(0, old_bal - amount), 2),
            "receiver_old_balance": round(float(np.random.uniform(0, 100000)), 2),
            "receiver_new_balance": round(float(np.random.uniform(0, 200000)), 2),
            "is_fraud": 1 if i < int(n * 0.05) else 0,
            "is_flagged_fraud": 0,
            "timestamp": base_time + timedelta(hours=i // 10, minutes=i % 60),
        })

    return pd.DataFrame(records)


# ── Transaction Feature Tests ───────────────────────────────────────

class TestAmountFeatures:
    def test_log_amount(self):
        df = _make_sample_df(50)
        result = compute_amount_features(df)
        assert "log_amount" in result.columns
        assert (result["log_amount"] >= 0).all()

    def test_amount_zscore(self):
        df = _make_sample_df(50)
        result = compute_amount_features(df)
        assert "amount_zscore" in result.columns
        # Z-scores should have mean ≈ 0
        assert abs(result["amount_zscore"].mean()) < 0.1

    def test_balance_mismatch(self):
        df = _make_sample_df(50)
        result = compute_amount_features(df)
        assert "balance_mismatch" in result.columns
        assert result["balance_mismatch"].dtype in [np.int64, np.int32, int]

    def test_high_amount_flag(self):
        df = _make_sample_df(100)
        result = compute_amount_features(df)
        assert "high_amount_flag" in result.columns
        # Roughly 5% should be flagged (95th percentile)
        flagged_pct = result["high_amount_flag"].mean()
        assert 0.01 <= flagged_pct <= 0.15


class TestStructuringFeatures:
    def test_near_threshold_detection(self):
        df = pd.DataFrame({
            "amount": [9500.0, 9800.0, 5000.0, 15000.0, 8500.0],
        })
        result = compute_structuring_features(df)
        assert "near_threshold_flag" in result.columns
        # $9500, $9800, $8500 are near threshold
        assert result["near_threshold_flag"].sum() == 3

    def test_round_amount_detection(self):
        df = pd.DataFrame({
            "amount": [5000.0, 9000.0, 7777.77, 100.0, 123.45],
        })
        result = compute_structuring_features(df)
        assert "round_amount_flag" in result.columns
        # $5000, $9000, $100 are round
        assert result["round_amount_flag"].sum() >= 3

    def test_structuring_score_range(self):
        df = _make_sample_df(50)
        result = compute_structuring_features(df)
        assert "structuring_score" in result.columns
        assert (result["structuring_score"] >= 0).all()
        assert (result["structuring_score"] <= 1).all()


class TestBalanceAnomalyFeatures:
    def test_balance_drain(self):
        df = pd.DataFrame({
            "amount": [5000.0, 100.0],
            "sender_old_balance": [5000.0, 10000.0],
            "receiver_old_balance": [0.0, 5000.0],
        })
        result = compute_balance_anomaly_features(df)
        assert "sender_balance_drain" in result.columns
        # First row: 100% drain
        assert result.iloc[0]["sender_balance_drain"] == 1.0
        # Second row: 1% drain
        assert abs(result.iloc[1]["sender_balance_drain"] - 0.01) < 0.001


# ── Graph Feature Tests ─────────────────────────────────────────────

class TestGraphFeatures:
    def test_build_graph(self):
        df = _make_sample_df(50)
        G = build_transaction_graph(df)
        assert G.number_of_nodes() > 0
        assert G.number_of_edges() > 0

    def test_centrality_features(self):
        df = _make_sample_df(50)
        G = build_transaction_graph(df)
        centrality = compute_centrality_features(G)
        assert "pagerank" in centrality.columns
        assert "betweenness" in centrality.columns
        assert len(centrality) == G.number_of_nodes()
        assert (centrality["pagerank"] >= 0).all()

    def test_community_features(self):
        df = _make_sample_df(50)
        G = build_transaction_graph(df)
        community = compute_community_features(G)
        assert "community_id" in community.columns
        assert "community_size" in community.columns
        assert (community["community_size"] >= 1).all()

    def test_neighbourhood_features(self):
        df = _make_sample_df(50)
        G = build_transaction_graph(df)
        neighbourhood = compute_neighbourhood_features(G)
        assert "unique_counterparties" in neighbourhood.columns
        assert "fraud_neighbour_ratio" in neighbourhood.columns

    def test_merge_graph_features(self):
        df = _make_sample_df(50)
        graph_features = extract_all_graph_features(df)
        merged = merge_graph_features_with_transactions(df, graph_features)
        assert "sender_graph_pagerank" in merged.columns
        assert "receiver_graph_pagerank" in merged.columns
        assert len(merged) == len(df)


# ── Behavioural Feature Tests ───────────────────────────────────────

class TestTemporalFeatures:
    def test_time_extraction(self):
        df = _make_sample_df(50)
        result = compute_temporal_features(df)
        assert "hour_of_day" in result.columns
        assert "is_weekend" in result.columns
        assert "is_night" in result.columns
        assert (result["hour_of_day"] >= 0).all()
        assert (result["hour_of_day"] <= 23).all()

    def test_cyclical_encoding(self):
        df = _make_sample_df(50)
        result = compute_temporal_features(df)
        assert "hour_sin" in result.columns
        assert "hour_cos" in result.columns
        # Sin and cos should be in [-1, 1]
        assert (result["hour_sin"] >= -1.01).all()
        assert (result["hour_sin"] <= 1.01).all()


class TestGeoRiskFeatures:
    def test_known_high_risk(self):
        assert get_country_risk_score("KP") == 1.0  # North Korea
        assert get_country_risk_score("IR") == 1.0  # Iran
        assert is_high_risk_jurisdiction("KP")
        assert is_high_risk_jurisdiction("IR")

    def test_known_low_risk(self):
        score = get_country_risk_score("US")
        assert score < 0.2

    def test_unknown_country(self):
        score = get_country_risk_score("XX")
        assert score == 0.1  # Unknown baseline

    def test_none_country(self):
        score = get_country_risk_score(None)
        assert score == 0.2  # Slightly elevated for unknown

    def test_risk_category(self):
        assert get_risk_category("KP") == "BLACKLISTED"
        assert get_risk_category("US") == "LOW"

    def test_list_high_risk(self):
        countries = list_all_high_risk_countries(threshold=0.5)
        assert len(countries) > 5
        # First entry should have highest score
        assert countries[0][1] >= countries[-1][1]


class TestRecencyFeatures:
    def test_time_since_last(self):
        df = _make_sample_df(50)
        result = compute_recency_features(df)
        assert "time_since_last_tx" in result.columns
        assert "is_first_tx" in result.columns
        # Some transactions should be first (is_first_tx = 1)
        assert result["is_first_tx"].sum() > 0


# ── Imbalance Tests ─────────────────────────────────────────────────

class TestClassWeights:
    def test_balanced_weights(self):
        y = pd.Series([0] * 950 + [1] * 50)
        weights = compute_class_weights(y, strategy="balanced")
        assert 0 in weights and 1 in weights
        # Fraud weight should be much higher
        assert weights[1] > weights[0]
        assert weights[1] > 5  # Should be ~10x

    def test_sqrt_weights(self):
        y = pd.Series([0] * 950 + [1] * 50)
        weights = compute_class_weights(y, strategy="sqrt")
        # Sqrt dampens the imbalance
        assert weights[1] > weights[0]
        assert weights[1] < compute_class_weights(y, "balanced")[1]


class TestStratifiedSample:
    def test_sample_maintains_ratio(self):
        df = _make_sample_df(200)
        sample = get_stratified_sample(df, n_samples=50)
        assert len(sample) == 50

    def test_sample_with_custom_ratio(self):
        # Create dataset with higher fraud rate so stratified sample can achieve 30%
        df = _make_sample_df(200)
        # Override: make 40 fraud samples (20%) so 30% target is achievable
        df.loc[:39, "is_fraud"] = 1
        df.loc[40:, "is_fraud"] = 0
        sample = get_stratified_sample(df, n_samples=100, fraud_ratio=0.3)
        fraud_rate = sample["is_fraud"].mean()
        assert 0.2 <= fraud_rate <= 0.4


class TestClassDistribution:
    def test_print_distribution(self):
        y = pd.Series([0] * 95 + [1] * 5)
        stats = print_class_distribution(y, "Test")
        assert stats["total"] == 100
        assert stats["fraud"] == 5
        assert abs(stats["fraud_rate"] - 0.05) < 0.001
