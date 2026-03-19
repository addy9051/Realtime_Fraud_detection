"""Tests for the ensemble scoring & risk engine layer (Phase 4)."""

import pytest
import numpy as np

from src.scoring.ensemble import WeightedEnsemble
from src.scoring.risk_engine import RiskEngine, RiskThresholds, RiskAssessment
from src.scoring.rule_overrides import AMLRuleEngine


# ── Ensemble Tests ──────────────────────────────────────────────────

class TestWeightedEnsemble:
    def setup_method(self):
        self.model_names = ["xgboost", "random_forest", "autoencoder"]
        self.scores = {
            "xgboost": np.array([0.9, 0.2, 0.5, 0.1]),
            "random_forest": np.array([0.8, 0.3, 0.6, 0.2]),
            "autoencoder": np.array([0.7, 0.1, 0.4, 0.15]),
        }

    def test_weighted_average(self):
        ensemble = WeightedEnsemble(self.model_names, strategy="weighted_average")
        result = ensemble.combine(self.scores)
        assert result.shape == (4,)
        assert (result >= 0).all() and (result <= 1).all()

    def test_custom_weights(self):
        weights = {"xgboost": 0.6, "random_forest": 0.3, "autoencoder": 0.1}
        ensemble = WeightedEnsemble(self.model_names, weights=weights)
        result = ensemble.combine(self.scores)
        # XGBoost score should dominate
        assert result[0] > 0.8  # xgboost=0.9 with weight 0.6

    def test_max_score(self):
        ensemble = WeightedEnsemble(self.model_names, strategy="max_score")
        result = ensemble.combine(self.scores)
        assert result[0] == 0.9  # Max of 0.9, 0.8, 0.7

    def test_optimize_weights(self):
        y_true = np.array([1, 0, 1, 0])
        ensemble = WeightedEnsemble(self.model_names)
        best_weights = ensemble.optimize_weights(self.scores, y_true, n_iterations=100)
        assert len(best_weights) == 3
        assert abs(sum(best_weights.values()) - 1.0) < 0.01

    def test_evaluate(self):
        y_true = np.array([1, 0, 1, 0])
        ensemble = WeightedEnsemble(self.model_names)
        metrics = ensemble.evaluate(self.scores, y_true)
        assert "ensemble_f1" in metrics
        assert "ensemble_roc_auc" in metrics

    def test_stacking(self):
        y_true = np.array([1, 0, 1, 0])
        ensemble = WeightedEnsemble(self.model_names, strategy="stacking")
        ensemble.fit_stacking(self.scores, y_true)
        result = ensemble.combine(self.scores)
        assert result.shape == (4,)


# ── Risk Engine Tests ───────────────────────────────────────────────

class TestRiskEngine:
    def test_default_scoring(self):
        engine = RiskEngine()
        score = engine.score(0.5)
        assert 0 <= score <= 100

    def test_low_proba_low_score(self):
        engine = RiskEngine()
        score = float(engine.score(0.05))
        assert score < 25

    def test_high_proba_high_score(self):
        engine = RiskEngine()
        score = float(engine.score(0.95))
        assert score > 75

    def test_assess_alert(self):
        engine = RiskEngine()
        assessment = engine.assess("tx_001", 0.8)
        assert isinstance(assessment, RiskAssessment)
        assert assessment.risk_score > 50
        assert assessment.should_alert is True

    def test_assess_no_alert(self):
        engine = RiskEngine()
        assessment = engine.assess("tx_002", 0.1)
        assert assessment.risk_score < 50
        assert assessment.should_alert is False

    def test_tier_assignment(self):
        engine = RiskEngine()
        assert engine.assess("t1", 0.1).risk_tier == "LOW"
        assert engine.assess("t2", 0.4).risk_tier == "MEDIUM"
        assert engine.assess("t3", 0.7).risk_tier == "HIGH"
        assert engine.assess("t4", 0.95).risk_tier == "CRITICAL"

    def test_rule_flags_boost(self):
        engine = RiskEngine()
        score_no_flags = float(engine.score(0.3))
        score_with_flags = float(engine.score(0.3, rule_flags=["CTR", "PEP"]))
        assert score_with_flags > score_no_flags

    def test_batch_assess(self):
        engine = RiskEngine()
        assessments = engine.batch_assess(
            ["tx1", "tx2", "tx3"],
            np.array([0.1, 0.5, 0.9]),
        )
        assert len(assessments) == 3
        assert assessments[0].risk_score < assessments[2].risk_score

    def test_alert_stats(self):
        engine = RiskEngine()
        assessments = engine.batch_assess(
            [f"tx_{i}" for i in range(10)],
            np.linspace(0.05, 0.95, 10),
        )
        stats = engine.get_alert_stats(assessments)
        assert stats["total"] == 10
        assert stats["alerts"] > 0


# ── Rule Engine Tests ───────────────────────────────────────────────

class TestRuleEngine:
    def test_ctr_threshold(self):
        engine = AMLRuleEngine()
        results = engine.evaluate({"amount": 15000})
        flag_names = [r.rule_name for r in results]
        assert "CTR_THRESHOLD" in flag_names

    def test_no_ctr_below_threshold(self):
        engine = AMLRuleEngine()
        results = engine.evaluate({"amount": 5000})
        flag_names = [r.rule_name for r in results]
        assert "CTR_THRESHOLD" not in flag_names

    def test_structuring(self):
        engine = AMLRuleEngine()
        results = engine.evaluate({"amount": 9500})
        flag_names = [r.rule_name for r in results]
        assert "STRUCTURING_SUSPECT" in flag_names

    def test_sanctions_override(self):
        engine = AMLRuleEngine()
        results = engine.evaluate({"amount": 100, "is_sanctioned": True})
        sanctions = [r for r in results if r.rule_name == "SANCTIONS_HIT"]
        assert len(sanctions) == 1
        assert sanctions[0].action == "override"
        assert sanctions[0].score_delta == 95.0

    def test_apply_overrides_boost(self):
        engine = AMLRuleEngine()
        results = engine.evaluate({"amount": 9500})
        final_score, flags = engine.apply_overrides(30.0, results)
        assert final_score > 30.0  # Should be boosted
        assert "STRUCTURING_SUSPECT" in flags

    def test_apply_overrides_sanctions(self):
        engine = AMLRuleEngine()
        results = engine.evaluate({"amount": 100, "is_sanctioned": True})
        final_score, flags = engine.apply_overrides(10.0, results)
        assert final_score >= 95.0  # Sanctions override

    def test_pep_override(self):
        engine = AMLRuleEngine()
        results = engine.evaluate({"amount": 500, "is_pep": True})
        final_score, flags = engine.apply_overrides(20.0, results)
        assert final_score >= 60.0  # PEP minimum score

    def test_multiple_rules(self):
        engine = AMLRuleEngine()
        tx = {"amount": 9500, "is_pep": True, "balance_mismatch": 1}
        results = engine.evaluate(tx)
        assert len(results) >= 3  # At least structuring, PEP, balance mismatch

    def test_get_flags(self):
        engine = AMLRuleEngine()
        flags = engine.get_flags({"amount": 15000})
        assert isinstance(flags, list)
        assert "CTR_THRESHOLD" in flags


# ── API Tests ───────────────────────────────────────────────────────

class TestScoringAPI:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from src.scoring.scoring_api import app
        return TestClient(app)

    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"

    def test_score_transaction(self, client):
        response = client.post("/score", json={
            "transaction_id": "test_tx_001",
            "amount": 5000,
            "sender_id": "C0001",
            "receiver_id": "M0001",
            "transaction_type": "TRANSFER",
            "sender_old_balance": 50000,
            "sender_new_balance": 45000,
        })
        assert response.status_code == 200
        data = response.json()
        assert "risk_score" in data
        assert 0 <= data["risk_score"] <= 100
        assert data["risk_tier"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        assert "latency_ms" in data

    def test_score_high_risk(self, client):
        response = client.post("/score", json={
            "transaction_id": "test_tx_002",
            "amount": 9500,
            "sender_id": "C0002",
            "receiver_id": "M0002",
            "transaction_type": "CASH_OUT",
            "is_sanctioned": True,
        })
        assert response.status_code == 200
        data = response.json()
        assert data["risk_score"] >= 50  # Should be elevated due to sanctions

    def test_batch_scoring(self, client):
        response = client.post("/score/batch", json={
            "transactions": [
                {"transaction_id": "b1", "amount": 100, "sender_id": "A", "receiver_id": "B", "transaction_type": "PAYMENT"},
                {"transaction_id": "b2", "amount": 9999, "sender_id": "C", "receiver_id": "D", "transaction_type": "TRANSFER"},
            ]
        })
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert len(data["results"]) == 2

    def test_thresholds(self, client):
        response = client.get("/thresholds")
        assert response.status_code == 200
        data = response.json()
        assert "alert_threshold" in data
        assert "tiers" in data
