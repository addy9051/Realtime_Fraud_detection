"""Tests for the deployment & MLOps layer (Phase 6)."""

import json
import os
import tempfile
import pytest
from pathlib import Path

from src.deployment.mlflow_registry import ModelRegistry, ModelVersion
from src.deployment.monitoring import AMLMetrics, Counter, Histogram, Gauge
from src.deployment.config import load_config, AppConfig


# ── Model Registry Tests ────────────────────────────────────────────

class TestModelRegistry:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.registry = ModelRegistry(registry_path=self.tmpdir)

    def test_register_model(self):
        mv = self.registry.register_model(
            name="xgboost",
            artifact_path="/tmp/model.pkl",
            metrics={"roc_auc": 0.95, "f1": 0.88},
            params={"n_estimators": 100, "max_depth": 6},
        )
        assert isinstance(mv, ModelVersion)
        assert mv.name == "xgboost"
        assert mv.version == 1
        assert mv.stage == "None"
        assert mv.metrics["roc_auc"] == 0.95

    def test_version_increment(self):
        self.registry.register_model("rf", "/tmp/a.pkl", {"f1": 0.8})
        self.registry.register_model("rf", "/tmp/b.pkl", {"f1": 0.85})
        mv = self.registry.register_model("rf", "/tmp/c.pkl", {"f1": 0.9})
        assert mv.version == 3

    def test_promote_to_staging(self):
        mv = self.registry.register_model("xgb", "/tmp/m.pkl", {"f1": 0.9})
        promoted = self.registry.promote("xgb", 1, "Staging")
        assert promoted.stage == "Staging"

    def test_promote_to_production(self):
        self.registry.register_model("xgb", "/tmp/v1.pkl", {"f1": 0.8})
        self.registry.promote("xgb", 1, "Production")
        self.registry.register_model("xgb", "/tmp/v2.pkl", {"f1": 0.9})
        self.registry.promote("xgb", 2, "Production")
        # v1 should be archived
        v1 = self.registry._get_version("xgb", 1)
        assert v1.stage == "Archived"

    def test_get_production_model(self):
        self.registry.register_model("rf", "/tmp/m.pkl", {"f1": 0.9})
        self.registry.promote("rf", 1, "Production")
        prod = self.registry.get_production_model("rf")
        assert prod is not None
        assert prod.version == 1

    def test_compare_versions(self):
        self.registry.register_model("m", "/a", {"f1": 0.8, "auc": 0.9})
        self.registry.register_model("m", "/b", {"f1": 0.85, "auc": 0.92})
        comparison = self.registry.compare_versions("m", 1, 2)
        assert comparison["f1"]["delta"] == pytest.approx(0.05)
        assert comparison["auc"]["delta"] == pytest.approx(0.02)

    def test_list_models(self):
        self.registry.register_model("xgb", "/a", {})
        self.registry.register_model("rf", "/b", {})
        models = self.registry.list_models()
        assert len(models) == 2
        names = [m["name"] for m in models]
        assert "xgb" in names and "rf" in names

    def test_persistence(self):
        self.registry.register_model("xgb", "/tmp/p.pkl", {"f1": 0.9})
        # Load fresh registry from same path
        new_registry = ModelRegistry(registry_path=self.tmpdir)
        assert "xgb" in new_registry.models
        assert new_registry.models["xgb"][0].metrics["f1"] == 0.9


# ── Monitoring Tests ────────────────────────────────────────────────

class TestMetrics:
    def test_counter(self):
        c = Counter("test_total", "Test counter", labels=["method"])
        c.inc(method="GET")
        c.inc(method="GET")
        c.inc(method="POST")
        assert c.get(method="GET") == 2
        assert c.get(method="POST") == 1

    def test_histogram(self):
        h = Histogram("latency", "Latency", buckets=(0.1, 0.5, 1.0))
        h.observe(0.05)
        h.observe(0.3)
        h.observe(0.8)
        result = h.collect()
        assert result["count"] == 3
        assert result["mean"] == pytest.approx(0.383, abs=0.01)

    def test_gauge(self):
        g = Gauge("active", "Active requests")
        g.set(5)
        assert g.get() == 5
        g.inc()
        assert g.get() == 6
        g.dec(2)
        assert g.get() == 4

    def test_aml_metrics_recording(self):
        m = AMLMetrics()
        m.record_request("/score", 200, 0.05)
        m.record_scoring(
            risk_score=75.0,
            tier="HIGH",
            should_alert=True,
            should_block=False,
            should_sar=True,
            rule_flags=["CTR_THRESHOLD"],
        )
        m.record_model_prediction("xgboost", 0.01)
        all_metrics = m.collect_all()
        assert len(all_metrics) > 5

    def test_prometheus_format(self):
        m = AMLMetrics()
        m.record_request("/score", 200, 0.05)
        text = m.format_prometheus()
        assert "aml_requests_total" in text
        assert "aml_request_duration_seconds" in text


# ── Config Tests ────────────────────────────────────────────────────

class TestConfig:
    def test_default_config(self):
        config = load_config()
        assert isinstance(config, AppConfig)
        assert config.database.port == 5432
        assert config.api.port == 8000

    def test_env_override(self):
        os.environ["POSTGRES_HOST"] = "db.prod.example.com"
        os.environ["POSTGRES_PORT"] = "5433"
        try:
            config = load_config()
            assert config.database.host == "db.prod.example.com"
            assert config.database.port == 5433
        finally:
            del os.environ["POSTGRES_HOST"]
            del os.environ["POSTGRES_PORT"]

    def test_yaml_config(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("database:\n  host: yaml-host\n  port: 9999\n")
            f.flush()
            config = load_config(config_path=f.name)
            assert config.database.host == "yaml-host"
            assert config.database.port == 9999
        os.unlink(f.name)

    def test_production_env(self):
        config = load_config(environment="production")
        assert config.environment == "production"
        assert config.debug is False
        assert config.api.log_level == "warning"

    def test_database_url(self):
        config = load_config()
        assert "postgresql://" in config.database.url
        assert "aml_user" in config.database.url
