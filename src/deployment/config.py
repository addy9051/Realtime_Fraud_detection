"""
Production Configuration
==========================
Environment-based configuration management for
development, staging, and production deployments.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class DatabaseConfig:
    host: str = "localhost"
    port: int = 5432
    name: str = "aml_db"
    user: str = "aml_user"
    password: str = ""  # Must be set via POSTGRES_PASSWORD env var

    @property
    def url(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"


@dataclass
class Neo4jConfig:
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = ""  # Must be set via NEO4J_PASSWORD env var


@dataclass
class KafkaConfig:
    bootstrap_servers: str = "localhost:9092"
    group_id: str = "aml-consumer-group"
    auto_offset_reset: str = "earliest"
    topics: list[str] = field(default_factory=lambda: ["transactions", "alerts"])


@dataclass
class MLflowConfig:
    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "aml-detection"
    model_name: str = "aml-ensemble"
    artifact_location: str = "./data/mlflow-artifacts"


@dataclass
class APIConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 2
    log_level: str = "info"
    cors_origins: list[str] = field(default_factory=lambda: ["*"])


@dataclass
class MonitoringConfig:
    enabled: bool = True
    prometheus_port: int = 9090
    grafana_port: int = 3000


@dataclass
class AppConfig:
    """Top-level application configuration."""
    environment: str = "development"
    debug: bool = False
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    neo4j: Neo4jConfig = field(default_factory=Neo4jConfig)
    kafka: KafkaConfig = field(default_factory=KafkaConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
    api: APIConfig = field(default_factory=APIConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)


def load_config(
    config_path: Optional[str] = None,
    environment: Optional[str] = None,
) -> AppConfig:
    """
    Load application configuration.

    Priority: environment variables > config file > defaults.

    Args:
        config_path: Path to YAML config file.
        environment: Override environment (dev/staging/production).
    """
    config = AppConfig()

    # Load from YAML if provided
    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
        _apply_yaml(config, data)

    # Override from environment variables
    _apply_env(config)

    # Set environment
    env = environment or os.getenv("APP_ENV", config.environment)
    config.environment = env
    config.debug = env == "development"

    # Environment-specific overrides
    if env == "production":
        config.api.log_level = "warning"
        config.api.workers = int(os.getenv("WORKERS", "4"))
        config.monitoring.enabled = True

    return config


def _apply_yaml(config: AppConfig, data: dict):
    """Apply YAML config values."""
    if "database" in data:
        db = data["database"]
        config.database.host = db.get("host", config.database.host)
        config.database.port = db.get("port", config.database.port)
        config.database.name = db.get("name", config.database.name)
        config.database.user = db.get("user", config.database.user)
        config.database.password = db.get("password", config.database.password)

    if "neo4j" in data:
        n4j = data["neo4j"]
        config.neo4j.uri = n4j.get("uri", config.neo4j.uri)
        config.neo4j.user = n4j.get("user", config.neo4j.user)
        config.neo4j.password = n4j.get("password", config.neo4j.password)

    if "kafka" in data:
        kfk = data["kafka"]
        config.kafka.bootstrap_servers = kfk.get("bootstrap_servers", config.kafka.bootstrap_servers)

    if "tracking" in data:
        mlf = data["tracking"]
        config.mlflow.tracking_uri = mlf.get("uri", config.mlflow.tracking_uri)
        config.mlflow.experiment_name = mlf.get("experiment_name", config.mlflow.experiment_name)


def _apply_env(config: AppConfig):
    """Apply environment variable overrides."""
    if v := os.getenv("POSTGRES_HOST"):
        config.database.host = v
    if v := os.getenv("POSTGRES_PORT"):
        config.database.port = int(v)
    if v := os.getenv("POSTGRES_DB"):
        config.database.name = v
    if v := os.getenv("POSTGRES_USER"):
        config.database.user = v
    if v := os.getenv("POSTGRES_PASSWORD"):
        config.database.password = v
    if v := os.getenv("NEO4J_URI"):
        config.neo4j.uri = v
    if v := os.getenv("NEO4J_USER"):
        config.neo4j.user = v
    if v := os.getenv("NEO4J_PASSWORD"):
        config.neo4j.password = v
    if v := os.getenv("KAFKA_BOOTSTRAP_SERVERS"):
        config.kafka.bootstrap_servers = v
    if v := os.getenv("MLFLOW_TRACKING_URI"):
        config.mlflow.tracking_uri = v
    if v := os.getenv("PORT"):
        config.api.port = int(v)
    if v := os.getenv("WORKERS"):
        config.api.workers = int(v)
    if v := os.getenv("LOG_LEVEL"):
        config.api.log_level = v.lower()
