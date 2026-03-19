"""
MLflow Model Registry
=======================
Model versioning, staging, and production promotion
with experiment tracking integration.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import yaml
from rich.console import Console
from rich.table import Table

console = Console()


@dataclass
class ModelVersion:
    """Tracked model version."""
    name: str
    version: int
    stage: str                # None | Staging | Production | Archived
    metrics: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)
    artifact_path: str = ""
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    description: str = ""


class ModelRegistry:
    """
    Local model registry with MLflow-compatible interface.

    Manages model lifecycle:
        Train → Register → Stage → Promote → Production → Archive

    Can operate standalone (local JSON registry) or with
    a remote MLflow tracking server.
    """

    def __init__(
        self,
        registry_path: str = "data/registry",
        mlflow_uri: Optional[str] = None,
    ):
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)
        self.mlflow_uri = mlflow_uri or os.getenv("MLFLOW_TRACKING_URI")
        self.models: dict[str, list[ModelVersion]] = {}
        self._load_registry()

    def register_model(
        self,
        name: str,
        artifact_path: str,
        metrics: dict,
        params: dict | None = None,
        tags: dict | None = None,
        description: str = "",
    ) -> ModelVersion:
        """
        Register a new model version.

        Args:
            name: Model name (e.g., 'aml-xgboost').
            artifact_path: Path to saved model artifact.
            metrics: Evaluation metrics.
            params: Training parameters.
            tags: Additional metadata tags.
            description: Human-readable description.

        Returns:
            Registered ModelVersion.
        """
        if name not in self.models:
            self.models[name] = []

        version = len(self.models[name]) + 1

        model_version = ModelVersion(
            name=name,
            version=version,
            stage="None",
            metrics=metrics,
            params=params or {},
            tags=tags or {},
            artifact_path=artifact_path,
            description=description,
        )

        self.models[name].append(model_version)
        self._save_registry()

        console.print(f"  Registered {name} v{version}")
        return model_version

    def promote(self, name: str, version: int, stage: str) -> ModelVersion:
        """
        Promote a model version to a new stage.

        Args:
            name: Model name.
            version: Version number.
            stage: Target stage ('Staging', 'Production', 'Archived').
        """
        mv = self._get_version(name, version)

        # If promoting to Production, archive current production
        if stage == "Production":
            for v in self.models.get(name, []):
                if v.stage == "Production":
                    v.stage = "Archived"
                    console.print(f"  Archived {name} v{v.version}")

        mv.stage = stage
        self._save_registry()
        console.print(f"  Promoted {name} v{version} → {stage}")
        return mv

    def get_production_model(self, name: str) -> Optional[ModelVersion]:
        """Get the current production version of a model."""
        for v in reversed(self.models.get(name, [])):
            if v.stage == "Production":
                return v
        return None

    def get_latest_version(self, name: str) -> Optional[ModelVersion]:
        """Get the latest version of a model."""
        versions = self.models.get(name, [])
        return versions[-1] if versions else None

    def compare_versions(self, name: str, v1: int, v2: int) -> dict:
        """Compare metrics between two model versions."""
        mv1 = self._get_version(name, v1)
        mv2 = self._get_version(name, v2)

        comparison = {}
        all_keys = set(mv1.metrics) | set(mv2.metrics)
        for key in sorted(all_keys):
            val1 = mv1.metrics.get(key, "N/A")
            val2 = mv2.metrics.get(key, "N/A")
            if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                delta = val2 - val1
                comparison[key] = {"v1": val1, "v2": val2, "delta": delta}
            else:
                comparison[key] = {"v1": val1, "v2": val2, "delta": "N/A"}

        return comparison

    def list_models(self) -> list[dict]:
        """List all registered models."""
        result = []
        for name, versions in self.models.items():
            prod = self.get_production_model(name)
            result.append({
                "name": name,
                "versions": len(versions),
                "latest": versions[-1].version if versions else 0,
                "production": prod.version if prod else None,
            })
        return result

    def print_registry(self):
        """Print a table of all registered models."""
        table = Table(title="Model Registry", show_lines=True)
        table.add_column("Model", style="cyan", width=20)
        table.add_column("Version", width=8)
        table.add_column("Stage", width=12)
        table.add_column("AUC-ROC", width=8)
        table.add_column("F1", width=8)
        table.add_column("Created", width=20)

        for name, versions in self.models.items():
            for v in versions:
                auc = v.metrics.get("roc_auc", v.metrics.get("val_roc_auc", "—"))
                f1 = v.metrics.get("f1", v.metrics.get("val_f1", "—"))
                auc_str = f"{auc:.4f}" if isinstance(auc, float) else str(auc)
                f1_str = f"{f1:.4f}" if isinstance(f1, float) else str(f1)
                table.add_row(name, str(v.version), v.stage, auc_str, f1_str, v.created_at[:19])

        console.print(table)

    def log_to_mlflow(self, model_version: ModelVersion):
        """Log a model version to MLflow tracking server."""
        if not self.mlflow_uri:
            console.print("[yellow]  MLflow URI not set, skipping remote logging[/]")
            return

        try:
            import mlflow
            mlflow.set_tracking_uri(self.mlflow_uri)
            mlflow.set_experiment("aml-detection")

            with mlflow.start_run(run_name=f"{model_version.name}_v{model_version.version}"):
                mlflow.log_params(model_version.params)
                mlflow.log_metrics(model_version.metrics)
                for k, v in model_version.tags.items():
                    mlflow.set_tag(k, v)
                if model_version.artifact_path and Path(model_version.artifact_path).exists():
                    mlflow.log_artifact(model_version.artifact_path)

            console.print(f"  Logged to MLflow: {model_version.name} v{model_version.version}")
        except Exception as e:
            console.print(f"[yellow]  MLflow logging failed: {e}[/]")

    # ── Private ─────────────────────────────────────────────────

    def _get_version(self, name: str, version: int) -> ModelVersion:
        versions = self.models.get(name, [])
        for v in versions:
            if v.version == version:
                return v
        raise ValueError(f"Model {name} v{version} not found")

    def _save_registry(self):
        data = {}
        for name, versions in self.models.items():
            data[name] = [
                {
                    "version": v.version,
                    "stage": v.stage,
                    "metrics": v.metrics,
                    "params": v.params,
                    "tags": v.tags,
                    "artifact_path": v.artifact_path,
                    "created_at": v.created_at,
                    "description": v.description,
                }
                for v in versions
            ]

        registry_file = self.registry_path / "registry.json"
        with open(registry_file, "w") as f:
            json.dump(data, f, indent=2)

    def _load_registry(self):
        registry_file = self.registry_path / "registry.json"
        if not registry_file.exists():
            return

        with open(registry_file, "r") as f:
            data = json.load(f)

        for name, versions in data.items():
            self.models[name] = [
                ModelVersion(
                    name=name,
                    version=v["version"],
                    stage=v["stage"],
                    metrics=v.get("metrics", {}),
                    params=v.get("params", {}),
                    tags=v.get("tags", {}),
                    artifact_path=v.get("artifact_path", ""),
                    created_at=v.get("created_at", ""),
                    description=v.get("description", ""),
                )
                for v in versions
            ]
