"""
Base Model Interface
=====================
Abstract base class for all AML detection models.
Provides unified API for training, prediction, evaluation,
serialization, and MLflow integration.
"""

from __future__ import annotations

import json
import pickle
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

console = Console()


class AMLBaseModel(ABC):
    """
    Abstract base class for AML detection models.

    Subclasses must implement:
        - _build_model()
        - _train_impl(X_train, y_train, X_val, y_val)
        - _predict_proba_impl(X)
    """

    def __init__(self, model_name: str, model_type: str, **kwargs):
        self.model_name = model_name
        self.model_type = model_type  # "classifier", "anomaly_detector", "sequence"
        self.model = None
        self.is_trained = False
        self.training_history: dict[str, list] = {}
        self.feature_names: list[str] = []
        self.hyperparams = kwargs
        self.metadata = {
            "model_name": model_name,
            "model_type": model_type,
            "created_at": datetime.utcnow().isoformat(),
        }

    @abstractmethod
    def _build_model(self) -> Any:
        """Build and return the underlying model."""
        ...

    @abstractmethod
    def _train_impl(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        """Train the model. Return training metrics dict."""
        ...

    @abstractmethod
    def _predict_proba_impl(self, X: np.ndarray) -> np.ndarray:
        """Return fraud probability scores (0-1) for each sample."""
        ...

    # ── Public API ──────────────────────────────────────────────

    def train(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        val_split: float = 0.2,
        random_state: int = 42,
    ) -> dict:
        """
        Train the model with automatic train/val split.

        Args:
            X: Feature matrix.
            y: Target labels (0=legit, 1=fraud).
            val_split: Fraction for validation.
            random_state: Random seed.

        Returns:
            Dictionary of training metrics.
        """
        console.print(f"\n[bold]🎯 Training {self.model_name}...[/]")

        # Store feature names
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
            X = X.values

        y = np.asarray(y)

        # Split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=val_split,
            stratify=y,
            random_state=random_state,
        )

        console.print(f"  Train: {len(X_train):,} samples ({y_train.mean():.2%} fraud)")
        console.print(f"  Val:   {len(X_val):,} samples ({y_val.mean():.2%} fraud)")

        # Build model
        self.model = self._build_model()

        # Train
        metrics = self._train_impl(X_train, y_train, X_val, y_val)
        self.is_trained = True

        # Evaluate on validation set
        val_metrics = self.evaluate(X_val, y_val, label="Validation")
        metrics.update({f"val_{k}": v for k, v in val_metrics.items()})

        self.metadata["trained_at"] = datetime.utcnow().isoformat()
        self.metadata["train_samples"] = len(X_train)
        self.metadata["val_samples"] = len(X_val)
        self.metadata["feature_count"] = X_train.shape[1]

        return metrics

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return fraud probability scores."""
        if not self.is_trained:
            raise RuntimeError(f"{self.model_name} has not been trained yet.")

        if isinstance(X, pd.DataFrame):
            X = X.values

        return self._predict_proba_impl(X)

    def predict(
        self,
        X: pd.DataFrame | np.ndarray,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """Return binary predictions at the given threshold."""
        probas = self.predict_proba(X)
        return (probas >= threshold).astype(int)

    def evaluate(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        threshold: float = 0.5,
        label: str = "Test",
    ) -> dict:
        """
        Evaluate model and print a rich metrics table.

        Returns:
            Dict with all key metrics.
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        y = np.asarray(y)

        probas = self.predict_proba(X)
        preds = (probas >= threshold).astype(int)

        metrics = {
            "accuracy": accuracy_score(y, preds),
            "precision": precision_score(y, preds, zero_division=0),
            "recall": recall_score(y, preds, zero_division=0),
            "f1": f1_score(y, preds, zero_division=0),
            "roc_auc": roc_auc_score(y, probas) if len(np.unique(y)) > 1 else 0,
            "avg_precision": average_precision_score(y, probas) if len(np.unique(y)) > 1 else 0,
        }

        # Confusion matrix
        cm = confusion_matrix(y, preds)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics["true_positives"] = int(tp)
            metrics["false_positives"] = int(fp)
            metrics["true_negatives"] = int(tn)
            metrics["false_negatives"] = int(fn)
            metrics["false_positive_rate"] = fp / max(fp + tn, 1)

        # Print results
        _print_metrics_table(metrics, f"{self.model_name} — {label}")

        return metrics

    def cross_validate(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        n_folds: int = 5,
        random_state: int = 42,
    ) -> dict:
        """
        Run stratified K-fold cross-validation.

        Returns:
            Dict with mean ± std for each metric.
        """
        console.print(f"\n[bold]🔄 {n_folds}-Fold CV for {self.model_name}...[/]")

        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
            X = X.values
        y = np.asarray(y)

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        fold_metrics: list[dict] = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            self.model = self._build_model()
            self._train_impl(X_train, y_train, X_val, y_val)

            probas = self._predict_proba_impl(X_val)
            preds = (probas >= 0.5).astype(int)

            fold_metrics.append({
                "f1": f1_score(y_val, preds, zero_division=0),
                "precision": precision_score(y_val, preds, zero_division=0),
                "recall": recall_score(y_val, preds, zero_division=0),
                "roc_auc": roc_auc_score(y_val, probas) if len(np.unique(y_val)) > 1 else 0,
            })
            console.print(f"  Fold {fold+1}: F1={fold_metrics[-1]['f1']:.4f} AUC={fold_metrics[-1]['roc_auc']:.4f}")

        self.is_trained = True

        # Aggregate
        results = {}
        for metric_name in fold_metrics[0]:
            values = [fm[metric_name] for fm in fold_metrics]
            results[f"{metric_name}_mean"] = np.mean(values)
            results[f"{metric_name}_std"] = np.std(values)

        console.print(f"\n  [bold]Mean F1: {results['f1_mean']:.4f} ± {results['f1_std']:.4f}[/]")
        console.print(f"  [bold]Mean AUC: {results['roc_auc_mean']:.4f} ± {results['roc_auc_std']:.4f}[/]")

        return results

    def find_optimal_threshold(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        metric: str = "f1",
    ) -> tuple[float, float]:
        """
        Find the optimal classification threshold.

        Args:
            X: Feature matrix.
            y: True labels.
            metric: 'f1', 'precision', or 'recall'.

        Returns:
            Tuple of (optimal_threshold, best_score).
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        y = np.asarray(y)

        probas = self.predict_proba(X)
        precisions, recalls, thresholds = precision_recall_curve(y, probas)

        if metric == "f1":
            f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
            best_idx = np.argmax(f1_scores)
            best_score = f1_scores[best_idx]
        elif metric == "precision":
            best_idx = np.argmax(precisions >= 0.9)
            best_score = precisions[best_idx]
        else:  # recall
            best_idx = np.argmax(recalls >= 0.9)
            best_score = recalls[best_idx]

        optimal_threshold = thresholds[min(best_idx, len(thresholds) - 1)]

        console.print(f"\n  [bold]Optimal threshold ({metric}): {optimal_threshold:.4f}[/]")
        console.print(f"  Best {metric}: {best_score:.4f}")

        return float(optimal_threshold), float(best_score)

    # ── Serialization ───────────────────────────────────────────

    def save(self, path: str | Path) -> Path:
        """Save model to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        model_path = path / f"{self.model_name}.pkl"
        meta_path = path / f"{self.model_name}_meta.json"

        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)

        self.metadata["feature_names"] = self.feature_names
        self.metadata["hyperparams"] = {
            k: str(v) for k, v in self.hyperparams.items()
        }
        with open(meta_path, "w") as f:
            json.dump(self.metadata, f, indent=2, default=str)

        console.print(f"  [green]✅ Saved: {model_path}[/]")
        return model_path

    def load(self, path: str | Path):
        """Load model from disk."""
        path = Path(path)
        model_path = path / f"{self.model_name}.pkl"
        meta_path = path / f"{self.model_name}_meta.json"

        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

        if meta_path.exists():
            with open(meta_path, "r") as f:
                self.metadata = json.load(f)
            self.feature_names = self.metadata.get("feature_names", [])

        self.is_trained = True
        console.print(f"  [green]✅ Loaded: {model_path}[/]")

    # ── MLflow Integration ──────────────────────────────────────

    def log_to_mlflow(
        self,
        metrics: dict,
        experiment_name: str = "aml_detection",
    ):
        """Log training run to MLflow."""
        try:
            import mlflow

            mlflow.set_experiment(experiment_name)

            with mlflow.start_run(run_name=f"{self.model_name}_{datetime.utcnow().strftime('%Y%m%d_%H%M')}"):
                # Log hyperparameters
                for k, v in self.hyperparams.items():
                    mlflow.log_param(k, v)

                mlflow.log_param("model_name", self.model_name)
                mlflow.log_param("model_type", self.model_type)
                mlflow.log_param("feature_count", len(self.feature_names))

                # Log metrics
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(k, v)

                # Log model artifact
                mlflow.sklearn.log_model(self.model, self.model_name)

                console.print(f"  [green]✅ Logged to MLflow: {experiment_name}[/]")
        except Exception as e:
            console.print(f"  [yellow]⚠ MLflow logging skipped: {e}[/]")


# ── Utilities ───────────────────────────────────────────────────────

def _print_metrics_table(metrics: dict, title: str):
    """Print a formatted metrics table."""
    table = Table(title=title, show_lines=False)
    table.add_column("Metric", style="cyan", width=22)
    table.add_column("Value", style="yellow", width=12)

    key_metrics = [
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "avg_precision", "false_positive_rate",
        "true_positives", "false_positives",
        "true_negatives", "false_negatives",
    ]

    for key in key_metrics:
        if key in metrics:
            val = metrics[key]
            if isinstance(val, float):
                table.add_row(key, f"{val:.4f}")
            else:
                table.add_row(key, f"{val:,}")

    console.print(table)


def prepare_features(
    df: pd.DataFrame,
    target_col: str = "is_fraud",
    exclude_cols: Optional[set[str]] = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare feature matrix and target from a feature-enriched DataFrame.

    Selects only numeric columns, excludes identifiers and labels.
    """
    if exclude_cols is None:
        exclude_cols = {
            "transaction_id", "sender_id", "sender_name",
            "receiver_id", "receiver_name",
            "country_code", "receiver_country_code",
            "geo_risk_category",
            "is_fraud", "is_flagged_fraud", "risk_score",
            "timestamp", "step",
        }

    y = df[target_col].astype(int)

    # Select numeric columns only
    numeric_df = df.select_dtypes(include=[np.number])
    feature_cols = [c for c in numeric_df.columns if c not in exclude_cols]

    X = numeric_df[feature_cols].fillna(0)
    X = X.replace([np.inf, -np.inf], 0)

    console.print(f"  Features: {len(feature_cols)} columns, {len(X):,} samples")

    return X, y
