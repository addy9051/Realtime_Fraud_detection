"""
Weighted Ensemble
==================
Combines predictions from multiple AML models into a single
fraud probability using configurable weighted averaging,
stacking, or rank-based fusion.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)

console = Console()


class WeightedEnsemble:
    """
    Weighted ensemble that combines fraud probabilities from
    multiple AML detection models.

    Fusion strategies:
        - weighted_average: Σ(weight_i * score_i) / Σ(weight_i)
        - rank_average: Average of per-model percentile ranks
        - max_score: Conservative — take max score across models
        - stacking: Learn a meta-model on model outputs (requires training)
    """

    def __init__(
        self,
        model_names: list[str],
        weights: Optional[dict[str, float]] = None,
        strategy: str = "weighted_average",
    ):
        self.model_names = model_names
        self.strategy = strategy

        # Default weights: equal
        if weights is None:
            self.weights = {name: 1.0 / len(model_names) for name in model_names}
        else:
            # Normalize weights to sum to 1
            total = sum(weights.values())
            self.weights = {k: v / total for k, v in weights.items()}

        self.meta_model = None  # For stacking strategy
        self.is_fitted = False

    def combine(
        self,
        model_scores: dict[str, np.ndarray],
    ) -> np.ndarray:
        """
        Combine model scores into a single ensemble score.

        Args:
            model_scores: Dict mapping model_name -> probability array.

        Returns:
            Ensemble fraud probability array.
        """
        if self.strategy == "weighted_average":
            return self._weighted_average(model_scores)
        elif self.strategy == "rank_average":
            return self._rank_average(model_scores)
        elif self.strategy == "max_score":
            return self._max_score(model_scores)
        elif self.strategy == "stacking":
            return self._stacking_predict(model_scores)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def fit_stacking(
        self,
        model_scores: dict[str, np.ndarray],
        y_true: np.ndarray,
    ):
        """
        Fit stacking meta-model on validation data.

        Uses logistic regression on model outputs to learn
        optimal combination weights.
        """
        from sklearn.linear_model import LogisticRegression

        X_meta = np.column_stack([
            model_scores[name] for name in self.model_names
            if name in model_scores
        ])

        self.meta_model = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )
        self.meta_model.fit(X_meta, y_true)
        self.is_fitted = True

        # Extract learned weights for interpretability
        coefs = self.meta_model.coef_[0]
        total = np.abs(coefs).sum()
        available_names = [n for n in self.model_names if n in model_scores]
        for name, coef in zip(available_names, coefs):
            self.weights[name] = abs(coef) / total

        console.print("  Stacking meta-model fitted.")
        self._print_weights()

    def optimize_weights(
        self,
        model_scores: dict[str, np.ndarray],
        y_true: np.ndarray,
        metric: str = "f1",
        n_iterations: int = 1000,
    ) -> dict[str, float]:
        """
        Find optimal ensemble weights via random search.

        Args:
            model_scores: Model predictions.
            y_true: True labels.
            metric: Optimization target ('f1', 'roc_auc', 'avg_precision').
            n_iterations: Random search iterations.

        Returns:
            Optimal weight dictionary.
        """
        console.print(f"\n[bold]⚖️ Optimizing ensemble weights ({metric})...[/]")

        available = [n for n in self.model_names if n in model_scores]
        n_models = len(available)
        best_score = -1
        best_weights = {n: 1.0 / n_models for n in available}

        np.random.seed(42)

        for _ in range(n_iterations):
            # Generate random weights using Dirichlet distribution
            raw_weights = np.random.dirichlet(np.ones(n_models))
            trial_weights = dict(zip(available, raw_weights))

            # Compute ensemble score
            ensemble = sum(
                trial_weights[name] * model_scores[name]
                for name in available
            )

            preds = (ensemble >= 0.5).astype(int)

            if metric == "f1":
                score = f1_score(y_true, preds, zero_division=0)
            elif metric == "roc_auc":
                score = roc_auc_score(y_true, ensemble) if len(np.unique(y_true)) > 1 else 0
            elif metric == "avg_precision":
                score = average_precision_score(y_true, ensemble) if len(np.unique(y_true)) > 1 else 0
            else:
                score = f1_score(y_true, preds, zero_division=0)

            if score > best_score:
                best_score = score
                best_weights = trial_weights.copy()

        self.weights = best_weights
        console.print(f"  Best {metric}: {best_score:.4f}")
        self._print_weights()

        return best_weights

    def evaluate(
        self,
        model_scores: dict[str, np.ndarray],
        y_true: np.ndarray,
        threshold: float = 0.5,
    ) -> dict:
        """Evaluate ensemble performance."""
        ensemble = self.combine(model_scores)
        preds = (ensemble >= threshold).astype(int)

        metrics = {
            "ensemble_f1": f1_score(y_true, preds, zero_division=0),
            "ensemble_precision": precision_score(y_true, preds, zero_division=0),
            "ensemble_recall": recall_score(y_true, preds, zero_division=0),
            "ensemble_roc_auc": roc_auc_score(y_true, ensemble) if len(np.unique(y_true)) > 1 else 0,
            "ensemble_avg_precision": average_precision_score(y_true, ensemble) if len(np.unique(y_true)) > 1 else 0,
        }

        # Compare with individual models
        table = Table(title="Ensemble vs Individual Models", show_lines=True)
        table.add_column("Model", style="cyan", width=18)
        table.add_column("F1", width=8)
        table.add_column("AUC-ROC", width=8)
        table.add_column("Weight", width=8)

        for name in self.model_names:
            if name not in model_scores:
                continue
            preds_i = (model_scores[name] >= threshold).astype(int)
            f1_i = f1_score(y_true, preds_i, zero_division=0)
            auc_i = roc_auc_score(y_true, model_scores[name]) if len(np.unique(y_true)) > 1 else 0
            table.add_row(name, f"{f1_i:.4f}", f"{auc_i:.4f}", f"{self.weights.get(name, 0):.3f}")

        table.add_row(
            "[bold]ENSEMBLE[/]",
            f"[bold]{metrics['ensemble_f1']:.4f}[/]",
            f"[bold]{metrics['ensemble_roc_auc']:.4f}[/]",
            "—",
        )
        console.print(table)

        return metrics

    # ── Private methods ─────────────────────────────────────────

    def _weighted_average(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        result = np.zeros_like(next(iter(scores.values())))
        total_weight = 0
        for name in self.model_names:
            if name in scores:
                w = self.weights.get(name, 0)
                result += w * scores[name]
                total_weight += w
        return result / max(total_weight, 1e-8)

    def _rank_average(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        from scipy.stats import rankdata
        ranks = []
        for name in self.model_names:
            if name in scores:
                r = rankdata(scores[name]) / len(scores[name])
                ranks.append(r * self.weights.get(name, 1.0))
        return np.mean(ranks, axis=0)

    def _max_score(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        arrays = [scores[n] for n in self.model_names if n in scores]
        return np.max(arrays, axis=0)

    def _stacking_predict(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        if self.meta_model is None:
            console.print("[yellow]⚠ Stacking not fitted, falling back to weighted_average[/]")
            return self._weighted_average(scores)

        X_meta = np.column_stack([
            scores[name] for name in self.model_names if name in scores
        ])
        return self.meta_model.predict_proba(X_meta)[:, 1]

    def _print_weights(self):
        console.print("  Ensemble weights:")
        for name, weight in sorted(self.weights.items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(20 * weight)
            console.print(f"    {name:20s} {weight:.3f} {bar}")
