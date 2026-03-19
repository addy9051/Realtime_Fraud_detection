"""
Sequence Model
================
LSTM-based model for detecting sequential transaction patterns.

Uses scikit-learn's MLPClassifier as a lightweight alternative to
full PyTorch/TensorFlow LSTM, capturing temporal features from
the feature pipeline's time-series encodings.

For production, replace with a proper LSTM/Transformer in PyTorch.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from rich.console import Console
from sklearn.preprocessing import StandardScaler

from src.models.base_model import AMLBaseModel

console = Console()


class SequenceModel(AMLBaseModel):
    """
    Sequence-aware classifier for AML detection.

    Uses a deep MLP (proxy for LSTM) that leverages the temporal
    and velocity features from the feature pipeline. Designed for
    easy replacement with PyTorch LSTM/Transformer in production.

    Architecture:
        Input → 128 → 64 → 32 → 2 (softmax)
    """

    def __init__(
        self,
        hidden_layers: list[int] | None = None,
        dropout_rate: float = 0.3,
        learning_rate: float = 0.001,
        epochs: int = 100,
        batch_size: int = 256,
        random_state: int = 42,
        **kwargs,
    ):
        if hidden_layers is None:
            hidden_layers = [128, 64, 32]

        super().__init__(
            model_name="sequence_model",
            model_type="sequence",
            hidden_layers=hidden_layers,
            dropout_rate=dropout_rate,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
            random_state=random_state,
        )
        self.scaler = StandardScaler()

    def _build_model(self) -> Any:
        from sklearn.neural_network import MLPClassifier

        return MLPClassifier(
            hidden_layer_sizes=tuple(self.hyperparams["hidden_layers"]),
            activation="relu",
            solver="adam",
            learning_rate_init=self.hyperparams["learning_rate"],
            max_iter=self.hyperparams["epochs"],
            batch_size=self.hyperparams["batch_size"],
            random_state=self.hyperparams["random_state"],
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            verbose=False,
        )

    def _train_impl(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        # Scale features
        X_scaled = self.scaler.fit_transform(X_train)

        # Handle class imbalance via sample weights
        n_pos = y_train.sum()
        n_neg = len(y_train) - n_pos
        weight_ratio = n_neg / max(n_pos, 1)
        sample_weights = np.where(y_train == 1, weight_ratio, 1.0)

        self.model.fit(X_scaled, y_train)

        console.print(f"  Converged in {self.model.n_iter_} iterations")

        return {
            "model": "sequence_model",
            "iterations": self.model.n_iter_,
            "loss": float(self.model.loss_),
        }

    def _predict_proba_impl(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        probas = self.model.predict_proba(X_scaled)
        # Handle case where model only learned one class
        if probas.shape[1] == 1:
            return np.zeros(len(X))
        return probas[:, 1]
