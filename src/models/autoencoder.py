"""
Autoencoder Anomaly Detector
==============================
Unsupervised deep learning model for detecting anomalous
transactions that deviate from normal patterns.

The model is trained only on legitimate transactions.
High reconstruction error signals potential fraud.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from rich.console import Console
from sklearn.preprocessing import StandardScaler

from src.models.base_model import AMLBaseModel

console = Console()


class AutoencoderModel(AMLBaseModel):
    """
    Autoencoder for unsupervised AML anomaly detection.

    Architecture:
        Input → 64 → 32 → 16 (bottleneck) → 32 → 64 → Input

    Training strategy:
        - Train on legitimate transactions only
        - Reconstruction error on fraud transactions is higher
        - Threshold reconstruction error to flag anomalies
    """

    def __init__(
        self,
        encoding_dim: int = 16,
        hidden_layers: list[int] | None = None,
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001,
        epochs: int = 50,
        batch_size: int = 256,
        contamination: float = 0.02,
        random_state: int = 42,
        **kwargs,
    ):
        if hidden_layers is None:
            hidden_layers = [64, 32]

        super().__init__(
            model_name="autoencoder",
            model_type="anomaly_detector",
            encoding_dim=encoding_dim,
            hidden_layers=hidden_layers,
            dropout_rate=dropout_rate,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
            contamination=contamination,
            random_state=random_state,
        )
        self.scaler = StandardScaler()
        self.threshold: float = 0.0
        self._input_dim: int = 0

    def _build_model(self) -> Any:
        """Build a scikit-learn based autoencoder using MLPRegressor."""
        from sklearn.neural_network import MLPRegressor

        hidden = self.hyperparams["hidden_layers"]
        encoding = self.hyperparams["encoding_dim"]

        # Encoder + Decoder layers: [64, 32, 16, 32, 64]
        layer_sizes = hidden + [encoding] + hidden[::-1]

        return MLPRegressor(
            hidden_layer_sizes=tuple(layer_sizes),
            activation="relu",
            solver="adam",
            learning_rate_init=self.hyperparams["learning_rate"],
            max_iter=self.hyperparams["epochs"],
            batch_size=self.hyperparams["batch_size"],
            random_state=self.hyperparams["random_state"],
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            verbose=False,
        )

    def _train_impl(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Train autoencoder on legitimate transactions only.
        The model learns to reconstruct normal patterns.
        """
        self._input_dim = X_train.shape[1]

        # Filter to legitimate transactions only
        legit_mask = y_train == 0
        X_legit = X_train[legit_mask]

        console.print(f"  Training on {len(X_legit):,} legitimate transactions")
        console.print(f"  (Excluded {(~legit_mask).sum():,} fraud transactions)")

        # Scale features
        X_scaled = self.scaler.fit_transform(X_legit)

        # Train: reconstruct inputs (autoencoder = predict self)
        self.model.fit(X_scaled, X_scaled)

        # Compute reconstruction errors on training data for threshold
        X_pred = self.model.predict(X_scaled)
        train_errors = np.mean((X_scaled - X_pred) ** 2, axis=1)

        # Set threshold at the (1 - contamination) percentile
        contamination = self.hyperparams["contamination"]
        self.threshold = float(np.percentile(
            train_errors, 100 * (1 - contamination)
        ))

        console.print(f"  Reconstruction error threshold: {self.threshold:.6f}")
        console.print(f"  Mean error (normal): {train_errors.mean():.6f}")
        console.print(f"  Max error (normal):  {train_errors.max():.6f}")

        metrics = {
            "model": "autoencoder",
            "train_samples_legit": int(len(X_legit)),
            "threshold": self.threshold,
            "mean_error": float(train_errors.mean()),
        }

        # If we have validation data, compute error on fraud samples
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            X_val_pred = self.model.predict(X_val_scaled)
            val_errors = np.mean((X_val_scaled - X_val_pred) ** 2, axis=1)

            fraud_mask = y_val == 1
            if fraud_mask.any():
                fraud_error = val_errors[fraud_mask].mean()
                legit_error = val_errors[~fraud_mask].mean()
                console.print(f"  Val fraud error:  {fraud_error:.6f}")
                console.print(f"  Val legit error:  {legit_error:.6f}")
                console.print(f"  Error ratio:      {fraud_error / max(legit_error, 1e-8):.1f}x")
                metrics["val_fraud_error"] = float(fraud_error)
                metrics["val_legit_error"] = float(legit_error)

        return metrics

    def _predict_proba_impl(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores based on reconstruction error.
        Higher error = more likely fraud.

        Returns:
            Normalized anomaly scores in [0, 1].
        """
        X_scaled = self.scaler.transform(X)
        X_pred = self.model.predict(X_scaled)
        errors = np.mean((X_scaled - X_pred) ** 2, axis=1)

        # Normalize: sigmoid-like scaling around threshold
        # score = 1 / (1 + exp(-(error - threshold) / threshold))
        scores = 1.0 / (1.0 + np.exp(
            -(errors - self.threshold) / max(self.threshold, 1e-8)
        ))

        return scores

    def get_reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        """Get raw reconstruction errors (before normalization)."""
        X_scaled = self.scaler.transform(X)
        X_pred = self.model.predict(X_scaled)
        return np.mean((X_scaled - X_pred) ** 2, axis=1)
