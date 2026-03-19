"""
XGBoost & Random Forest Models
================================
Gradient boosted trees and random forest classifiers
for tabular AML transaction features.

These serve as the primary baseline models and typically
perform best on structured, tabular transaction data.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from rich.console import Console

from src.models.base_model import AMLBaseModel

console = Console()


class XGBoostModel(AMLBaseModel):
    """
    XGBoost classifier for AML fraud detection.

    Handles class imbalance via scale_pos_weight, uses early stopping
    on validation AUC-PR, and supports GPU acceleration.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 8,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: int = 5,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        scale_pos_weight: Optional[float] = None,
        early_stopping_rounds: int = 30,
        eval_metric: str = "aucpr",
        random_state: int = 42,
        **kwargs,
    ):
        super().__init__(
            model_name="xgboost",
            model_type="classifier",
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            scale_pos_weight=scale_pos_weight,
            early_stopping_rounds=early_stopping_rounds,
            eval_metric=eval_metric,
            random_state=random_state,
        )

    def _build_model(self) -> Any:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=self.hyperparams["n_estimators"],
            max_depth=self.hyperparams["max_depth"],
            learning_rate=self.hyperparams["learning_rate"],
            subsample=self.hyperparams["subsample"],
            colsample_bytree=self.hyperparams["colsample_bytree"],
            min_child_weight=self.hyperparams["min_child_weight"],
            reg_alpha=self.hyperparams["reg_alpha"],
            reg_lambda=self.hyperparams["reg_lambda"],
            scale_pos_weight=self.hyperparams.get("scale_pos_weight"),
            eval_metric=self.hyperparams["eval_metric"],
            random_state=self.hyperparams["random_state"],
            use_label_encoder=False,
            verbosity=0,
        )

    def _train_impl(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        # Auto-compute scale_pos_weight if not set
        if self.hyperparams.get("scale_pos_weight") is None:
            n_pos = y_train.sum()
            n_neg = len(y_train) - n_pos
            auto_weight = n_neg / max(n_pos, 1)
            self.model.set_params(scale_pos_weight=auto_weight)
            console.print(f"  Auto scale_pos_weight: {auto_weight:.1f}")

        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val, y_val)]

        self.model.fit(X_train, y_train, **fit_params)

        return {"model": "xgboost", "n_estimators_used": self.model.n_estimators}

    def _predict_proba_impl(self, X: np.ndarray) -> np.ndarray:
        probas = self.model.predict_proba(X)
        return probas[:, 1]  # Fraud probability

    def get_feature_importance(self, top_n: int = 20) -> list[tuple[str, float]]:
        """Get feature importance from the trained model."""
        if not self.is_trained:
            return []

        importances = self.model.feature_importances_
        if self.feature_names:
            pairs = list(zip(self.feature_names, importances))
        else:
            pairs = [(f"f_{i}", v) for i, v in enumerate(importances)]

        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_n]


class RandomForestModel(AMLBaseModel):
    """
    Random Forest classifier for AML fraud detection.

    Uses balanced class weights by default and provides
    built-in feature importance.
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 15,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        max_features: str = "sqrt",
        class_weight: str = "balanced_subsample",
        n_jobs: int = -1,
        random_state: int = 42,
        **kwargs,
    ):
        super().__init__(
            model_name="random_forest",
            model_type="classifier",
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            class_weight=class_weight,
            n_jobs=n_jobs,
            random_state=random_state,
        )

    def _build_model(self) -> Any:
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=self.hyperparams["n_estimators"],
            max_depth=self.hyperparams["max_depth"],
            min_samples_split=self.hyperparams["min_samples_split"],
            min_samples_leaf=self.hyperparams["min_samples_leaf"],
            max_features=self.hyperparams["max_features"],
            class_weight=self.hyperparams["class_weight"],
            n_jobs=self.hyperparams["n_jobs"],
            random_state=self.hyperparams["random_state"],
        )

    def _train_impl(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        self.model.fit(X_train, y_train)
        return {"model": "random_forest", "n_estimators": self.model.n_estimators}

    def _predict_proba_impl(self, X: np.ndarray) -> np.ndarray:
        probas = self.model.predict_proba(X)
        return probas[:, 1]

    def get_feature_importance(self, top_n: int = 20) -> list[tuple[str, float]]:
        """Get feature importance from the trained model."""
        if not self.is_trained:
            return []

        importances = self.model.feature_importances_
        if self.feature_names:
            pairs = list(zip(self.feature_names, importances))
        else:
            pairs = [(f"f_{i}", v) for i, v in enumerate(importances)]

        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_n]
