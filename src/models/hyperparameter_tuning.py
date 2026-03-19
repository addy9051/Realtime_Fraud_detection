"""
Hyperparameter Tuning
======================
Optuna-based hyperparameter optimization for AML models.

Supports XGBoost, Random Forest, Autoencoder, and Sequence models
with customizable search spaces and pruning.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from rich.console import Console
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

console = Console()


def tune_xgboost(
    X: np.ndarray,
    y: np.ndarray,
    n_trials: int = 50,
    n_folds: int = 3,
    metric: str = "f1",
    random_state: int = 42,
) -> dict:
    """
    Tune XGBoost hyperparameters using Optuna.

    Args:
        X: Feature matrix.
        y: Target labels.
        n_trials: Number of Optuna trials.
        n_folds: CV folds.
        metric: 'f1' or 'roc_auc'.
        random_state: Seed.

    Returns:
        Best hyperparameters dict.
    """
    try:
        import optuna
        from xgboost import XGBClassifier

        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        console.print("[yellow]⚠ optuna or xgboost not installed[/]")
        return _default_xgboost_params()

    console.print(f"\n[bold]🔍 Tuning XGBoost ({n_trials} trials, {n_folds}-fold CV)...[/]")

    n_pos = y.sum()
    n_neg = len(y) - n_pos
    default_spw = n_neg / max(n_pos, 1)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", default_spw * 0.5, default_spw * 2.0
            ),
        }

        model = XGBClassifier(
            **params,
            eval_metric="aucpr",
            random_state=random_state,
            use_label_encoder=False,
            verbosity=0,
        )

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        scores = []

        for train_idx, val_idx in skf.split(X, y):
            X_t, X_v = X[train_idx], X[val_idx]
            y_t, y_v = y[train_idx], y[val_idx]

            model.fit(X_t, y_t, eval_set=[(X_v, y_v)], verbose=False)
            probas = model.predict_proba(X_v)[:, 1]

            if metric == "f1":
                preds = (probas >= 0.5).astype(int)
                scores.append(f1_score(y_v, preds, zero_division=0))
            else:
                scores.append(roc_auc_score(y_v, probas))

        return np.mean(scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    console.print(f"  Best {metric}: {study.best_value:.4f}")
    console.print(f"  Best params: {best}")

    return best


def tune_random_forest(
    X: np.ndarray,
    y: np.ndarray,
    n_trials: int = 30,
    n_folds: int = 3,
    random_state: int = 42,
) -> dict:
    """Tune Random Forest hyperparameters."""
    try:
        import optuna
        from sklearn.ensemble import RandomForestClassifier

        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        console.print("[yellow]⚠ optuna not installed[/]")
        return _default_rf_params()

    console.print(f"\n[bold]🔍 Tuning Random Forest ({n_trials} trials)...[/]")

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 5, 25),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            "class_weight": trial.suggest_categorical(
                "class_weight", ["balanced", "balanced_subsample"]
            ),
        }

        model = RandomForestClassifier(
            **params, n_jobs=-1, random_state=random_state
        )

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        scores = []

        for train_idx, val_idx in skf.split(X, y):
            model.fit(X[train_idx], y[train_idx])
            probas = model.predict_proba(X[val_idx])[:, 1]
            preds = (probas >= 0.5).astype(int)
            scores.append(f1_score(y[val_idx], preds, zero_division=0))

        return np.mean(scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    console.print(f"  Best F1: {study.best_value:.4f}")
    return study.best_params


def _default_xgboost_params() -> dict:
    """Sensible defaults if Optuna is unavailable."""
    return {
        "n_estimators": 500,
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
    }


def _default_rf_params() -> dict:
    return {
        "n_estimators": 300,
        "max_depth": 15,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
    }
