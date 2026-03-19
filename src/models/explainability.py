"""
Model Explainability
=====================
SHAP-based model interpretability for AML detection models.

Provides:
    - SHAP value computation
    - Feature importance ranking
    - Per-prediction explanations
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

console = Console()


def compute_shap_values(
    model,
    X: pd.DataFrame | np.ndarray,
    feature_names: Optional[list[str]] = None,
    max_samples: int = 1000,
) -> dict:
    """
    Compute SHAP values for model explanations.

    Args:
        model: Trained sklearn-compatible model (or XGBoost model).
        X: Feature matrix.
        feature_names: Feature column names.
        max_samples: Max samples for SHAP computation (performance).

    Returns:
        Dict with 'shap_values', 'feature_importance', and 'expected_value'.
    """
    try:
        import shap
    except ImportError:
        console.print("[yellow]⚠ shap not installed. Install with: pip install shap[/]")
        return _fallback_importance(model, feature_names)

    if isinstance(X, pd.DataFrame):
        feature_names = feature_names or list(X.columns)
        X_array = X.values
    else:
        X_array = X

    # Subsample for performance
    if len(X_array) > max_samples:
        indices = np.random.choice(len(X_array), max_samples, replace=False)
        X_sample = X_array[indices]
    else:
        X_sample = X_array

    console.print(f"  Computing SHAP values for {len(X_sample):,} samples...")

    # Choose explainer based on model type
    model_type = type(model).__name__

    if "XGB" in model_type or "Gradient" in model_type:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
    elif "RandomForest" in model_type or "DecisionTree" in model_type:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Fraud class
    else:
        # Kernel SHAP for any model (slower)
        background = shap.sample(X_sample, min(100, len(X_sample)))
        explainer = shap.KernelExplainer(
            model.predict_proba if hasattr(model, "predict_proba") else model.predict,
            background,
        )
        shap_values = explainer.shap_values(X_sample[:min(200, len(X_sample))])
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

    # Compute global feature importance (mean absolute SHAP)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    if feature_names and len(feature_names) == len(mean_abs_shap):
        importance = sorted(
            zip(feature_names, mean_abs_shap),
            key=lambda x: x[1],
            reverse=True,
        )
    else:
        importance = sorted(
            [(f"feature_{i}", v) for i, v in enumerate(mean_abs_shap)],
            key=lambda x: x[1],
            reverse=True,
        )

    result = {
        "shap_values": shap_values,
        "feature_importance": importance,
        "expected_value": getattr(explainer, "expected_value", None),
    }

    _print_shap_importance(importance[:15])

    return result


def explain_prediction(
    model,
    X_single: np.ndarray,
    feature_names: Optional[list[str]] = None,
    background_data: Optional[np.ndarray] = None,
) -> dict:
    """
    Explain a single prediction.

    Returns:
        Dict with feature contributions to the prediction.
    """
    try:
        import shap
    except ImportError:
        console.print("[yellow]⚠ shap not installed[/]")
        return {}

    if X_single.ndim == 1:
        X_single = X_single.reshape(1, -1)

    model_type = type(model).__name__

    if "XGB" in model_type or "RandomForest" in model_type:
        explainer = shap.TreeExplainer(model)
    elif background_data is not None:
        background = shap.sample(background_data, min(100, len(background_data)))
        explainer = shap.KernelExplainer(model.predict_proba, background)
    else:
        return {"error": "Background data needed for non-tree models"}

    shap_values = explainer.shap_values(X_single)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    contributions = shap_values[0]

    if feature_names and len(feature_names) == len(contributions):
        explanation = sorted(
            zip(feature_names, contributions),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
    else:
        explanation = sorted(
            [(f"feature_{i}", v) for i, v in enumerate(contributions)],
            key=lambda x: abs(x[1]),
            reverse=True,
        )

    return {
        "contributions": explanation,
        "base_value": getattr(explainer, "expected_value", None),
    }


def _fallback_importance(
    model,
    feature_names: Optional[list[str]] = None,
) -> dict:
    """Fallback feature importance when SHAP is unavailable."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        if feature_names and len(feature_names) == len(importances):
            importance = sorted(
                zip(feature_names, importances),
                key=lambda x: x[1],
                reverse=True,
            )
        else:
            importance = sorted(
                [(f"feature_{i}", v) for i, v in enumerate(importances)],
                key=lambda x: x[1],
                reverse=True,
            )

        _print_shap_importance(importance[:15])
        return {"feature_importance": importance, "method": "builtin"}

    return {"feature_importance": [], "method": "none"}


def _print_shap_importance(importance: list[tuple[str, float]]):
    """Print formatted feature importance table."""
    table = Table(title="SHAP Feature Importance", show_lines=False)
    table.add_column("Feature", style="cyan", width=35)
    table.add_column("Importance", style="yellow", width=12)
    table.add_column("Bar", width=20)

    max_val = importance[0][1] if importance else 1
    for name, value in importance:
        bar_len = int(15 * value / max(max_val, 1e-8))
        bar = "█" * bar_len
        table.add_row(name, f"{value:.6f}", bar)

    console.print(table)
