"""
Class Imbalance Handling
=========================
Strategies for handling severe class imbalance in AML datasets.
Fraud transactions are typically ~1% of total data.

Strategies:
    - SMOTE (Synthetic Minority Oversampling Technique)
    - ADASYN (Adaptive Synthetic Sampling)
    - Cost-sensitive class weights
    - Stratified sampling
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from rich.console import Console

console = Console()


def compute_class_weights(
    y: pd.Series | np.ndarray,
    strategy: str = "balanced",
) -> dict[int, float]:
    """
    Compute class weights for cost-sensitive learning.

    Args:
        y: Target labels (0 = legitimate, 1 = fraud).
        strategy: 'balanced' (sklearn-style) or 'sqrt' (square root balanced).

    Returns:
        Dict mapping class label to weight. Example: {0: 0.51, 1: 49.5}
    """
    y = np.asarray(y)
    classes = np.unique(y)
    n_samples = len(y)
    n_classes = len(classes)

    if strategy == "balanced":
        # sklearn-style balanced: n_samples / (n_classes * count_per_class)
        weights = {}
        for cls in classes:
            count = (y == cls).sum()
            weights[int(cls)] = n_samples / (n_classes * count)
    elif strategy == "sqrt":
        # Dampened version: sqrt of balanced weights
        weights = {}
        for cls in classes:
            count = (y == cls).sum()
            weights[int(cls)] = np.sqrt(n_samples / (n_classes * count))
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return weights


def apply_smote(
    X: pd.DataFrame,
    y: pd.Series,
    sampling_strategy: float = 0.5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTE (Synthetic Minority Oversampling Technique).

    Creates synthetic fraud examples by interpolating between
    existing minority class instances.

    Args:
        X: Feature matrix (numerical columns only).
        y: Target labels.
        sampling_strategy: Desired ratio of minority/majority after resampling.
            0.5 means minority will be 50% of majority count.
        random_state: Random seed.

    Returns:
        Resampled (X, y) tuple.
    """
    try:
        from imblearn.over_sampling import SMOTE  # type: ignore

        smote = SMOTE(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
            k_neighbors=5,
        )
        X_res, y_res = smote.fit_resample(X, y)

        console.print(f"  SMOTE: {len(X)} → {len(X_res)} samples")
        console.print(f"    Minority: {(y == 1).sum()} → {(y_res == 1).sum()}")

        return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)

    except ImportError:
        console.print("[yellow]⚠ imblearn not installed. Install with: pip install imbalanced-learn[/]")
        return X, y


def apply_adasyn(
    X: pd.DataFrame,
    y: pd.Series,
    sampling_strategy: float = 0.5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Apply ADASYN (Adaptive Synthetic Sampling).

    Like SMOTE but generates more synthetic samples near the
    decision boundary where minority class is harder to learn.

    Args:
        X: Feature matrix.
        y: Target labels.
        sampling_strategy: Desired minority/majority ratio.
        random_state: Random seed.

    Returns:
        Resampled (X, y) tuple.
    """
    try:
        from imblearn.over_sampling import ADASYN  # type: ignore

        adasyn = ADASYN(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
            n_neighbors=5,
        )
        X_res, y_res = adasyn.fit_resample(X, y)

        console.print(f"  ADASYN: {len(X)} → {len(X_res)} samples")
        console.print(f"    Minority: {(y == 1).sum()} → {(y_res == 1).sum()}")

        return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)

    except ImportError:
        console.print("[yellow]⚠ imblearn not installed.[/]")
        return X, y


def apply_random_undersampling(
    X: pd.DataFrame,
    y: pd.Series,
    sampling_strategy: float = 0.5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Apply random undersampling of the majority class.

    Args:
        X: Feature matrix.
        y: Target labels.
        sampling_strategy: Desired minority/majority ratio.
        random_state: Random seed.

    Returns:
        Resampled (X, y) tuple.
    """
    try:
        from imblearn.under_sampling import RandomUnderSampler  # type: ignore

        rus = RandomUnderSampler(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )
        X_res, y_res = rus.fit_resample(X, y)

        console.print(f"  Undersampling: {len(X)} → {len(X_res)} samples")
        console.print(f"    Majority: {(y == 0).sum()} → {(y_res == 0).sum()}")

        return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)

    except ImportError:
        console.print("[yellow]⚠ imblearn not installed.[/]")
        return X, y


def apply_smote_enn(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTEENN — SMOTE oversampling + ENN (Edited Nearest Neighbours)
    undersampling. Cleans noisy synthetic samples.

    Returns:
        Resampled (X, y) tuple.
    """
    try:
        from imblearn.combine import SMOTEENN  # type: ignore

        smote_enn = SMOTEENN(random_state=random_state)
        X_res, y_res = smote_enn.fit_resample(X, y)

        console.print(f"  SMOTEENN: {len(X)} → {len(X_res)} samples")
        console.print(f"    Fraud: {(y == 1).sum()} → {(y_res == 1).sum()}")

        return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)

    except ImportError:
        console.print("[yellow]⚠ imblearn not installed.[/]")
        return X, y


def get_stratified_sample(
    df: pd.DataFrame,
    target_col: str = "is_fraud",
    n_samples: int = 10_000,
    fraud_ratio: Optional[float] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Create a stratified sample maintaining class ratios.

    Args:
        df: Full DataFrame.
        target_col: Name of target column.
        n_samples: Total samples to draw.
        fraud_ratio: If set, oversample fraud to this ratio. Otherwise maintain original.
        random_state: Random seed.

    Returns:
        Stratified sample DataFrame.
    """
    fraud = df[df[target_col] == 1]
    legit = df[df[target_col] == 0]

    if fraud_ratio is not None:
        n_fraud = int(n_samples * fraud_ratio)
        n_legit = n_samples - n_fraud
    else:
        # Maintain original ratio
        original_ratio = len(fraud) / len(df)
        n_fraud = int(n_samples * original_ratio)
        n_legit = n_samples - n_fraud

    # Sample with replacement if needed
    fraud_sample = fraud.sample(
        n=min(n_fraud, len(fraud)),
        random_state=random_state,
        replace=n_fraud > len(fraud),
    )
    legit_sample = legit.sample(
        n=min(n_legit, len(legit)),
        random_state=random_state,
    )

    result = pd.concat([fraud_sample, legit_sample]).sample(
        frac=1, random_state=random_state
    ).reset_index(drop=True)

    console.print(f"  Stratified sample: {len(result):,} records")
    console.print(f"    Fraud: {len(fraud_sample):,} ({len(fraud_sample)/len(result):.1%})")
    console.print(f"    Legit: {len(legit_sample):,} ({len(legit_sample)/len(result):.1%})")

    return result


def print_class_distribution(
    y: pd.Series | np.ndarray,
    label: str = "Dataset",
) -> dict:
    """Print and return class distribution statistics."""
    y = np.asarray(y)
    n_total = len(y)
    n_fraud = (y == 1).sum()
    n_legit = (y == 0).sum()
    ratio = n_fraud / max(n_legit, 1)

    console.print(f"\n  [bold]{label} Class Distribution[/]")
    console.print(f"    Total:     {n_total:,}")
    console.print(f"    Legitimate: {n_legit:,} ({n_legit/n_total:.2%})")
    console.print(f"    Fraud:     {n_fraud:,} ({n_fraud/n_total:.2%})")
    console.print(f"    Imbalance: 1:{n_legit // max(n_fraud, 1)}")

    return {
        "total": n_total,
        "fraud": int(n_fraud),
        "legitimate": int(n_legit),
        "fraud_rate": n_fraud / n_total,
        "imbalance_ratio": ratio,
    }
