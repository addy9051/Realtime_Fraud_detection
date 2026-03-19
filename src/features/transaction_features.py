"""
Transaction Features
=====================
Extract per-transaction and per-account aggregated features
from raw transaction data for ML model training.

Feature categories:
    - Amount features (log, z-score, ratios)
    - Velocity features (counts & sums over time windows)
    - Structuring indicators (near-threshold, round amounts)
    - Balance anomalies (mismatches, zero-balance senders)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from rich.console import Console

console = Console()

# ── Constants ───────────────────────────────────────────────────────

CTR_THRESHOLD = 10_000.0      # US Currency Transaction Report threshold
STRUCTURING_LOWER = 7_000.0   # Lower bound for structuring detection
ROUND_AMOUNT_TOLERANCE = 0.01 # Tolerance for "round" amount detection


def compute_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute amount-based features for each transaction.

    Features:
        - log_amount: Natural log of transaction amount (reduces skew)
        - amount_zscore: Z-score of amount within the dataset
        - amount_to_balance_ratio: amount / sender_old_balance
        - balance_delta: Expected vs actual balance change
        - balance_mismatch: Boolean flag if delta doesn't match
        - zero_balance_sender: Sender had zero balance before txn
        - high_amount_flag: Amount > 95th percentile
    """
    result = df.copy()

    # Log-transform amount (add 1 to avoid log(0))
    result["log_amount"] = np.log1p(result["amount"])

    # Z-score within dataset
    mean_amt = result["amount"].mean()
    std_amt = result["amount"].std()
    result["amount_zscore"] = (
        (result["amount"] - mean_amt) / std_amt if std_amt > 0 else 0.0
    )

    # Amount-to-balance ratio (how much of balance is being moved)
    result["amount_to_balance_ratio"] = result.apply(
        lambda r: (
            r["amount"] / r["sender_old_balance"]
            if r["sender_old_balance"] > 0
            else 10.0  # Anomaly: spending from zero balance
        ),
        axis=1,
    )
    # Cap at 10.0 for stability
    result["amount_to_balance_ratio"] = result["amount_to_balance_ratio"].clip(upper=10.0)

    # Balance delta check
    result["expected_sender_new"] = result["sender_old_balance"] - result["amount"]
    result["balance_delta"] = abs(
        result["sender_new_balance"] - result["expected_sender_new"]
    )
    result["balance_mismatch"] = (result["balance_delta"] > 1.0).astype(int)
    result.drop(columns=["expected_sender_new"], inplace=True)

    # Zero balance sender
    result["zero_balance_sender"] = (result["sender_old_balance"] == 0).astype(int)

    # High amount flag (95th percentile)
    p95 = result["amount"].quantile(0.95)
    result["high_amount_flag"] = (result["amount"] > p95).astype(int)

    return result


def compute_velocity_features(
    df: pd.DataFrame,
    windows_hours: list[int] = [1, 6, 24],
) -> pd.DataFrame:
    """
    Compute transaction velocity features per account over time windows.

    For each window (1h, 6h, 24h), computes:
        - tx_count_{window}h: Number of transactions in window
        - amount_sum_{window}h: Total amount in window
        - amount_avg_{window}h: Average amount in window
        - amount_max_{window}h: Max single transaction in window
        - unique_receivers_{window}h: Distinct receivers in window

    Requires 'timestamp' column as datetime and 'sender_id'.
    """
    result = df.copy()

    # Ensure timestamp is datetime
    if not pd.api.types.is_datetime64_any_dtype(result["timestamp"]):
        result["timestamp"] = pd.to_datetime(result["timestamp"])

    # Sort by sender and timestamp for rolling windows
    result = result.sort_values(["sender_id", "timestamp"]).reset_index(drop=True)

    for window_h in windows_hours:
        window_td = pd.Timedelta(hours=window_h)
        suffix = f"_{window_h}h"

        # Initialize columns
        result[f"tx_count{suffix}"] = 1
        result[f"amount_sum{suffix}"] = result["amount"]
        result[f"amount_avg{suffix}"] = result["amount"]
        result[f"amount_max{suffix}"] = result["amount"]
        result[f"unique_receivers{suffix}"] = 1

        # Group by sender and compute rolling window stats
        for sender_id, group in result.groupby("sender_id"):
            if len(group) < 2:
                continue

            indices = group.index.tolist()
            timestamps = group["timestamp"].values
            amounts = group["amount"].values
            receivers = group["receiver_id"].values

            for i, idx in enumerate(indices):
                current_ts = timestamps[i]
                window_start = current_ts - window_td

                # Find transactions within the window
                mask = (timestamps[:i+1] >= window_start) & (timestamps[:i+1] <= current_ts)
                window_amounts = amounts[:i+1][mask]
                window_receivers = receivers[:i+1][mask]

                result.at[idx, f"tx_count{suffix}"] = len(window_amounts)
                result.at[idx, f"amount_sum{suffix}"] = float(window_amounts.sum())
                result.at[idx, f"amount_avg{suffix}"] = float(window_amounts.mean())
                result.at[idx, f"amount_max{suffix}"] = float(window_amounts.max())
                result.at[idx, f"unique_receivers{suffix}"] = len(set(window_receivers))

    return result


def compute_structuring_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect transaction structuring patterns (smurfing).

    Features:
        - near_threshold_flag: Amount is 70–100% of CTR threshold ($10K)
        - round_amount_flag: Amount is a round number (e.g., $5000, $9000)
        - amount_just_below: abs(amount - CTR_THRESHOLD), only if below
        - structuring_score: Composite score combining indicators
    """
    result = df.copy()

    # Near CTR threshold
    result["near_threshold_flag"] = (
        (result["amount"] >= STRUCTURING_LOWER)
        & (result["amount"] < CTR_THRESHOLD)
    ).astype(int)

    # Round amount detection (divisible by 100 or 500 or 1000)
    result["round_amount_flag"] = (
        (result["amount"] % 1000 < ROUND_AMOUNT_TOLERANCE)
        | (result["amount"] % 500 < ROUND_AMOUNT_TOLERANCE)
        | (result["amount"] % 100 < ROUND_AMOUNT_TOLERANCE)
    ).astype(int)

    # Distance below CTR threshold
    result["amount_just_below"] = result["amount"].apply(
        lambda x: max(0, CTR_THRESHOLD - x) if x < CTR_THRESHOLD else 0
    )

    # Normalize to 0-1 (closer to threshold = higher score)
    result["threshold_proximity_score"] = result["amount"].apply(
        lambda x: max(0, 1 - abs(CTR_THRESHOLD - x) / CTR_THRESHOLD) if x < CTR_THRESHOLD * 1.2 else 0
    )

    # Composite structuring score
    result["structuring_score"] = (
        result["near_threshold_flag"] * 0.4
        + result["round_amount_flag"] * 0.2
        + result["threshold_proximity_score"] * 0.4
    )

    return result


def compute_balance_anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect balance-related anomalies.

    Features:
        - sender_balance_drain: Percentage of balance spent (amount/old_balance)
        - receiver_balance_surge: amount / (receiver_old_balance + 1)
        - large_balance_change: Flag if >50% of balance moved
    """
    result = df.copy()

    # Sender drain ratio
    result["sender_balance_drain"] = result.apply(
        lambda r: r["amount"] / r["sender_old_balance"]
        if r["sender_old_balance"] > 0 else 1.0,
        axis=1,
    ).clip(upper=1.0)

    # Receiver surge ratio
    result["receiver_balance_surge"] = (
        result["amount"] / (result["receiver_old_balance"] + 1.0)
    )

    # Large balance change flag
    result["large_balance_change"] = (result["sender_balance_drain"] > 0.5).astype(int)

    return result


def extract_all_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all transaction feature extractors and return enriched DataFrame.

    Args:
        df: Raw transaction DataFrame with standard columns.

    Returns:
        DataFrame with all transaction features appended.
    """
    console.print("[bold]📊 Extracting transaction features...[/]")

    df = compute_amount_features(df)
    console.print("  ✓ Amount features")

    df = compute_structuring_features(df)
    console.print("  ✓ Structuring features")

    df = compute_balance_anomaly_features(df)
    console.print("  ✓ Balance anomaly features")

    # Velocity features are expensive — only compute if timestamp exists
    if "timestamp" in df.columns:
        df = compute_velocity_features(df, windows_hours=[1, 6, 24])
        console.print("  ✓ Velocity features (1h, 6h, 24h windows)")
    else:
        console.print("  ⚠ Skipping velocity features (no timestamp column)")

    feature_cols = [c for c in df.columns if c not in [
        "step", "type", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
        "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
    ]]
    console.print(f"  Total features: {len(feature_cols)}")

    return df
