"""
Behavioural Features
=====================
Temporal patterns, geo-risk scoring, and burst detection
for AML transaction analysis.

Feature categories:
    - Time features: hour, day, weekend, night
    - Burst detection: activity variance, burst scoring
    - Geo-risk: FATF-based country risk scores
    - Recency: days since last transaction, account age
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from rich.console import Console

from src.features.geo_risk_data import get_country_risk_score, get_risk_category

console = Console()


def compute_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract time-based features from transaction timestamps.

    Features:
        - hour_of_day: Hour (0–23)
        - day_of_week: Day (0=Monday, 6=Sunday)
        - is_weekend: Saturday or Sunday
        - is_night: Between 22:00–06:00 (higher fraud risk)
        - is_business_hours: 09:00–17:00 weekdays
        - hour_sin, hour_cos: Cyclical encoding of hour
        - day_sin, day_cos: Cyclical encoding of day
    """
    result = df.copy()

    if "timestamp" not in result.columns:
        console.print("  ⚠ No timestamp column — generating from step")
        # PaySim: 1 step = 1 hour, starting from step 0
        base_ts = pd.Timestamp("2024-01-01")
        result["timestamp"] = result["step"].apply(
            lambda s: base_ts + pd.Timedelta(hours=int(s))
        )

    if not pd.api.types.is_datetime64_any_dtype(result["timestamp"]):
        result["timestamp"] = pd.to_datetime(result["timestamp"])

    result["hour_of_day"] = result["timestamp"].dt.hour
    result["day_of_week"] = result["timestamp"].dt.dayofweek
    result["is_weekend"] = (result["day_of_week"] >= 5).astype(int)
    result["is_night"] = (
        (result["hour_of_day"] >= 22) | (result["hour_of_day"] < 6)
    ).astype(int)
    result["is_business_hours"] = (
        (result["hour_of_day"] >= 9)
        & (result["hour_of_day"] < 17)
        & (result["day_of_week"] < 5)
    ).astype(int)

    # Cyclical encoding for time features (preserves continuity)
    result["hour_sin"] = np.sin(2 * np.pi * result["hour_of_day"] / 24)
    result["hour_cos"] = np.cos(2 * np.pi * result["hour_of_day"] / 24)
    result["day_sin"] = np.sin(2 * np.pi * result["day_of_week"] / 7)
    result["day_cos"] = np.cos(2 * np.pi * result["day_of_week"] / 7)

    return result


def compute_burst_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect burst activity patterns per account.

    Features:
        - tx_per_hour_mean: Average transactions per hour for the sender
        - tx_per_hour_std: Std dev of hourly tx count
        - burst_score: (current_hour_count - mean) / (std + 1)
        - is_burst: burst_score > 2.0
        - activity_regularity: 1 / (std + 1), lower = more irregular
    """
    result = df.copy()

    if not pd.api.types.is_datetime64_any_dtype(result["timestamp"]):
        result["timestamp"] = pd.to_datetime(result["timestamp"])

    # Compute hourly transaction counts per sender
    result["tx_hour_key"] = (
        result["sender_id"] + "_"
        + result["timestamp"].dt.floor("h").astype(str)
    )

    hourly_counts = result.groupby("tx_hour_key").size().reset_index(name="hourly_tx_count")
    result = result.merge(hourly_counts, on="tx_hour_key", how="left")

    # Per-sender stats
    sender_stats = (
        result.groupby("sender_id")["hourly_tx_count"]
        .agg(["mean", "std"])
        .reset_index()
    )
    sender_stats.columns = ["sender_id", "tx_per_hour_mean", "tx_per_hour_std"]
    sender_stats["tx_per_hour_std"] = sender_stats["tx_per_hour_std"].fillna(0)

    result = result.merge(sender_stats, on="sender_id", how="left")

    # Burst score
    result["burst_score"] = (
        (result["hourly_tx_count"] - result["tx_per_hour_mean"])
        / (result["tx_per_hour_std"] + 1)
    )
    result["is_burst"] = (result["burst_score"] > 2.0).astype(int)

    # Activity regularity
    result["activity_regularity"] = 1.0 / (result["tx_per_hour_std"] + 1)

    # Cleanup temp column
    result.drop(columns=["tx_hour_key", "hourly_tx_count"], inplace=True)

    return result


def compute_geo_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute geo-risk features using FATF jurisdiction data.

    Features:
        - sender_geo_risk: Risk score for sender's country
        - receiver_geo_risk: Risk score for receiver's country (if available)
        - cross_border_flag: Sender and receiver in different countries
        - max_geo_risk: Max of sender/receiver risk
        - geo_risk_category: 'BLACKLISTED', 'HIGH', 'ELEVATED', 'LOW'
    """
    result = df.copy()

    # Assign country codes if not present (random for synthetic data)
    if "country_code" not in result.columns or result["country_code"].isna().all():
        import random
        random.seed(42)

        # Simulate: 85% US, 10% other low-risk, 5% high-risk
        countries = ["US"] * 85 + ["GB", "DE", "CA", "AU", "JP", "FR", "IN", "BR", "SG"] * 1 + [
            "IR", "KP", "PK", "PA", "NG", "SS", "AF", "SY"
        ]
        # Enough to cover; we'll weight them
        low_risk = ["US", "GB", "DE", "CA", "AU", "JP", "FR", "IN", "BR", "SG"]
        high_risk = ["IR", "KP", "PK", "PA", "NG", "SS", "AF", "SY", "MM", "HT"]

        weights = [0.85] + [0.01] * 9 + [0.005] * 10
        all_countries = low_risk + high_risk

        result["country_code"] = [
            random.choices(all_countries, weights=weights, k=1)[0]
            for _ in range(len(result))
        ]

    result["sender_geo_risk"] = result["country_code"].apply(get_country_risk_score)

    # Receiver geo-risk (if country info available)
    if "receiver_country_code" in result.columns:
        result["receiver_geo_risk"] = result["receiver_country_code"].apply(
            get_country_risk_score
        )
        result["cross_border_flag"] = (
            result["country_code"] != result["receiver_country_code"]
        ).astype(int)
    else:
        result["receiver_geo_risk"] = 0.1  # Default low risk
        result["cross_border_flag"] = 0

    result["max_geo_risk"] = result[["sender_geo_risk", "receiver_geo_risk"]].max(axis=1)
    result["geo_risk_category"] = result["country_code"].apply(get_risk_category)

    return result


def compute_recency_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute recency/time-since features per account.

    Features:
        - time_since_last_tx: Seconds since sender's previous transaction
        - tx_gap_zscore: Z-score of time gap (flags unusual timing)
        - is_first_tx: Whether this is the sender's first ever transaction
    """
    result = df.copy()

    if not pd.api.types.is_datetime64_any_dtype(result["timestamp"]):
        result["timestamp"] = pd.to_datetime(result["timestamp"])

    result = result.sort_values(["sender_id", "timestamp"]).reset_index(drop=True)

    # Time since last transaction per sender
    result["prev_timestamp"] = result.groupby("sender_id")["timestamp"].shift(1)
    result["time_since_last_tx"] = (
        (result["timestamp"] - result["prev_timestamp"]).dt.total_seconds().fillna(-1)
    )
    result["is_first_tx"] = (result["time_since_last_tx"] < 0).astype(int)
    result["time_since_last_tx"] = result["time_since_last_tx"].clip(lower=0)

    # Z-score of time gap per sender
    sender_gap_stats = (
        result[result["time_since_last_tx"] > 0]
        .groupby("sender_id")["time_since_last_tx"]
        .agg(["mean", "std"])
        .reset_index()
    )
    sender_gap_stats.columns = ["sender_id", "gap_mean", "gap_std"]
    result = result.merge(sender_gap_stats, on="sender_id", how="left")

    result["tx_gap_zscore"] = result.apply(
        lambda r: (
            (r["time_since_last_tx"] - r["gap_mean"]) / (r["gap_std"] + 1)
            if pd.notna(r["gap_mean"]) and r["time_since_last_tx"] > 0
            else 0.0
        ),
        axis=1,
    )

    result.drop(columns=["prev_timestamp", "gap_mean", "gap_std"], inplace=True)

    return result


def extract_all_behavioural_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all behavioural feature extractors.

    Args:
        df: Transaction DataFrame with standard columns.

    Returns:
        DataFrame with all behavioural features appended.
    """
    console.print("[bold]🧠 Extracting behavioural features...[/]")

    df = compute_temporal_features(df)
    console.print("  ✓ Temporal features (hour, day, weekend, night + cyclical encoding)")

    df = compute_burst_features(df)
    console.print("  ✓ Burst detection features")

    df = compute_geo_risk_features(df)
    console.print("  ✓ Geo-risk features (FATF-based country scoring)")

    df = compute_recency_features(df)
    console.print("  ✓ Recency features (time gaps, first-tx flag)")

    behaviour_cols = [
        c for c in df.columns
        if any(prefix in c for prefix in [
            "hour_", "day_", "is_weekend", "is_night", "is_business",
            "burst", "tx_per_hour", "activity_",
            "geo_risk", "cross_border", "sender_geo", "receiver_geo",
            "time_since", "is_first", "tx_gap",
        ])
    ]
    console.print(f"  Total behavioural features: {len(behaviour_cols)}")

    return df
