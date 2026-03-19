"""
Feature Pipeline Orchestrator
===============================
End-to-end pipeline that chains all feature extractors
and produces ML-ready feature matrices.

Usage:
    python -m src.features.pipeline --input data/raw/paysim_sample.csv --output data/features/
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import click
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.features.transaction_features import extract_all_transaction_features
from src.features.graph_features import extract_all_graph_features, merge_graph_features_with_transactions
from src.features.behavioural_features import extract_all_behavioural_features
from src.features.imbalance import compute_class_weights, print_class_distribution

console = Console()


# ── Feature column groups (for reference in later phases) ───────────

TRANSACTION_FEATURE_COLS = [
    "log_amount", "amount_zscore", "amount_to_balance_ratio",
    "balance_delta", "balance_mismatch", "zero_balance_sender",
    "high_amount_flag",
    "near_threshold_flag", "round_amount_flag", "amount_just_below",
    "threshold_proximity_score", "structuring_score",
    "sender_balance_drain", "receiver_balance_surge", "large_balance_change",
]

VELOCITY_FEATURE_COLS = [
    "tx_count_1h", "amount_sum_1h", "amount_avg_1h", "amount_max_1h", "unique_receivers_1h",
    "tx_count_6h", "amount_sum_6h", "amount_avg_6h", "amount_max_6h", "unique_receivers_6h",
    "tx_count_24h", "amount_sum_24h", "amount_avg_24h", "amount_max_24h", "unique_receivers_24h",
]

GRAPH_FEATURE_COLS = [
    "sender_graph_in_degree", "sender_graph_out_degree", "sender_graph_total_degree",
    "sender_graph_degree_ratio", "sender_graph_pagerank", "sender_graph_betweenness",
    "sender_graph_community_id", "sender_graph_community_size",
    "sender_graph_inter_community_ratio",
    "sender_graph_unique_counterparties", "sender_graph_avg_neighbour_degree",
    "sender_graph_clustering_coefficient",
    "sender_graph_fraud_neighbour_count", "sender_graph_fraud_neighbour_ratio",
]

BEHAVIOURAL_FEATURE_COLS = [
    "hour_of_day", "day_of_week", "is_weekend", "is_night", "is_business_hours",
    "hour_sin", "hour_cos", "day_sin", "day_cos",
    "tx_per_hour_mean", "tx_per_hour_std", "burst_score", "is_burst",
    "activity_regularity",
    "sender_geo_risk", "receiver_geo_risk", "cross_border_flag", "max_geo_risk",
    "time_since_last_tx", "is_first_tx", "tx_gap_zscore",
]

ALL_FEATURE_COLS = (
    TRANSACTION_FEATURE_COLS
    + VELOCITY_FEATURE_COLS
    + GRAPH_FEATURE_COLS
    + BEHAVIOURAL_FEATURE_COLS
)

# Columns to exclude from ML features (identifiers, raw values, labels)
EXCLUDE_COLS = {
    "transaction_id", "sender_id", "sender_name", "receiver_id", "receiver_name",
    "country_code", "receiver_country_code", "geo_risk_category",
    "is_fraud", "is_flagged_fraud", "risk_score", "timestamp",
    "step",
}


def load_raw_data(input_path: str | Path) -> pd.DataFrame:
    """Load raw transaction data from CSV."""
    input_path = Path(input_path)
    console.print(f"\n[bold]📂 Loading raw data from:[/] {input_path}")

    df = pd.read_csv(input_path)

    # Standardize column names (handle PaySim format)
    rename_map = {
        "type": "transaction_type",
        "nameOrig": "sender_id",
        "oldbalanceOrg": "sender_old_balance",
        "newbalanceOrig": "sender_new_balance",
        "nameDest": "receiver_id",
        "oldbalanceDest": "receiver_old_balance",
        "newbalanceDest": "receiver_new_balance",
        "isFraud": "is_fraud",
        "isFlaggedFraud": "is_flagged_fraud",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Add timestamp from step if not present
    if "timestamp" not in df.columns and "step" in df.columns:
        base_ts = pd.Timestamp("2024-01-01")
        df["timestamp"] = df["step"].apply(
            lambda s: base_ts + pd.Timedelta(hours=int(s))
        )

    console.print(f"  Records: {len(df):,}")
    console.print(f"  Columns: {list(df.columns)}")

    return df


def run_feature_pipeline(
    df: pd.DataFrame,
    include_velocity: bool = True,
    include_graph: bool = True,
    sample_for_velocity: Optional[int] = None,
) -> pd.DataFrame:
    """
    Run the complete feature engineering pipeline.

    Args:
        df: Raw transaction DataFrame.
        include_velocity: Compute velocity features (slower).
        include_graph: Compute graph features.
        sample_for_velocity: If set, only compute velocity on first N rows.

    Returns:
        Feature-enriched DataFrame.
    """
    console.print("\n[bold]═══════════════════════════════════════[/]")
    console.print("[bold]  AML Feature Engineering Pipeline[/]")
    console.print("[bold]═══════════════════════════════════════[/]\n")

    # Print initial class distribution
    if "is_fraud" in df.columns:
        print_class_distribution(df["is_fraud"], "Input Data")

    # ── Step 1: Transaction Features ───────────────────────────
    if sample_for_velocity and len(df) > sample_for_velocity:
        console.print(f"\n[yellow]⚠ Sampling {sample_for_velocity:,} rows for velocity features[/]")
        velocity_df = df.head(sample_for_velocity).copy()
    else:
        velocity_df = df.copy()

    df = extract_all_transaction_features(
        velocity_df if sample_for_velocity else df
    )

    # ── Step 2: Graph Features ─────────────────────────────────
    if include_graph:
        graph_features = extract_all_graph_features(df)
        df = merge_graph_features_with_transactions(df, graph_features)

    # ── Step 3: Behavioural Features ───────────────────────────
    df = extract_all_behavioural_features(df)

    # ── Step 4: Final cleanup ──────────────────────────────────
    console.print("\n[bold]🧹 Final cleanup...[/]")

    # Drop non-feature columns for ML readiness report
    all_cols = set(df.columns)
    feature_cols = all_cols - EXCLUDE_COLS
    num_features = sum(
        1 for c in feature_cols
        if df[c].dtype in [np.float64, np.int64, np.float32, np.int32, float, int]
    )

    # Fill remaining NaN with 0
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)

    # Replace inf with large finite values
    df = df.replace([np.inf, -np.inf], 0)

    console.print(f"  Total columns: {len(df.columns)}")
    console.print(f"  Numeric feature columns: {num_features}")
    console.print(f"  NaN remaining: {df[numeric_cols].isna().sum().sum()}")

    return df


def save_features(
    df: pd.DataFrame,
    output_dir: str | Path,
    format: str = "parquet",
) -> Path:
    """
    Save feature matrix to disk.

    Args:
        df: Feature-enriched DataFrame.
        output_dir: Output directory.
        format: 'parquet' or 'csv'.

    Returns:
        Path to saved file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if format == "parquet":
        output_path = output_dir / "feature_matrix.parquet"
        df.to_parquet(output_path, index=False, engine="pyarrow")
    else:
        output_path = output_dir / "feature_matrix.csv"
        df.to_csv(output_path, index=False)

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    console.print(f"\n[bold green]✅ Features saved to:[/] {output_path}")
    console.print(f"  Size: {file_size_mb:.1f} MB")
    console.print(f"  Records: {len(df):,}")
    console.print(f"  Columns: {len(df.columns)}")

    return output_path


def generate_feature_report(df: pd.DataFrame) -> dict:
    """
    Generate a summary report of extracted features.

    Returns dict with feature statistics and importance hints.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    report = {
        "total_records": len(df),
        "total_features": len(numeric_cols),
        "fraud_rate": df["is_fraud"].mean() if "is_fraud" in df.columns else None,
    }

    # Feature statistics
    feature_stats = []
    for col in numeric_cols:
        if col in EXCLUDE_COLS:
            continue
        stats = {
            "feature": col,
            "mean": df[col].mean(),
            "std": df[col].std(),
            "min": df[col].min(),
            "max": df[col].max(),
            "null_pct": df[col].isna().mean(),
        }

        # Correlation with fraud (if available)
        if "is_fraud" in df.columns:
            try:
                stats["fraud_corr"] = df[col].corr(df["is_fraud"])
            except Exception:
                stats["fraud_corr"] = None

        feature_stats.append(stats)

    report["features"] = sorted(
        feature_stats,
        key=lambda x: abs(x.get("fraud_corr", 0) or 0),
        reverse=True,
    )

    # Print top correlated features
    if report["features"] and report["features"][0].get("fraud_corr") is not None:
        console.print("\n[bold]📈 Top Features by Fraud Correlation[/]")
        table = Table(show_lines=False)
        table.add_column("Feature", style="cyan", width=35)
        table.add_column("Corr", style="yellow", width=8)
        table.add_column("Mean", width=10)
        table.add_column("Std", width=10)

        for feat in report["features"][:15]:
            corr = feat.get("fraud_corr")
            corr_str = f"{corr:.4f}" if corr is not None else "N/A"
            table.add_row(
                feat["feature"],
                corr_str,
                f"{feat['mean']:.4f}",
                f"{feat['std']:.4f}",
            )
        console.print(table)

    return report


# ── CLI Entrypoint ──────────────────────────────────────────────────

@click.command()
@click.option("--input", "-i", "input_path", default="data/raw/paysim_sample.csv", help="Input CSV path")
@click.option("--output", "-o", "output_dir", default="data/features/", help="Output directory")
@click.option("--format", "-f", "output_format", default="parquet", type=click.Choice(["parquet", "csv"]))
@click.option("--no-graph", is_flag=True, help="Skip graph features (faster)")
@click.option("--sample", "-n", default=None, type=int, help="Sample N records for velocity")
@click.option("--report", is_flag=True, help="Generate feature report")
def main(
    input_path: str,
    output_dir: str,
    output_format: str,
    no_graph: bool,
    sample: Optional[int],
    report: bool,
):
    """Run the AML feature engineering pipeline."""
    # Load data
    df = load_raw_data(input_path)

    # Run pipeline
    df = run_feature_pipeline(
        df,
        include_graph=not no_graph,
        sample_for_velocity=sample,
    )

    # Save
    save_features(df, output_dir, format=output_format)

    # Report
    if report or True:  # Always generate report
        generate_feature_report(df)

    # Compute class weights for reference
    if "is_fraud" in df.columns:
        weights = compute_class_weights(df["is_fraud"])
        console.print(f"\n[bold]⚖️ Suggested class weights:[/] {weights}")


if __name__ == "__main__":
    main()
