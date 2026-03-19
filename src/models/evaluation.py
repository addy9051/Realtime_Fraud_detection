"""
Model Evaluation & Benchmarking
==================================
Compare multiple models and generate performance reports.

Usage:
    python -m src.models.evaluation --input data/features/feature_matrix.parquet
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import click
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.models.base_model import AMLBaseModel, prepare_features

console = Console()


class ModelBenchmark:
    """
    Benchmark multiple AML models against the same dataset.

    Collects evaluation metrics and produces a comparison report.
    """

    def __init__(self):
        self.results: list[dict] = []
        self.models: dict[str, AMLBaseModel] = {}

    def add_model(self, model: AMLBaseModel):
        """Register a model for benchmarking."""
        self.models[model.model_name] = model

    def run_benchmark(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        val_split: float = 0.2,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """
        Train and evaluate all registered models.

        Returns:
            DataFrame with comparison metrics.
        """
        from sklearn.model_selection import train_test_split

        if isinstance(X, pd.DataFrame):
            feature_names = list(X.columns)
            X_arr = X.values
        else:
            feature_names = []
            X_arr = X

        y_arr = np.asarray(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X_arr, y_arr,
            test_size=val_split,
            stratify=y_arr,
            random_state=random_state,
        )

        console.print(f"\n[bold]═══════════════════════════════════════[/]")
        console.print(f"[bold]  AML Model Benchmark[/]")
        console.print(f"[bold]═══════════════════════════════════════[/]")
        console.print(f"  Models: {len(self.models)}")
        console.print(f"  Train:  {len(X_train):,} | Test: {len(X_test):,}")
        console.print(f"  Fraud:  {y_arr.mean():.2%}\n")

        self.results = []

        for name, model in self.models.items():
            console.print(f"\n{'─'*50}")

            # Store feature names
            model.feature_names = feature_names

            # Build model fresh
            model.model = model._build_model()

            # Train
            train_metrics = model._train_impl(X_train, y_train, X_test, y_test)
            model.is_trained = True

            # Evaluate on test set
            test_metrics = model.evaluate(X_test, y_test, label="Test")

            # Find optimal threshold
            opt_threshold, opt_score = model.find_optimal_threshold(
                X_test, y_test, metric="f1"
            )

            # Re-evaluate at optimal threshold
            opt_metrics = model.evaluate(
                X_test, y_test,
                threshold=opt_threshold,
                label=f"Test @{opt_threshold:.3f}",
            )

            result = {
                "model": name,
                "f1_default": test_metrics["f1"],
                "f1_optimal": opt_metrics["f1"],
                "precision": opt_metrics["precision"],
                "recall": opt_metrics["recall"],
                "roc_auc": test_metrics["roc_auc"],
                "avg_precision": test_metrics["avg_precision"],
                "fpr": opt_metrics.get("false_positive_rate", 0),
                "optimal_threshold": opt_threshold,
                "true_positives": opt_metrics.get("true_positives", 0),
                "false_positives": opt_metrics.get("false_positives", 0),
            }
            self.results.append(result)

        return self.get_comparison_table()

    def get_comparison_table(self) -> pd.DataFrame:
        """Generate a comparison DataFrame sorted by F1 score."""
        if not self.results:
            return pd.DataFrame()

        df = pd.DataFrame(self.results)
        df = df.sort_values("f1_optimal", ascending=False).reset_index(drop=True)

        # Print rich table
        table = Table(title="Model Comparison", show_lines=True)
        table.add_column("Model", style="cyan bold", width=18)
        table.add_column("F1", style="green", width=8)
        table.add_column("Precision", width=10)
        table.add_column("Recall", width=8)
        table.add_column("AUC-ROC", width=8)
        table.add_column("AUC-PR", width=8)
        table.add_column("FPR", width=8)
        table.add_column("Threshold", width=10)

        for _, row in df.iterrows():
            table.add_row(
                row["model"],
                f"{row['f1_optimal']:.4f}",
                f"{row['precision']:.4f}",
                f"{row['recall']:.4f}",
                f"{row['roc_auc']:.4f}",
                f"{row['avg_precision']:.4f}",
                f"{row['fpr']:.4f}",
                f"{row['optimal_threshold']:.4f}",
            )

        console.print(f"\n")
        console.print(table)

        return df

    def save_results(self, path: str | Path):
        """Save benchmark results to CSV."""
        if self.results:
            df = pd.DataFrame(self.results)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)
            console.print(f"\n[green]✅ Results saved to: {path}[/]")


# ── CLI Entrypoint ──────────────────────────────────────────────────

@click.command()
@click.option("--input", "-i", "input_path", default="data/features/feature_matrix.parquet")
@click.option("--output", "-o", "output_dir", default="data/models/")
@click.option("--models", "-m", "model_list", default="xgboost,random_forest,autoencoder,sequence",
              help="Comma-separated model names")
@click.option("--save", is_flag=True, help="Save trained models")
def main(input_path: str, output_dir: str, model_list: str, save: bool):
    """Run model benchmarking pipeline."""
    console.print("\n[bold]🏗️  AML Model Benchmarking[/]\n")

    # Load features
    input_path_obj = Path(input_path)
    if input_path_obj.suffix == ".parquet":
        df = pd.read_parquet(input_path_obj)
    else:
        df = pd.read_csv(input_path_obj)

    X, y = prepare_features(df)

    # Create benchmark
    benchmark = ModelBenchmark()

    model_names = [m.strip() for m in model_list.split(",")]

    if "xgboost" in model_names:
        from src.models.xgboost_model import XGBoostModel
        benchmark.add_model(XGBoostModel())

    if "random_forest" in model_names:
        from src.models.xgboost_model import RandomForestModel
        benchmark.add_model(RandomForestModel())

    if "autoencoder" in model_names:
        from src.models.autoencoder import AutoencoderModel
        benchmark.add_model(AutoencoderModel())

    if "sequence" in model_names:
        from src.models.sequence_model import SequenceModel
        benchmark.add_model(SequenceModel())

    # Run benchmark
    results = benchmark.run_benchmark(X, y)

    # Save results
    output_path = Path(output_dir)
    benchmark.save_results(output_path / "benchmark_results.csv")

    if save:
        for name, model in benchmark.models.items():
            model.save(output_path / name)

    console.print("\n[bold green]✅ Benchmarking complete![/]")


if __name__ == "__main__":
    main()
