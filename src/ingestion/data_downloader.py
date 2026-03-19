"""
Dataset Downloader
==================
Download public AML/fraud datasets for training and evaluation.

Supported datasets:
- PaySim (Kaggle) — synthetic mobile money transactions
- Elliptic (Kaggle) — Bitcoin transaction graph
- IBM AMLSim (GitHub) — Java-based AML simulator

Usage:
    python -m src.ingestion.data_downloader --dataset paysim --output data/raw/
"""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table

console = Console()

# ── Dataset Registry ────────────────────────────────────────────────

DATASETS = {
    "paysim": {
        "name": "PaySim — Synthetic Mobile Money Fraud",
        "source": "Kaggle",
        "kaggle_dataset": "ealaxi/paysim1",
        "url": "https://www.kaggle.com/datasets/ealaxi/paysim1",
        "size": "~493 MB",
        "records": "~6.3M transactions",
        "description": (
            "Synthetic dataset simulating mobile money transactions. "
            "Contains CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER types "
            "with fraud labels. Primary dataset for Phase 1–3."
        ),
        "columns": [
            "step", "type", "amount", "nameOrig", "oldbalanceOrg",
            "newbalanceOrig", "nameDest", "oldbalanceDest",
            "newbalanceDest", "isFraud", "isFlaggedFraud",
        ],
    },
    "elliptic": {
        "name": "Elliptic — Bitcoin Transaction Graph",
        "source": "Kaggle",
        "kaggle_dataset": "ellipticco/elliptic-data-set",
        "url": "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set",
        "size": "~60 MB",
        "records": "~203K transactions, ~234K edges",
        "description": (
            "Real Bitcoin transaction graph with 166 features per node. "
            "Labeled as licit (class 1), illicit (class 2), or unknown. "
            "Best for GNN model development in Phase 3."
        ),
        "columns": ["txId", "class", "feature_1..feature_166"],
    },
    "amlsim": {
        "name": "IBM AMLSim — Multi-Agent AML Simulator",
        "source": "GitHub",
        "url": "https://github.com/IBM/AMLSim",
        "size": "Variable (configurable)",
        "records": "Configurable",
        "description": (
            "Java-based multi-agent simulator generating synthetic banking "
            "transactions with configurable AML typologies (fan-in, fan-out, "
            "cycle, scatter-gather). Requires Java runtime."
        ),
        "columns": [],
    },
    "credit_card_fraud": {
        "name": "Credit Card Fraud Detection",
        "source": "Kaggle",
        "kaggle_dataset": "mlg-ulb/creditcardfraud",
        "url": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
        "size": "~144 MB",
        "records": "~284K transactions",
        "description": (
            "European cardholder transactions with PCA-transformed features. "
            "Highly imbalanced (0.172% fraud). Good for baseline model "
            "comparison and anomaly detection."
        ),
        "columns": ["Time", "V1..V28", "Amount", "Class"],
    },
}


def list_datasets() -> None:
    """Display available datasets in a formatted table."""
    table = Table(title="Available AML Datasets", show_lines=True)
    table.add_column("Key", style="cyan bold", width=18)
    table.add_column("Name", style="white", width=35)
    table.add_column("Source", style="green", width=10)
    table.add_column("Size", style="yellow", width=12)
    table.add_column("Records", style="magenta", width=20)

    for key, info in DATASETS.items():
        table.add_row(
            key,
            info["name"],
            info["source"],
            info["size"],
            info["records"],
        )

    console.print(table)


def download_kaggle_dataset(
    dataset_slug: str,
    output_dir: str | Path,
    unzip: bool = True,
) -> Path:
    """
    Download a dataset from Kaggle using the Kaggle API.
    
    Requires:
        - Kaggle API key in ~/.kaggle/kaggle.json
        - OR KAGGLE_USERNAME and KAGGLE_KEY environment variables
    
    Args:
        dataset_slug: Kaggle dataset slug (e.g., "ealaxi/paysim1")
        output_dir: Directory to save the downloaded files
        unzip: Whether to unzip downloaded files
    
    Returns:
        Path to the output directory.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check for Kaggle credentials
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_env_creds = os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")

    if not kaggle_json.exists() and not has_env_creds:
        console.print("[bold red]❌ Kaggle API credentials not found![/]")
        console.print("\nTo set up Kaggle API access:")
        console.print("  1. Go to https://www.kaggle.com/settings")
        console.print("  2. Click 'Create New Token' to download kaggle.json")
        console.print(f"  3. Place it at: {kaggle_json}")
        console.print("\n  OR set environment variables:")
        console.print("    set KAGGLE_USERNAME=your_username")
        console.print("    set KAGGLE_KEY=your_api_key")
        raise RuntimeError("Kaggle credentials required. See instructions above.")

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore

        api = KaggleApi()
        api.authenticate()

        console.print(f"[bold]📥 Downloading {dataset_slug}...[/]")
        api.dataset_download_files(
            dataset_slug,
            path=str(output_dir),
            unzip=unzip,
        )
        console.print(f"[bold green]✅ Downloaded to {output_dir}[/]")

    except ImportError:
        console.print("[bold red]❌ kaggle package not installed![/]")
        console.print("  Install with: pip install kaggle")
        raise

    return output_dir


def download_from_url(url: str, output_path: str | Path) -> Path:
    """Download a file from a direct URL using httpx."""
    import httpx

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold]📥 Downloading from {url}...[/]")
    with httpx.stream("GET", url, follow_redirects=True, timeout=300) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        
        with open(output_path, "wb") as f:
            downloaded = 0
            for chunk in response.iter_bytes(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    console.print(f"\r  Progress: {pct:.1f}%", end="")

    console.print(f"\n[bold green]✅ Saved to {output_path}[/]")
    return output_path


# ── CLI Entrypoint ──────────────────────────────────────────────────

@click.command()
@click.option(
    "--dataset", "-d",
    type=click.Choice(list(DATASETS.keys())),
    help="Dataset to download",
)
@click.option("--output", "-o", default="data/raw/", help="Output directory")
@click.option("--list-all", "-l", is_flag=True, help="List all available datasets")
@click.option("--info", "-i", type=str, help="Show info about a specific dataset")
def main(
    dataset: Optional[str],
    output: str,
    list_all: bool,
    info: Optional[str],
):
    """Download AML datasets for training and evaluation."""
    console.print("\n[bold]📊 AML Dataset Downloader[/]\n")

    if list_all:
        list_datasets()
        return

    if info:
        if info not in DATASETS:
            console.print(f"[red]Unknown dataset: {info}[/]")
            return
        ds = DATASETS[info]
        console.print(f"[bold]{ds['name']}[/]")
        console.print(f"  Source:  {ds['source']}")
        console.print(f"  URL:    {ds['url']}")
        console.print(f"  Size:   {ds['size']}")
        console.print(f"  Records: {ds['records']}")
        console.print(f"\n  {ds['description']}")
        if ds["columns"]:
            console.print(f"\n  Columns: {', '.join(ds['columns'])}")
        return

    if not dataset:
        console.print("[yellow]No dataset specified. Use --list-all to see options.[/]")
        list_datasets()
        return

    ds = DATASETS[dataset]
    console.print(f"[bold]Downloading: {ds['name']}[/]")

    if ds["source"] == "Kaggle":
        download_kaggle_dataset(ds["kaggle_dataset"], output)
    elif ds["source"] == "GitHub":
        console.print(f"[yellow]⚠ {dataset} requires manual setup.[/]")
        console.print(f"  Clone from: {ds['url']}")
        console.print("  Then follow the repository instructions to generate data.")
    else:
        console.print(f"[red]Download not supported for source: {ds['source']}[/]")


if __name__ == "__main__":
    main()
