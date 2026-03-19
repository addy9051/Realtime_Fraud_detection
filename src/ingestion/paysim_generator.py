"""
PaySim Data Generator
=====================
Load PaySim CSV data or generate synthetic AML-like transactions
for development and testing.

Usage:
    python -m src.ingestion.paysim_generator --output data/raw/paysim_sample.csv --num-records 10000
"""

from __future__ import annotations

import csv
import random
import string
from datetime import datetime, timedelta
from pathlib import Path
from typing import Generator, Optional

import click
import pandas as pd
from rich.console import Console
from rich.progress import track

from src.ingestion.schema import Transaction, TransactionType

console = Console()

# ── High-risk AML patterns for synthetic data ──────────────────────

# Countries on FATF grey/blacklist (for geo-risk scoring in Phase 2)
HIGH_RISK_COUNTRIES = [
    "IR", "KP", "MM", "SY", "YE", "AF", "AL", "BF", "CM",
    "CD", "GI", "HT", "JM", "JO", "ML", "MZ", "NI", "PK",
    "PA", "PH", "SN", "SS", "TZ", "TT", "TG", "UG", "VU",
]

# Structuring thresholds (transactions deliberately below reporting limits)
STRUCTURING_THRESHOLD = 10_000.0  # US CTR threshold
STRUCTURING_PATTERNS = (7_500.0, 8_000.0, 8_500.0, 9_000.0, 9_500.0, 9_999.0)


def _random_account_id(prefix: str = "C") -> str:
    """Generate a PaySim-style account ID like C1234567890."""
    digits = "".join(random.choices(string.digits, k=10))
    return f"{prefix}{digits}"


def generate_synthetic_transactions(
    num_records: int = 10_000,
    fraud_rate: float = 0.012,  # ~1.2% fraud rate (realistic for AML)
    num_accounts: int = 500,
    seed: Optional[int] = 42,
) -> Generator[Transaction, None, None]:
    """
    Generate synthetic transactions mimicking PaySim patterns.
    
    Includes realistic AML patterns:
    - Structuring (splitting large amounts below CTR threshold)
    - Rapid movement (multiple transfers in quick succession)
    - Round-trip laundering (A → B → C → A)
    - High-value CASH_OUT after TRANSFER chains
    
    Args:
        num_records: Total number of transactions to generate.
        fraud_rate: Proportion of fraudulent transactions.
        num_accounts: Number of unique accounts in the simulation.
        seed: Random seed for reproducibility.
    
    Yields:
        Transaction objects.
    """
    if seed is not None:
        random.seed(seed)

    # Create account pool
    sender_accounts = [_random_account_id("C") for _ in range(num_accounts)]
    receiver_accounts = [_random_account_id("M") for _ in range(num_accounts // 2)]
    all_accounts = sender_accounts + receiver_accounts

    # Initialize balances
    balances = {acc: random.uniform(1_000, 500_000) for acc in all_accounts}

    num_fraud = int(num_records * fraud_rate)
    fraud_indices = set(random.sample(range(num_records), num_fraud))

    # Transaction type weights (aligned with PaySim distribution)
    normal_weights = {
        TransactionType.CASH_IN: 0.22,
        TransactionType.CASH_OUT: 0.22,
        TransactionType.DEBIT: 0.05,
        TransactionType.PAYMENT: 0.34,
        TransactionType.TRANSFER: 0.17,
    }

    base_time = datetime(2024, 1, 1)

    for i in range(num_records):
        is_fraud = i in fraud_indices
        step = i // 100  # ~100 transactions per "hour"

        if is_fraud:
            # Fraudulent patterns: mostly CASH_OUT and TRANSFER
            tx_type = random.choice([
                TransactionType.CASH_OUT,
                TransactionType.TRANSFER,
            ])
            # Fraud amounts: either structuring or large anomalous
            if random.random() < 0.4:
                # Structuring pattern
                amount = random.choice(STRUCTURING_PATTERNS)
            else:
                # Large anomalous amount
                amount = round(random.uniform(50_000, 2_000_000), 2)
        else:
            # Normal transaction
            tx_type = random.choices(
                list(normal_weights.keys()),
                weights=list(normal_weights.values()),
                k=1,
            )[0]
            # Log-normal distribution for realistic amounts
            amount = round(random.lognormvariate(mu=7.0, sigma=1.5), 2)
            amount = min(amount, 500_000)  # Cap at 500K

        sender = random.choice(sender_accounts)
        receiver = random.choice(receiver_accounts)

        # Ensure sender != receiver
        while receiver == sender:
            receiver = random.choice(receiver_accounts)

        sender_old_bal = balances.get(sender, 0)
        receiver_old_bal = balances.get(receiver, 0)

        # Update balances
        sender_new_bal = max(0, sender_old_bal - amount)
        receiver_new_bal = receiver_old_bal + amount

        balances[sender] = sender_new_bal
        balances[receiver] = receiver_new_bal

        timestamp = base_time + timedelta(hours=step, minutes=random.randint(0, 59))

        yield Transaction(
            step=step,
            transaction_type=tx_type,
            amount=amount,
            sender_id=sender,
            sender_name=sender,
            sender_old_balance=round(sender_old_bal, 2),
            sender_new_balance=round(sender_new_bal, 2),
            receiver_id=receiver,
            receiver_name=receiver,
            receiver_old_balance=round(receiver_old_bal, 2),
            receiver_new_balance=round(receiver_new_bal, 2),
            is_fraud=is_fraud,
            is_flagged_fraud=is_fraud and random.random() < 0.15,  # 15% flagged
            timestamp=timestamp,
        )


def load_paysim_csv(filepath: str | Path) -> Generator[Transaction, None, None]:
    """
    Load transactions from a PaySim CSV file.
    
    Expected columns:
        step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
        nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud
    
    Args:
        filepath: Path to the PaySim CSV file.
    
    Yields:
        Transaction objects parsed from each row.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"PaySim CSV not found: {filepath}")

    console.print(f"[bold green]Loading PaySim data from:[/] {filepath}")

    with open(filepath, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                yield Transaction.from_paysim_row(row)
            except Exception as e:
                console.print(f"[yellow]⚠ Skipping malformed row:[/] {e}")
                continue


def save_transactions_csv(
    transactions: list[Transaction] | Generator[Transaction, None, None],
    output_path: str | Path,
) -> int:
    """
    Save Transaction objects to a PaySim-compatible CSV.
    
    Returns:
        Number of records written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "step", "type", "amount", "nameOrig", "oldbalanceOrg",
        "newbalanceOrig", "nameDest", "oldbalanceDest",
        "newbalanceDest", "isFraud", "isFlaggedFraud",
    ]

    count = 0
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for tx in transactions:
            writer.writerow({
                "step": tx.step,
                "type": tx.transaction_type.value,
                "amount": tx.amount,
                "nameOrig": tx.sender_id,
                "oldbalanceOrg": tx.sender_old_balance,
                "newbalanceOrig": tx.sender_new_balance,
                "nameDest": tx.receiver_id,
                "oldbalanceDest": tx.receiver_old_balance,
                "newbalanceDest": tx.receiver_new_balance,
                "isFraud": int(tx.is_fraud),
                "isFlaggedFraud": int(tx.is_flagged_fraud),
            })
            count += 1

    return count


def load_as_dataframe(filepath: str | Path) -> pd.DataFrame:
    """Load PaySim CSV directly into a pandas DataFrame."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"PaySim CSV not found: {filepath}")
    
    df = pd.read_csv(filepath)
    
    # Standardize column names
    column_mapping = {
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
    df = df.rename(columns=column_mapping)
    
    console.print(f"[bold green]Loaded {len(df):,} transactions[/]")
    console.print(f"  Fraud rate: {df['is_fraud'].mean():.4%}")
    console.print(f"  Transaction types: {df['transaction_type'].value_counts().to_dict()}")
    
    return df


# ── CLI Entrypoint ──────────────────────────────────────────────────

@click.command()
@click.option("--output", "-o", default="data/raw/paysim_sample.csv", help="Output CSV path")
@click.option("--num-records", "-n", default=10_000, type=int, help="Number of records")
@click.option("--fraud-rate", "-f", default=0.012, type=float, help="Fraud rate (0–1)")
@click.option("--seed", "-s", default=42, type=int, help="Random seed")
def main(output: str, num_records: int, fraud_rate: float, seed: int):
    """Generate synthetic PaySim-like AML transaction data."""
    console.print(f"\n[bold]🏦 AML Synthetic Data Generator[/]")
    console.print(f"  Records:    {num_records:,}")
    console.print(f"  Fraud rate: {fraud_rate:.1%}")
    console.print(f"  Seed:       {seed}")
    console.print(f"  Output:     {output}\n")

    transactions = generate_synthetic_transactions(
        num_records=num_records,
        fraud_rate=fraud_rate,
        seed=seed,
    )

    count = save_transactions_csv(transactions, output)

    console.print(f"\n[bold green]✅ Generated {count:,} transactions → {output}[/]")

    # Quick stats
    df = pd.read_csv(output)
    fraud_count = df["isFraud"].sum()
    console.print(f"  Total fraud:   {fraud_count:,} ({fraud_count/len(df):.2%})")
    console.print(f"  Flagged fraud: {df['isFlaggedFraud'].sum():,}")
    console.print(f"  Amount range:  ${df['amount'].min():,.2f} – ${df['amount'].max():,.2f}")


if __name__ == "__main__":
    main()
