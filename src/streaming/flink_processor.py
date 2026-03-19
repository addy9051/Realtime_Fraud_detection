"""
Stream Processor — Flink / Spark Structured Streaming Stub
===========================================================
Complex Event Processing (CEP) patterns for AML detection.

This module is a Phase 1 stub — it defines the CEP patterns and
rule logic that will be implemented with Apache Flink or Spark
Structured Streaming in Phase 2.

Currently implements a lightweight Python-based processor for
local development.

Usage:
    python -m src.streaming.flink_processor --mode local
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

import click
from rich.console import Console

from src.ingestion.schema import Transaction, TransactionType

console = Console()


# ── CEP Pattern Definitions ─────────────────────────────────────────

class PatternType(str, Enum):
    """AML typology patterns detected by the stream processor."""
    STRUCTURING = "STRUCTURING"             # Splitting amounts below CTR threshold
    RAPID_MOVEMENT = "RAPID_MOVEMENT"       # Fast money movement through accounts
    ROUND_TRIP = "ROUND_TRIP"               # A → B → ... → A circular flow
    FAN_OUT = "FAN_OUT"                     # One account sending to many
    FAN_IN = "FAN_IN"                       # Many accounts sending to one
    LAYERING = "LAYERING"                   # Multiple transfers to obscure origin
    LARGE_CASH_OUT = "LARGE_CASH_OUT"       # Unusually large CASH_OUT after transfers
    DORMANT_ACTIVATION = "DORMANT_ACTIVATION"  # Suddenly active dormant account


@dataclass
class PatternMatch:
    """A detected AML pattern from the stream processor."""
    pattern_type: PatternType
    confidence: float  # 0.0 – 1.0
    accounts_involved: list[str]
    transactions_involved: list[str]
    total_amount: float
    window_start: datetime
    window_end: datetime
    description: str

    def to_dict(self) -> dict:
        return {
            "pattern_type": self.pattern_type.value,
            "confidence": self.confidence,
            "accounts_involved": self.accounts_involved,
            "transactions_involved": self.transactions_involved,
            "total_amount": self.total_amount,
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "description": self.description,
        }


@dataclass
class AccountActivity:
    """Tracks per-account activity within a sliding window."""
    account_id: str
    transactions: list[Transaction] = field(default_factory=list)
    sent_to: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    received_from: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    total_sent: float = 0.0
    total_received: float = 0.0
    last_active: Optional[datetime] = None


class StreamProcessor:
    """
    Lightweight CEP engine for AML pattern detection.
    
    In production, this would be replaced by Apache Flink with
    its native CEP library. This local implementation mirrors
    the same detection logic for development and testing.
    """

    # ── Thresholds ──────────────────────────────────────────────
    STRUCTURING_THRESHOLD = 10_000.0  # US CTR limit
    STRUCTURING_MIN_COUNT = 3         # Min txns to trigger
    STRUCTURING_WINDOW = timedelta(hours=24)

    RAPID_MOVEMENT_WINDOW = timedelta(minutes=15)
    RAPID_MOVEMENT_MIN_COUNT = 5

    FAN_OUT_MIN_RECIPIENTS = 5
    FAN_OUT_WINDOW = timedelta(hours=1)

    FAN_IN_MIN_SENDERS = 5
    FAN_IN_WINDOW = timedelta(hours=1)

    LARGE_CASH_OUT_THRESHOLD = 50_000.0

    DORMANT_THRESHOLD = timedelta(days=30)

    def __init__(self, window_duration: timedelta = timedelta(hours=24)):
        self.window_duration = window_duration
        self._accounts: dict[str, AccountActivity] = defaultdict(
            lambda: AccountActivity(account_id="")
        )
        self._pattern_matches: list[PatternMatch] = []

    def process_transaction(self, tx: Transaction) -> list[PatternMatch]:
        """
        Process a single transaction and check for AML patterns.
        
        Args:
            tx: Incoming transaction.
        
        Returns:
            List of pattern matches detected (may be empty).
        """
        # Update account activity
        sender = self._get_or_create_account(tx.sender_id)
        receiver = self._get_or_create_account(tx.receiver_id)

        sender.transactions.append(tx)
        sender.sent_to[tx.receiver_id] += tx.amount
        sender.total_sent += tx.amount

        receiver.received_from[tx.sender_id] += tx.amount
        receiver.total_received += tx.amount

        # Detect dormant account reactivation
        old_last_active = sender.last_active
        sender.last_active = tx.timestamp
        receiver.last_active = tx.timestamp

        # Prune old transactions outside window
        self._prune_window(sender, tx.timestamp)

        # ── Run pattern detectors ──────────────────────────────
        matches: list[PatternMatch] = []

        matches.extend(self._detect_structuring(sender, tx))
        matches.extend(self._detect_rapid_movement(sender, tx))
        matches.extend(self._detect_fan_out(sender, tx))
        matches.extend(self._detect_fan_in(receiver, tx))
        matches.extend(self._detect_large_cash_out(tx))
        matches.extend(self._detect_dormant_activation(sender, tx, old_last_active))

        self._pattern_matches.extend(matches)
        return matches

    def _get_or_create_account(self, account_id: str) -> AccountActivity:
        """Get or create an AccountActivity tracker."""
        if account_id not in self._accounts:
            self._accounts[account_id] = AccountActivity(account_id=account_id)
        return self._accounts[account_id]

    def _prune_window(self, account: AccountActivity, now: datetime):
        """Remove transactions outside the sliding window."""
        cutoff = now - self.window_duration
        account.transactions = [
            tx for tx in account.transactions if tx.timestamp >= cutoff
        ]

    # ── Pattern Detectors ───────────────────────────────────────

    def _detect_structuring(
        self, account: AccountActivity, current_tx: Transaction
    ) -> list[PatternMatch]:
        """
        Detect structuring: multiple transactions just below the CTR threshold.
        """
        window_start = current_tx.timestamp - self.STRUCTURING_WINDOW
        recent = [
            tx for tx in account.transactions
            if tx.timestamp >= window_start
            and tx.amount < self.STRUCTURING_THRESHOLD
            and tx.amount > self.STRUCTURING_THRESHOLD * 0.7  # 70–100% of threshold
        ]

        if len(recent) >= self.STRUCTURING_MIN_COUNT:
            total = sum(tx.amount for tx in recent)
            return [
                PatternMatch(
                    pattern_type=PatternType.STRUCTURING,
                    confidence=min(0.9, len(recent) / 10),
                    accounts_involved=[account.account_id],
                    transactions_involved=[tx.transaction_id for tx in recent],
                    total_amount=total,
                    window_start=window_start,
                    window_end=current_tx.timestamp,
                    description=(
                        f"Account {account.account_id} made {len(recent)} transactions "
                        f"between $7K–$10K within 24h (total: ${total:,.2f}). "
                        f"Possible CTR structuring."
                    ),
                )
            ]
        return []

    def _detect_rapid_movement(
        self, account: AccountActivity, current_tx: Transaction
    ) -> list[PatternMatch]:
        """Detect rapid movement: many transactions in a short window."""
        window_start = current_tx.timestamp - self.RAPID_MOVEMENT_WINDOW
        recent = [
            tx for tx in account.transactions if tx.timestamp >= window_start
        ]

        if len(recent) >= self.RAPID_MOVEMENT_MIN_COUNT:
            total = sum(tx.amount for tx in recent)
            return [
                PatternMatch(
                    pattern_type=PatternType.RAPID_MOVEMENT,
                    confidence=min(0.85, len(recent) / 20),
                    accounts_involved=[account.account_id],
                    transactions_involved=[tx.transaction_id for tx in recent],
                    total_amount=total,
                    window_start=window_start,
                    window_end=current_tx.timestamp,
                    description=(
                        f"Account {account.account_id} made {len(recent)} transactions "
                        f"in {self.RAPID_MOVEMENT_WINDOW.total_seconds()/60:.0f} minutes "
                        f"(total: ${total:,.2f}). Possible rapid fund movement."
                    ),
                )
            ]
        return []

    def _detect_fan_out(
        self, sender: AccountActivity, current_tx: Transaction
    ) -> list[PatternMatch]:
        """Detect fan-out: one account sending to many recipients."""
        window_start = current_tx.timestamp - self.FAN_OUT_WINDOW
        recent = [
            tx for tx in sender.transactions if tx.timestamp >= window_start
        ]
        recipients = set(tx.receiver_id for tx in recent)

        if len(recipients) >= self.FAN_OUT_MIN_RECIPIENTS:
            total = sum(tx.amount for tx in recent)
            return [
                PatternMatch(
                    pattern_type=PatternType.FAN_OUT,
                    confidence=min(0.8, len(recipients) / 15),
                    accounts_involved=[sender.account_id] + list(recipients),
                    transactions_involved=[tx.transaction_id for tx in recent],
                    total_amount=total,
                    window_start=window_start,
                    window_end=current_tx.timestamp,
                    description=(
                        f"Account {sender.account_id} sent to {len(recipients)} "
                        f"different recipients in 1 hour (total: ${total:,.2f}). "
                        f"Possible fan-out pattern."
                    ),
                )
            ]
        return []

    def _detect_fan_in(
        self, receiver: AccountActivity, current_tx: Transaction
    ) -> list[PatternMatch]:
        """Detect fan-in: many accounts sending to one recipient."""
        window_start = current_tx.timestamp - self.FAN_IN_WINDOW
        recent_senders = set()
        total = 0.0
        tx_ids = []

        for sender_id, amount in receiver.received_from.items():
            recent_senders.add(sender_id)
            total += amount

        if len(recent_senders) >= self.FAN_IN_MIN_SENDERS:
            return [
                PatternMatch(
                    pattern_type=PatternType.FAN_IN,
                    confidence=min(0.8, len(recent_senders) / 15),
                    accounts_involved=[receiver.account_id] + list(recent_senders),
                    transactions_involved=[],
                    total_amount=total,
                    window_start=window_start,
                    window_end=current_tx.timestamp,
                    description=(
                        f"Account {receiver.account_id} received from "
                        f"{len(recent_senders)} different senders "
                        f"(total: ${total:,.2f}). Possible fan-in/collection pattern."
                    ),
                )
            ]
        return []

    def _detect_large_cash_out(self, tx: Transaction) -> list[PatternMatch]:
        """Detect unusually large CASH_OUT transactions."""
        if (
            tx.transaction_type == TransactionType.CASH_OUT
            and tx.amount >= self.LARGE_CASH_OUT_THRESHOLD
        ):
            return [
                PatternMatch(
                    pattern_type=PatternType.LARGE_CASH_OUT,
                    confidence=0.6,
                    accounts_involved=[tx.sender_id],
                    transactions_involved=[tx.transaction_id],
                    total_amount=tx.amount,
                    window_start=tx.timestamp,
                    window_end=tx.timestamp,
                    description=(
                        f"Large CASH_OUT of ${tx.amount:,.2f} by {tx.sender_id}. "
                        f"Above ${self.LARGE_CASH_OUT_THRESHOLD:,.0f} threshold."
                    ),
                )
            ]
        return []

    def _detect_dormant_activation(
        self,
        account: AccountActivity,
        tx: Transaction,
        old_last_active: Optional[datetime],
    ) -> list[PatternMatch]:
        """Detect suddenly active dormant accounts."""
        if old_last_active and (tx.timestamp - old_last_active) > self.DORMANT_THRESHOLD:
            return [
                PatternMatch(
                    pattern_type=PatternType.DORMANT_ACTIVATION,
                    confidence=0.5,
                    accounts_involved=[account.account_id],
                    transactions_involved=[tx.transaction_id],
                    total_amount=tx.amount,
                    window_start=old_last_active,
                    window_end=tx.timestamp,
                    description=(
                        f"Account {account.account_id} was dormant for "
                        f"{(tx.timestamp - old_last_active).days} days "
                        f"and just made a ${tx.amount:,.2f} transaction."
                    ),
                )
            ]
        return []

    def get_all_matches(self) -> list[PatternMatch]:
        """Return all detected pattern matches."""
        return self._pattern_matches

    def get_summary(self) -> dict:
        """Return a summary of detected patterns by type."""
        summary: dict[str, int] = defaultdict(int)
        for match in self._pattern_matches:
            summary[match.pattern_type.value] += 1
        return dict(summary)


# ── CLI Entrypoint ──────────────────────────────────────────────────

@click.command()
@click.option("--mode", "-m", default="local", type=click.Choice(["local", "flink", "spark"]))
@click.option("--sample", "-n", default=5000, type=int, help="Process N synthetic records")
def main(mode: str, sample: int):
    """Run the stream processor in local, Flink, or Spark mode."""
    console.print(f"\n[bold]⚡ AML Stream Processor (mode: {mode})[/]\n")

    if mode in ("flink", "spark"):
        console.print(f"[yellow]⚠ {mode.title()} mode not yet implemented (Phase 2).[/]")
        console.print("  Running in local mode instead.\n")

    from src.ingestion.paysim_generator import generate_synthetic_transactions

    processor = StreamProcessor()
    transactions = generate_synthetic_transactions(num_records=sample)

    for tx in transactions:
        matches = processor.process_transaction(tx)
        for match in matches:
            console.print(
                f"  [bold red]🔍 {match.pattern_type.value}:[/] "
                f"{match.description[:100]}..."
            )

    summary = processor.get_summary()
    console.print(f"\n[bold]📊 Pattern Detection Summary[/]")
    for pattern, count in sorted(summary.items()):
        console.print(f"  {pattern}: {count}")
    console.print(f"  Total matches: {len(processor.get_all_matches())}")


if __name__ == "__main__":
    main()
