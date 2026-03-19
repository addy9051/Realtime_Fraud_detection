"""
Kafka Transaction Consumer
============================
Consumes transactions from the `aml.transactions` Kafka topic,
validates them, and persists to PostgreSQL and Neo4j.

Usage:
    python -m src.streaming.kafka_consumer --timeout 60
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

import click
import yaml
from rich.console import Console

from src.ingestion.schema import Transaction, TransactionType

console = Console()


class TransactionConsumer:
    """
    Consumes transaction events from Kafka and processes them.
    
    Features:
    - Windowed aggregation (transaction counts per account)
    - Basic velocity checks (early warning for Phase 2)
    - Pluggable sink callbacks (PostgreSQL, Neo4j, etc.)
    """

    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        topic: str = "aml.transactions",
        group_id: str = "aml-transaction-processor",
        config_path: Optional[str] = "config/kafka.yaml",
    ):
        self.topic = topic
        self.group_id = group_id

        if config_path and Path(config_path).exists():
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)
            self.bootstrap_servers = config["broker"]["bootstrap_servers"]
            self.topic = config["topics"]["transactions"]["name"]
            consumer_config = config.get("consumer", {})
            self.group_id = consumer_config.get("group_id", group_id)
        else:
            self.bootstrap_servers = bootstrap_servers
            consumer_config = {}

        self._consumer = None
        self._consumer_config = consumer_config
        self._sinks: list[Callable[[Transaction], None]] = []

        # ── Windowed aggregation state ──────────────────────────
        # account_id → list of (timestamp, amount) tuples
        self._account_windows: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        self._window_duration = timedelta(minutes=5)

        # ── Stats ───────────────────────────────────────────────
        self._processed = 0
        self._fraud_count = 0
        self._velocity_alerts = 0

    def add_sink(self, sink: Callable[[Transaction], None]) -> None:
        """Register a processing sink (e.g., write to DB)."""
        self._sinks.append(sink)

    def _get_consumer(self):
        """Lazy-initialize the Kafka consumer."""
        if self._consumer is None:
            try:
                from kafka import KafkaConsumer  # type: ignore

                self._consumer = KafkaConsumer(
                    self.topic,
                    bootstrap_servers=self.bootstrap_servers,
                    group_id=self.group_id,
                    auto_offset_reset=self._consumer_config.get(
                        "auto_offset_reset", "earliest"
                    ),
                    enable_auto_commit=self._consumer_config.get(
                        "enable_auto_commit", False
                    ),
                    value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                    max_poll_records=self._consumer_config.get(
                        "max_poll_records", 500
                    ),
                    consumer_timeout_ms=5000,  # 5s poll timeout
                )
                console.print(f"[green]✅ Connected to Kafka: {self.bootstrap_servers}[/]")
                console.print(f"  Topic: {self.topic}")
                console.print(f"  Group: {self.group_id}")
            except Exception as e:
                console.print(f"[red]❌ Kafka connection failed: {e}[/]")
                self._consumer = None
        return self._consumer

    def _update_window(self, tx: Transaction) -> dict:
        """
        Update the sliding window for the sender account.
        
        Returns aggregation stats for the window:
            {
                "tx_count_5min": int,
                "total_amount_5min": float,
                "avg_amount_5min": float,
                "is_velocity_alert": bool,
            }
        """
        now = tx.timestamp
        window_start = now - self._window_duration

        # Add current transaction
        self._account_windows[tx.sender_id].append((now, tx.amount))

        # Prune old entries outside the window
        self._account_windows[tx.sender_id] = [
            (ts, amt) for ts, amt in self._account_windows[tx.sender_id]
            if ts >= window_start
        ]

        entries = self._account_windows[tx.sender_id]
        tx_count = len(entries)
        total_amount = sum(amt for _, amt in entries)
        avg_amount = total_amount / tx_count if tx_count > 0 else 0

        # Velocity alert: >10 transactions in 5 minutes OR >$50K total
        is_velocity_alert = tx_count > 10 or total_amount > 50_000

        if is_velocity_alert:
            self._velocity_alerts += 1

        return {
            "tx_count_5min": tx_count,
            "total_amount_5min": round(total_amount, 2),
            "avg_amount_5min": round(avg_amount, 2),
            "is_velocity_alert": is_velocity_alert,
        }

    def process_message(self, raw_data: dict) -> Optional[Transaction]:
        """
        Parse and process a single Kafka message.
        
        Returns the parsed Transaction, or None if invalid.
        """
        try:
            # Handle both direct transaction data and event-wrapped data
            if "payload" in raw_data:
                tx_data = raw_data["payload"]
            else:
                tx_data = raw_data

            # Map PaySim-style fields to our schema
            if "type" in tx_data and "transaction_type" not in tx_data:
                tx_data["transaction_type"] = tx_data.pop("type")
            if "nameOrig" in tx_data:
                tx_data["sender_id"] = tx_data.pop("nameOrig")
                tx_data["sender_name"] = tx_data["sender_id"]
            if "nameDest" in tx_data:
                tx_data["receiver_id"] = tx_data.pop("nameDest")
                tx_data["receiver_name"] = tx_data["receiver_id"]
            if "oldbalanceOrg" in tx_data:
                tx_data["sender_old_balance"] = tx_data.pop("oldbalanceOrg")
            if "newbalanceOrig" in tx_data:
                tx_data["sender_new_balance"] = tx_data.pop("newbalanceOrig")
            if "oldbalanceDest" in tx_data:
                tx_data["receiver_old_balance"] = tx_data.pop("oldbalanceDest")
            if "newbalanceDest" in tx_data:
                tx_data["receiver_new_balance"] = tx_data.pop("newbalanceDest")
            if "isFraud" in tx_data:
                tx_data["is_fraud"] = bool(tx_data.pop("isFraud"))
            if "isFlaggedFraud" in tx_data:
                tx_data["is_flagged_fraud"] = bool(tx_data.pop("isFlaggedFraud"))

            tx = Transaction(**tx_data)

            # Windowed aggregation
            window_stats = self._update_window(tx)

            # Track stats
            self._processed += 1
            if tx.is_fraud:
                self._fraud_count += 1

            # Log velocity alerts
            if window_stats["is_velocity_alert"]:
                console.print(
                    f"  [bold yellow]⚡ Velocity alert:[/] {tx.sender_id} — "
                    f"{window_stats['tx_count_5min']} txns, "
                    f"${window_stats['total_amount_5min']:,.2f} in 5min"
                )

            # Send to registered sinks
            for sink in self._sinks:
                try:
                    sink(tx)
                except Exception as e:
                    console.print(f"[red]Sink error: {e}[/]")

            return tx

        except Exception as e:
            console.print(f"[yellow]⚠ Invalid message: {e}[/]")
            return None

    def consume(
        self,
        timeout_seconds: int = 60,
        max_records: Optional[int] = None,
    ) -> int:
        """
        Start consuming messages from Kafka.
        
        Args:
            timeout_seconds: Stop after this many seconds of no messages.
            max_records: Stop after processing this many records.
        
        Returns:
            Total number of processed records.
        """
        consumer = self._get_consumer()
        if not consumer:
            console.print("[yellow]Running in offline mode — no messages to consume.[/]")
            return 0

        console.print(f"\n[bold]📥 Consuming from {self.topic}...[/]")
        console.print(f"  Timeout: {timeout_seconds}s | Max records: {max_records or '∞'}\n")

        start_time = time.time()
        last_message_time = time.time()

        try:
            while True:
                # Check timeout
                if time.time() - last_message_time > timeout_seconds:
                    console.print("\n[yellow]⏱ Timeout reached — no new messages.[/]")
                    break

                # Check max records
                if max_records and self._processed >= max_records:
                    console.print(f"\n[green]Reached max records: {max_records}[/]")
                    break

                # Poll for messages (with internal timeout)
                try:
                    for message in consumer:
                        last_message_time = time.time()
                        self.process_message(message.value)

                        if max_records and self._processed >= max_records:
                            break
                except StopIteration:
                    continue

        except KeyboardInterrupt:
            console.print("\n[yellow]⚠ Interrupted by user.[/]")
        finally:
            elapsed = time.time() - start_time
            self._print_summary(elapsed)
            consumer.close()

        return self._processed

    def _print_summary(self, elapsed: float):
        """Print consumption summary."""
        console.print(f"\n[bold]📊 Consumer Summary[/]")
        console.print(f"  Processed:       {self._processed:,}")
        console.print(f"  Fraud detected:  {self._fraud_count:,}")
        console.print(f"  Velocity alerts: {self._velocity_alerts:,}")
        console.print(f"  Duration:        {elapsed:.1f}s")
        if elapsed > 0:
            console.print(f"  Throughput:      {self._processed / elapsed:.0f} tx/sec")

    def close(self):
        """Close the consumer."""
        if self._consumer:
            self._consumer.close()


# ── CLI Entrypoint ──────────────────────────────────────────────────

@click.command()
@click.option("--timeout", "-t", default=60, type=int, help="Timeout in seconds")
@click.option("--max-records", "-m", default=None, type=int, help="Max records to process")
def main(timeout: int, max_records: Optional[int]):
    """Consume and process transactions from Kafka."""
    console.print("\n[bold]📥 AML Transaction Consumer[/]\n")

    consumer = TransactionConsumer()

    # Example sinks (Phase 1: just log to console)
    def log_sink(tx: Transaction):
        if tx.is_fraud:
            console.print(
                f"  [red]🚨 FRAUD:[/] {tx.transaction_type.value} "
                f"${tx.amount:,.2f} | {tx.sender_id} → {tx.receiver_id}"
            )

    consumer.add_sink(log_sink)

    try:
        consumer.consume(timeout_seconds=timeout, max_records=max_records)
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
