"""
Kafka Transaction Producer
===========================
Reads transactions from CSV or synthetic generator and publishes
them to the `aml.transactions` Kafka topic.

Usage:
    python -m src.streaming.kafka_producer --source data/raw/paysim_sample.csv --rate 100
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import click
import yaml
from rich.console import Console
from rich.live import Live
from rich.table import Table

from src.ingestion.schema import Transaction, TransactionEvent

console = Console()


def load_kafka_config(config_path: str = "config/kafka.yaml") -> dict:
    """Load Kafka configuration from YAML."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class TransactionProducer:
    """
    Publishes transaction events to Kafka.
    
    Supports configurable throughput for simulating real-time
    transaction streams at different scales.
    """

    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        topic: str = "aml.transactions",
        config_path: Optional[str] = "config/kafka.yaml",
    ):
        self.topic = topic

        if config_path and Path(config_path).exists():
            config = load_kafka_config(config_path)
            self.bootstrap_servers = config["broker"]["bootstrap_servers"]
            self.topic = config["topics"]["transactions"]["name"]
            producer_config = config.get("producer", {})
        else:
            self.bootstrap_servers = bootstrap_servers
            producer_config = {}

        self._producer = None
        self._producer_config = producer_config
        self._message_count = 0

    def _get_producer(self):
        """Lazy-initialize the Kafka producer."""
        if self._producer is None:
            try:
                from kafka import KafkaProducer  # type: ignore

                self._producer = KafkaProducer(
                    bootstrap_servers=self.bootstrap_servers,
                    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                    key_serializer=lambda k: k.encode("utf-8") if k else None,
                    acks=self._producer_config.get("acks", "all"),
                    batch_size=self._producer_config.get("batch_size", 16384),
                    linger_ms=self._producer_config.get("linger_ms", 10),
                    compression_type=self._producer_config.get("compression_type", "gzip"),
                )
                console.print(f"[green]✅ Connected to Kafka: {self.bootstrap_servers}[/]")
            except Exception as e:
                console.print(f"[red]❌ Kafka connection failed: {e}[/]")
                console.print("[yellow]⚠ Running in dry-run mode (no Kafka)[/]")
                self._producer = None
        return self._producer

    def produce_transaction(self, transaction: Transaction) -> bool:
        """
        Publish a single transaction event to Kafka.
        
        Args:
            transaction: Transaction object to publish.
        
        Returns:
            True if successfully sent (or dry-run), False on error.
        """
        _event = TransactionEvent(
            payload=transaction,
            source="paysim",
        )

        producer = self._get_producer()
        if producer is not None:
            try:
                future = producer.send(
                    self.topic,
                    key=transaction.sender_id,
                    value=transaction.to_kafka_dict(),
                )
                # Don't block on each message for throughput
                self._message_count += 1
                return True
            except Exception as e:
                console.print(f"[red]Error producing message: {e}[/]")
                return False
        else:
            # Dry-run: just log
            self._message_count += 1
            return True

    def produce_batch(
        self,
        transactions,
        rate: int = 100,
        max_records: Optional[int] = None,
    ) -> int:
        """
        Stream a batch of transactions to Kafka with rate limiting.
        
        Args:
            transactions: Iterable of Transaction objects.
            rate: Target transactions per second.
            max_records: Maximum records to send (None = all).
        
        Returns:
            Total number of messages sent.
        """
        interval = 1.0 / rate if rate > 0 else 0
        count = 0
        fraud_count = 0
        start_time = time.time()

        console.print(f"\n[bold]📡 Streaming to Kafka topic: {self.topic}[/]")
        console.print(f"  Target rate: {rate} tx/sec\n")

        for tx in transactions:
            if max_records and count >= max_records:
                break

            self.produce_transaction(tx)
            count += 1
            if tx.is_fraud:
                fraud_count += 1

            # Rate limiting
            if interval > 0:
                elapsed = time.time() - start_time
                expected = count * interval
                if elapsed < expected:
                    time.sleep(expected - elapsed)

            # Progress update every 1000 records
            if count % 1000 == 0:
                elapsed = time.time() - start_time
                actual_rate = count / elapsed if elapsed > 0 else 0
                console.print(
                    f"  Sent: {count:,} | "
                    f"Fraud: {fraud_count:,} | "
                    f"Rate: {actual_rate:.0f} tx/sec"
                )

        # Flush remaining messages
        producer = self._get_producer()
        if producer:
            producer.flush()

        elapsed = time.time() - start_time
        console.print(f"\n[bold green]✅ Sent {count:,} transactions in {elapsed:.1f}s[/]")
        console.print(f"  Fraud: {fraud_count:,} ({fraud_count/max(count,1):.2%})")

        return count

    def close(self):
        """Close the Kafka producer."""
        if self._producer:
            self._producer.flush()
            self._producer.close()
            console.print("[green]Producer closed.[/]")


# ── CLI Entrypoint ──────────────────────────────────────────────────

@click.command()
@click.option("--source", "-s", default=None, help="Path to PaySim CSV")
@click.option("--rate", "-r", default=100, type=int, help="Transactions per second")
@click.option("--sample", "-n", default=None, type=int, help="Generate N synthetic records")
@click.option("--max-records", "-m", default=None, type=int, help="Max records to send")
def main(source: Optional[str], rate: int, sample: Optional[int], max_records: Optional[int]):
    """Stream transactions to Kafka."""
    console.print("\n[bold]🚀 AML Transaction Producer[/]\n")

    producer = TransactionProducer()

    try:
        if source:
            from src.ingestion.paysim_generator import load_paysim_csv
            transactions = load_paysim_csv(source)
        elif sample:
            from src.ingestion.paysim_generator import generate_synthetic_transactions
            transactions = generate_synthetic_transactions(num_records=sample)
        else:
            # Default: generate 1000 synthetic records
            from src.ingestion.paysim_generator import generate_synthetic_transactions
            transactions = generate_synthetic_transactions(num_records=1000)

        producer.produce_batch(transactions, rate=rate, max_records=max_records)
    finally:
        producer.close()


if __name__ == "__main__":
    main()
