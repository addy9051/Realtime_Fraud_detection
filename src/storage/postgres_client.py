"""
PostgreSQL Client
==================
Connection management, CRUD operations, and schema initialization
for the AML transaction database.

Usage:
    python -m src.storage.postgres_client --init
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import click
import yaml
from rich.console import Console
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from src.ingestion.schema import Transaction as TransactionSchema
from src.storage.models import (
    AccountRecord,
    AlertRecord,
    AuditLog,
    Base,
    TransactionRecord,
)

console = Console()


def load_db_config(config_path: str = "config/database.yaml") -> dict:
    """Load database configuration from YAML."""
    config_file = Path(config_path)
    if not config_file.exists():
        console.print(f"[yellow]⚠ Config not found: {config_path}, using defaults[/]")
        return {
            "sync_url": "postgresql+psycopg2://aml_user:aml_secure_pass_2024@localhost:5432/aml_db",
            "pool_size": 10,
            "max_overflow": 20,
            "echo": False,
        }
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)
    return config["postgresql"]


class PostgresClient:
    """
    PostgreSQL database client for the AML system.
    
    Provides:
    - Schema initialization (auto-create tables)
    - Transaction CRUD operations
    - Account management
    - Alert lifecycle management
    - Analytics queries
    """

    def __init__(self, config_path: str = "config/database.yaml"):
        db_config = load_db_config(config_path)

        self.engine = create_engine(
            db_config.get("sync_url", db_config.get("url", "").replace("+asyncpg", "+psycopg2")),
            pool_size=db_config.get("pool_size", 10),
            max_overflow=db_config.get("max_overflow", 20),
            echo=db_config.get("echo", False),
        )
        self.SessionLocal = sessionmaker(bind=self.engine)

    def init_schema(self):
        """Create all tables if they don't exist."""
        console.print("[bold]🗄️  Initializing PostgreSQL schema...[/]")
        Base.metadata.create_all(self.engine)
        console.print("[green]✅ All tables created successfully:[/]")
        for table_name in Base.metadata.tables:
            console.print(f"  • {table_name}")

    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()

    # ── Transaction Operations ──────────────────────────────────

    def insert_transaction(self, tx: TransactionSchema) -> TransactionRecord:
        """Insert a single transaction into the database."""
        with self.get_session() as session:
            record = TransactionRecord(
                transaction_id=tx.transaction_id,
                step=tx.step,
                transaction_type=tx.transaction_type.value,
                amount=tx.amount,
                sender_id=tx.sender_id,
                sender_name=tx.sender_name,
                sender_old_balance=tx.sender_old_balance,
                sender_new_balance=tx.sender_new_balance,
                receiver_id=tx.receiver_id,
                receiver_name=tx.receiver_name,
                receiver_old_balance=tx.receiver_old_balance,
                receiver_new_balance=tx.receiver_new_balance,
                is_fraud=tx.is_fraud,
                is_flagged_fraud=tx.is_flagged_fraud,
                risk_score=tx.risk_score,
                country_code=tx.country_code,
                timestamp=tx.timestamp,
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return record

    def bulk_insert_transactions(self, transactions: list[TransactionSchema]) -> int:
        """Bulk insert transactions for better performance."""
        with self.get_session() as session:
            records = []
            for tx in transactions:
                records.append({
                    "transaction_id": tx.transaction_id,
                    "step": tx.step,
                    "transaction_type": tx.transaction_type.value,
                    "amount": tx.amount,
                    "sender_id": tx.sender_id,
                    "sender_name": tx.sender_name,
                    "sender_old_balance": tx.sender_old_balance,
                    "sender_new_balance": tx.sender_new_balance,
                    "receiver_id": tx.receiver_id,
                    "receiver_name": tx.receiver_name,
                    "receiver_old_balance": tx.receiver_old_balance,
                    "receiver_new_balance": tx.receiver_new_balance,
                    "is_fraud": tx.is_fraud,
                    "is_flagged_fraud": tx.is_flagged_fraud,
                    "risk_score": tx.risk_score,
                    "country_code": tx.country_code,
                    "timestamp": tx.timestamp,
                })

            session.execute(TransactionRecord.__table__.insert(), records)
            session.commit()
            return len(records)

    def get_transaction(self, transaction_id: str) -> Optional[TransactionRecord]:
        """Fetch a transaction by ID."""
        with self.get_session() as session:
            return session.query(TransactionRecord).filter_by(
                transaction_id=transaction_id
            ).first()

    def get_transactions_by_account(
        self,
        account_id: str,
        limit: int = 100,
        since: Optional[datetime] = None,
    ) -> list[TransactionRecord]:
        """Get recent transactions for an account (as sender or receiver)."""
        with self.get_session() as session:
            query = session.query(TransactionRecord).filter(
                (TransactionRecord.sender_id == account_id)
                | (TransactionRecord.receiver_id == account_id)
            )
            if since:
                query = query.filter(TransactionRecord.timestamp >= since)
            return query.order_by(TransactionRecord.timestamp.desc()).limit(limit).all()

    def get_fraud_transactions(self, limit: int = 100) -> list[TransactionRecord]:
        """Get confirmed fraud transactions."""
        with self.get_session() as session:
            return (
                session.query(TransactionRecord)
                .filter_by(is_fraud=True)
                .order_by(TransactionRecord.timestamp.desc())
                .limit(limit)
                .all()
            )

    # ── Account Operations ──────────────────────────────────────

    def upsert_account(self, account_id: str, **kwargs) -> AccountRecord:
        """Create or update an account record."""
        with self.get_session() as session:
            record = session.query(AccountRecord).filter_by(
                account_id=account_id
            ).first()

            if record:
                for key, value in kwargs.items():
                    if hasattr(record, key):
                        setattr(record, key, value)
                record.updated_at = datetime.utcnow()
            else:
                record = AccountRecord(account_id=account_id, **kwargs)
                session.add(record)

            session.commit()
            session.refresh(record)
            return record

    def get_high_risk_accounts(self, limit: int = 50) -> list[AccountRecord]:
        """Fetch accounts with HIGH or CRITICAL risk tier."""
        with self.get_session() as session:
            return (
                session.query(AccountRecord)
                .filter(AccountRecord.risk_tier.in_(["HIGH", "CRITICAL"]))
                .order_by(AccountRecord.updated_at.desc())
                .limit(limit)
                .all()
            )

    # ── Alert Operations ────────────────────────────────────────

    def create_alert(
        self,
        transaction_id: str,
        account_id: str,
        risk_score: float,
        severity: str = "MEDIUM",
        reason: str = "",
        pattern_type: Optional[str] = None,
        model_contributions: Optional[dict] = None,
    ) -> AlertRecord:
        """Create a new AML alert."""
        import uuid

        with self.get_session() as session:
            alert = AlertRecord(
                alert_id=str(uuid.uuid4()),
                transaction_id=transaction_id,
                account_id=account_id,
                risk_score=risk_score,
                severity=severity,
                reason=reason,
                pattern_type=pattern_type,
                model_contributions=model_contributions or {},
            )
            session.add(alert)

            # Audit log
            audit = AuditLog(
                entity_type="alert",
                entity_id=alert.alert_id,
                action="created",
                actor="system",
                details=f"Alert created: {reason}",
            )
            session.add(audit)

            session.commit()
            session.refresh(alert)
            return alert

    def get_open_alerts(self, limit: int = 100) -> list[AlertRecord]:
        """Get all open alerts."""
        with self.get_session() as session:
            return (
                session.query(AlertRecord)
                .filter(AlertRecord.status.in_(["OPEN", "UNDER_REVIEW"]))
                .order_by(AlertRecord.created_at.desc())
                .limit(limit)
                .all()
            )

    def resolve_alert(
        self,
        alert_id: str,
        is_true_positive: bool,
        analyst_notes: str = "",
        analyst: str = "system",
    ) -> Optional[AlertRecord]:
        """Resolve an alert as true or false positive."""
        with self.get_session() as session:
            alert = session.query(AlertRecord).filter_by(alert_id=alert_id).first()
            if not alert:
                return None

            old_status = alert.status
            alert.status = (
                "RESOLVED_TRUE_POSITIVE" if is_true_positive else "RESOLVED_FALSE_POSITIVE"
            )
            alert.resolved_at = datetime.utcnow()
            alert.analyst_notes = analyst_notes

            # Audit log
            audit = AuditLog(
                entity_type="alert",
                entity_id=alert_id,
                action="resolved",
                actor=analyst,
                old_value={"status": old_status},
                new_value={"status": alert.status},
                details=analyst_notes,
            )
            session.add(audit)
            session.commit()
            session.refresh(alert)
            return alert

    # ── Analytics ───────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Get database statistics."""
        with self.get_session() as session:
            tx_count = session.query(TransactionRecord).count()
            fraud_count = session.query(TransactionRecord).filter_by(is_fraud=True).count()
            account_count = session.query(AccountRecord).count()
            alert_count = session.query(AlertRecord).count()
            open_alerts = (
                session.query(AlertRecord)
                .filter(AlertRecord.status.in_(["OPEN", "UNDER_REVIEW"]))
                .count()
            )

            return {
                "total_transactions": tx_count,
                "fraud_transactions": fraud_count,
                "fraud_rate": fraud_count / max(tx_count, 1),
                "total_accounts": account_count,
                "total_alerts": alert_count,
                "open_alerts": open_alerts,
            }


# ── CLI Entrypoint ──────────────────────────────────────────────────

@click.command()
@click.option("--init", "do_init", is_flag=True, help="Initialize database schema")
@click.option("--stats", "do_stats", is_flag=True, help="Show database statistics")
@click.option("--load-sample", is_flag=True, help="Load sample data into DB")
@click.option("--sample-size", default=1000, type=int, help="Number of sample records")
def main(do_init: bool, do_stats: bool, load_sample: bool, sample_size: int):
    """PostgreSQL database management CLI."""
    console.print("\n[bold]🗄️  AML PostgreSQL Client[/]\n")

    client = PostgresClient()

    if do_init:
        client.init_schema()

    if load_sample:
        from src.ingestion.paysim_generator import generate_synthetic_transactions

        console.print(f"[bold]Loading {sample_size:,} sample transactions...[/]")
        transactions = list(generate_synthetic_transactions(num_records=sample_size))
        count = client.bulk_insert_transactions(transactions)
        console.print(f"[green]✅ Inserted {count:,} transactions[/]")

    if do_stats:
        stats = client.get_stats()
        console.print("\n[bold]📊 Database Statistics[/]")
        for key, value in stats.items():
            if isinstance(value, float):
                console.print(f"  {key}: {value:.4f}")
            else:
                console.print(f"  {key}: {value:,}")


if __name__ == "__main__":
    main()
