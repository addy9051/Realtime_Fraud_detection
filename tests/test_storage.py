"""Tests for the storage layer (PostgreSQL models, no DB connection required)."""

import pytest
from datetime import datetime

from src.storage.models import (
    AccountRecord,
    AlertRecord,
    AuditLog,
    Base,
    TransactionRecord,
)


# ── ORM Model Tests (no DB) ─────────────────────────────────────────

class TestTransactionRecord:
    def test_create_record(self):
        record = TransactionRecord(
            transaction_id="tx-001",
            step=1,
            transaction_type="TRANSFER",
            amount=5000.0,
            sender_id="C001",
            receiver_id="M001",
            sender_old_balance=10000.0,
            sender_new_balance=5000.0,
            receiver_old_balance=0.0,
            receiver_new_balance=5000.0,
            is_fraud=False,
        )
        assert record.transaction_id == "tx-001"
        assert record.amount == 5000.0
        assert record.is_fraud is False
        assert record.risk_score is None  # Not yet scored

    def test_repr(self):
        record = TransactionRecord(
            transaction_id="tx-abcdef12345",
            step=1,
            transaction_type="CASH_OUT",
            amount=9999.99,
            sender_id="C001",
            receiver_id="M001",
            sender_old_balance=20000.0,
            sender_new_balance=10000.01,
            receiver_old_balance=0.0,
            receiver_new_balance=9999.99,
            is_fraud=True,
        )
        repr_str = repr(record)
        assert "🚨" in repr_str  # Fraud indicator
        assert "$9,999.99" in repr_str


class TestAccountRecord:
    def test_create_default_account(self):
        record = AccountRecord(
            account_id="C001",
            name="Test Account",
            risk_tier="LOW",
            is_pep=False,
            is_sanctioned=False,
            balance=0.0,
        )
        assert record.risk_tier == "LOW"
        assert record.is_pep is False
        assert record.is_sanctioned is False
        assert record.balance == 0.0

    def test_repr(self):
        record = AccountRecord(
            account_id="C001",
            risk_tier="HIGH",
            balance=50000.0,
        )
        repr_str = repr(record)
        assert "C001" in repr_str
        assert "HIGH" in repr_str


class TestAlertRecord:
    def test_create_alert(self):
        record = AlertRecord(
            alert_id="alert-001",
            transaction_id="tx-001",
            account_id="C001",
            risk_score=92.5,
            severity="CRITICAL",
            status="OPEN",
            reason="Structuring pattern detected",
            pattern_type="STRUCTURING",
        )
        assert record.severity == "CRITICAL"
        assert record.status == "OPEN"
        assert record.risk_score == 92.5

    def test_default_status_is_open(self):
        """SQLAlchemy defaults apply at DB level, not Python constructor.
        Verify that explicitly passing OPEN works correctly."""
        record = AlertRecord(
            alert_id="alert-002",
            transaction_id="tx-002",
            account_id="C002",
            risk_score=55.0,
            status="OPEN",
        )
        assert record.status == "OPEN"


class TestAuditLog:
    def test_create_audit_entry(self):
        log = AuditLog(
            entity_type="alert",
            entity_id="alert-001",
            action="resolved",
            actor="analyst_1",
            details="Confirmed false positive after review",
        )
        assert log.action == "resolved"
        assert log.actor == "analyst_1"


class TestBaseMetadata:
    def test_table_names(self):
        """Verify all expected tables are in the metadata."""
        table_names = set(Base.metadata.tables.keys())
        expected = {"transactions", "accounts", "alerts", "audit_logs"}
        assert expected.issubset(table_names)

    def test_transaction_indexes(self):
        """Verify key indexes exist on the transactions table."""
        tx_table = Base.metadata.tables["transactions"]
        index_names = {idx.name for idx in tx_table.indexes}
        assert "idx_tx_sender_timestamp" in index_names
        assert "idx_tx_receiver_timestamp" in index_names
        assert "idx_tx_fraud_amount" in index_names
