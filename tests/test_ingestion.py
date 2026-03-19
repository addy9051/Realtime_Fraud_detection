"""Tests for the data ingestion layer."""

import pytest
from datetime import datetime

from src.ingestion.schema import (
    Account,
    Alert,
    AlertSeverity,
    AlertStatus,
    RiskTier,
    Transaction,
    TransactionEvent,
    TransactionType,
)
from src.ingestion.paysim_generator import (
    generate_synthetic_transactions,
    save_transactions_csv,
    load_paysim_csv,
)


# ── Schema Tests ────────────────────────────────────────────────────

class TestTransactionSchema:
    """Tests for the Transaction Pydantic model."""

    def test_create_valid_transaction(self):
        tx = Transaction(
            step=1,
            transaction_type=TransactionType.TRANSFER,
            amount=1000.50,
            sender_id="C001",
            receiver_id="M001",
            sender_old_balance=5000.0,
            sender_new_balance=3999.50,
            receiver_old_balance=2000.0,
            receiver_new_balance=3000.50,
        )
        assert tx.amount == 1000.50
        assert tx.transaction_type == TransactionType.TRANSFER
        assert tx.is_fraud is False
        assert tx.risk_score is None

    def test_amount_precision(self):
        tx = Transaction(
            step=1,
            transaction_type=TransactionType.PAYMENT,
            amount=99.999,
            sender_id="C001",
            receiver_id="M001",
            sender_old_balance=1000.0,
            sender_new_balance=900.0,
            receiver_old_balance=0.0,
            receiver_new_balance=100.0,
        )
        assert tx.amount == 100.0  # Rounded to 2 decimal places

    def test_invalid_negative_amount(self):
        with pytest.raises(Exception):
            Transaction(
                step=1,
                transaction_type=TransactionType.PAYMENT,
                amount=-100,
                sender_id="C001",
                receiver_id="M001",
                sender_old_balance=1000.0,
                sender_new_balance=1100.0,
                receiver_old_balance=0.0,
                receiver_new_balance=0.0,
            )

    def test_to_kafka_dict(self):
        tx = Transaction(
            step=1,
            transaction_type=TransactionType.CASH_OUT,
            amount=500.0,
            sender_id="C001",
            receiver_id="M001",
            sender_old_balance=1000.0,
            sender_new_balance=500.0,
            receiver_old_balance=0.0,
            receiver_new_balance=500.0,
        )
        kafka_dict = tx.to_kafka_dict()
        assert isinstance(kafka_dict, dict)
        assert kafka_dict["transaction_type"] == "CASH_OUT"
        assert isinstance(kafka_dict["timestamp"], str)
        assert kafka_dict["amount"] == 500.0

    def test_from_paysim_row(self):
        row = {
            "step": "1",
            "type": "TRANSFER",
            "amount": "1500.50",
            "nameOrig": "C12345",
            "oldbalanceOrg": "5000.00",
            "newbalanceOrig": "3499.50",
            "nameDest": "M67890",
            "oldbalanceDest": "1000.00",
            "newbalanceDest": "2500.50",
            "isFraud": "1",
            "isFlaggedFraud": "0",
        }
        tx = Transaction.from_paysim_row(row)
        assert tx.step == 1
        assert tx.transaction_type == TransactionType.TRANSFER
        assert tx.amount == 1500.50
        assert tx.sender_id == "C12345"
        assert tx.is_fraud is True
        assert tx.is_flagged_fraud is False


class TestAccountSchema:
    def test_create_default_account(self):
        acc = Account(account_id="C001")
        assert acc.risk_tier == RiskTier.LOW
        assert acc.is_pep is False
        assert acc.balance == 0.0

    def test_high_risk_account(self):
        acc = Account(
            account_id="C999",
            risk_tier=RiskTier.CRITICAL,
            is_pep=True,
            country_code="IR",
        )
        assert acc.risk_tier == RiskTier.CRITICAL
        assert acc.is_pep is True


class TestAlertSchema:
    def test_create_alert(self):
        alert = Alert(
            transaction_id="tx-001",
            account_id="C001",
            risk_score=85.5,
            severity=AlertSeverity.HIGH,
            reason="Structuring detected",
        )
        assert alert.severity == AlertSeverity.HIGH
        assert alert.status == AlertStatus.OPEN
        assert alert.risk_score == 85.5


class TestTransactionEvent:
    def test_kafka_bytes(self):
        tx = Transaction(
            step=1,
            transaction_type=TransactionType.TRANSFER,
            amount=1000.0,
            sender_id="C001",
            receiver_id="M001",
            sender_old_balance=5000.0,
            sender_new_balance=4000.0,
            receiver_old_balance=0.0,
            receiver_new_balance=1000.0,
        )
        event = TransactionEvent(payload=tx)
        kafka_bytes = event.to_kafka_bytes()
        assert isinstance(kafka_bytes, bytes)
        assert b"transaction.created" in kafka_bytes


# ── Generator Tests ─────────────────────────────────────────────────

class TestPaySimGenerator:
    def test_generate_transactions(self):
        txns = list(generate_synthetic_transactions(num_records=100, seed=42))
        assert len(txns) == 100
        assert all(isinstance(tx, Transaction) for tx in txns)

    def test_fraud_rate(self):
        txns = list(generate_synthetic_transactions(
            num_records=10000, fraud_rate=0.05, seed=42
        ))
        fraud_count = sum(1 for tx in txns if tx.is_fraud)
        actual_rate = fraud_count / len(txns)
        assert 0.04 <= actual_rate <= 0.06

    def test_transaction_types(self):
        txns = list(generate_synthetic_transactions(num_records=1000, seed=42))
        types = set(tx.transaction_type for tx in txns)
        assert len(types) >= 2

    def test_reproducibility(self):
        txns1 = list(generate_synthetic_transactions(num_records=50, seed=123))
        txns2 = list(generate_synthetic_transactions(num_records=50, seed=123))
        assert [tx.amount for tx in txns1] == [tx.amount for tx in txns2]

    def test_save_and_load_csv(self, tmp_path):
        txns = list(generate_synthetic_transactions(num_records=50, seed=42))
        output = tmp_path / "test_paysim.csv"
        count = save_transactions_csv(txns, output)
        assert count == 50
        assert output.exists()
        loaded = list(load_paysim_csv(output))
        assert len(loaded) == 50
        assert loaded[0].amount == txns[0].amount
