"""Tests for the streaming layer (Kafka-independent)."""

import pytest
from datetime import datetime, timedelta

from src.ingestion.schema import Transaction, TransactionType
from src.streaming.flink_processor import PatternType, StreamProcessor
from src.streaming.kafka_consumer import TransactionConsumer


# ── Stream Processor (CEP) Tests ────────────────────────────────────

class TestStreamProcessor:
    """Tests for the CEP pattern detection engine."""

    def _make_tx(
        self,
        sender: str = "C001",
        receiver: str = "M001",
        amount: float = 1000.0,
        tx_type: TransactionType = TransactionType.TRANSFER,
        timestamp: datetime | None = None,
        is_fraud: bool = False,
    ) -> Transaction:
        # Use a high starting balance to avoid negative balance validation errors
        old_balance = max(amount * 2, 10000.0)
        return Transaction(
            step=1,
            transaction_type=tx_type,
            amount=amount,
            sender_id=sender,
            receiver_id=receiver,
            sender_old_balance=old_balance,
            sender_new_balance=old_balance - amount,
            receiver_old_balance=0.0,
            receiver_new_balance=amount,
            is_fraud=is_fraud,
            timestamp=timestamp or datetime.utcnow(),
        )

    def test_no_pattern_on_normal_tx(self):
        processor = StreamProcessor()
        tx = self._make_tx(amount=500.0)
        matches = processor.process_transaction(tx)
        assert len(matches) == 0

    def test_detect_large_cash_out(self):
        processor = StreamProcessor()
        tx = self._make_tx(
            amount=75_000.0,
            tx_type=TransactionType.CASH_OUT,
        )
        matches = processor.process_transaction(tx)
        pattern_types = [m.pattern_type for m in matches]
        assert PatternType.LARGE_CASH_OUT in pattern_types

    def test_detect_structuring(self):
        processor = StreamProcessor()
        base_time = datetime(2024, 6, 1, 10, 0, 0)

        # Send 4 transactions just below $10K (structuring)
        for i in range(4):
            tx = self._make_tx(
                amount=9500.0 + i * 100,  # $9500, $9600, $9700, $9800
                timestamp=base_time + timedelta(hours=i),
            )
            matches = processor.process_transaction(tx)

        # The 3rd or 4th transaction should trigger structuring
        all_matches = processor.get_all_matches()
        structuring = [m for m in all_matches if m.pattern_type == PatternType.STRUCTURING]
        assert len(structuring) >= 1, "Should detect structuring pattern"

    def test_detect_rapid_movement(self):
        processor = StreamProcessor()
        base_time = datetime(2024, 6, 1, 10, 0, 0)

        # Send 6 transactions in 10 minutes (rapid movement)
        for i in range(6):
            tx = self._make_tx(
                amount=2000.0,
                receiver=f"M{i:03d}",
                timestamp=base_time + timedelta(minutes=i),
            )
            matches = processor.process_transaction(tx)

        all_matches = processor.get_all_matches()
        rapid = [m for m in all_matches if m.pattern_type == PatternType.RAPID_MOVEMENT]
        assert len(rapid) >= 1, "Should detect rapid movement"

    def test_detect_fan_out(self):
        processor = StreamProcessor()
        base_time = datetime(2024, 6, 1, 10, 0, 0)

        # One sender to 6 different receivers in 1 hour
        for i in range(6):
            tx = self._make_tx(
                sender="C_FANOUT",
                receiver=f"M_RECV_{i:03d}",
                amount=3000.0,
                timestamp=base_time + timedelta(minutes=i * 5),
            )
            processor.process_transaction(tx)

        all_matches = processor.get_all_matches()
        fan_out = [m for m in all_matches if m.pattern_type == PatternType.FAN_OUT]
        assert len(fan_out) >= 1, "Should detect fan-out pattern"

    def test_pattern_summary(self):
        processor = StreamProcessor()
        # Just process some normal transactions
        for i in range(10):
            tx = self._make_tx(amount=100.0 * (i + 1))
            processor.process_transaction(tx)

        summary = processor.get_summary()
        assert isinstance(summary, dict)


# ── Consumer Tests (Kafka-independent) ──────────────────────────────

class TestTransactionConsumer:
    """Tests for Kafka consumer message processing (no broker needed)."""

    def test_process_valid_message(self):
        consumer = TransactionConsumer(config_path=None)
        raw = {
            "step": 1,
            "transaction_type": "TRANSFER",
            "amount": 5000.0,
            "sender_id": "C001",
            "receiver_id": "M001",
            "sender_old_balance": 10000.0,
            "sender_new_balance": 5000.0,
            "receiver_old_balance": 0.0,
            "receiver_new_balance": 5000.0,
            "is_fraud": False,
            "is_flagged_fraud": False,
        }
        tx = consumer.process_message(raw)
        assert tx is not None
        assert tx.amount == 5000.0
        assert tx.sender_id == "C001"

    def test_process_paysim_format(self):
        consumer = TransactionConsumer(config_path=None)
        raw = {
            "step": 1,
            "type": "CASH_OUT",
            "amount": 8000.0,
            "nameOrig": "C999",
            "oldbalanceOrg": 20000.0,
            "newbalanceOrig": 12000.0,
            "nameDest": "M555",
            "oldbalanceDest": 0.0,
            "newbalanceDest": 8000.0,
            "isFraud": 1,
            "isFlaggedFraud": 0,
        }
        tx = consumer.process_message(raw)
        assert tx is not None
        assert tx.sender_id == "C999"
        assert tx.is_fraud is True

    def test_process_invalid_message(self):
        consumer = TransactionConsumer(config_path=None)
        raw = {"invalid": "data"}
        tx = consumer.process_message(raw)
        assert tx is None

    def test_process_event_wrapped(self):
        consumer = TransactionConsumer(config_path=None)
        raw = {
            "event_id": "evt-001",
            "event_type": "transaction.created",
            "payload": {
                "step": 1,
                "transaction_type": "PAYMENT",
                "amount": 250.0,
                "sender_id": "C001",
                "receiver_id": "M001",
                "sender_old_balance": 1000.0,
                "sender_new_balance": 750.0,
                "receiver_old_balance": 0.0,
                "receiver_new_balance": 250.0,
            },
        }
        tx = consumer.process_message(raw)
        assert tx is not None
        assert tx.amount == 250.0
