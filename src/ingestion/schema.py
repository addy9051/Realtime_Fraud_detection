"""
Transaction & Account Schemas
==============================
Pydantic models for data validation across the entire AML pipeline.
These schemas are the single source of truth for data shapes.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ── Enumerations ────────────────────────────────────────────────────

class TransactionType(str, Enum):
    """Types of financial transactions (aligned with PaySim)."""
    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"


class RiskTier(str, Enum):
    """Account risk classification tiers."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class AlertSeverity(str, Enum):
    """Alert severity levels for flagged transactions."""
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class AlertStatus(str, Enum):
    """Lifecycle status of an alert."""
    OPEN = "OPEN"
    UNDER_REVIEW = "UNDER_REVIEW"
    ESCALATED = "ESCALATED"
    RESOLVED_TRUE_POSITIVE = "RESOLVED_TRUE_POSITIVE"
    RESOLVED_FALSE_POSITIVE = "RESOLVED_FALSE_POSITIVE"
    SAR_FILED = "SAR_FILED"


# ── Core Schemas ────────────────────────────────────────────────────

class Transaction(BaseModel):
    """
    A single financial transaction flowing through the AML pipeline.
    
    Fields are aligned with PaySim dataset columns + enrichments.
    """
    transaction_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for the transaction",
    )
    step: int = Field(
        ge=0,
        description="Time step in the simulation (1 step = 1 hour in PaySim)",
    )
    transaction_type: TransactionType = Field(
        description="Type of transaction",
    )
    amount: float = Field(
        gt=0,
        description="Transaction amount in base currency",
    )
    sender_id: str = Field(
        description="Originator account identifier",
    )
    sender_name: str = Field(
        default="",
        description="Originator name/alias",
    )
    sender_old_balance: float = Field(
        ge=0,
        description="Sender balance before transaction",
    )
    sender_new_balance: float = Field(
        ge=0,
        description="Sender balance after transaction",
    )
    receiver_id: str = Field(
        description="Beneficiary account identifier",
    )
    receiver_name: str = Field(
        default="",
        description="Beneficiary name/alias",
    )
    receiver_old_balance: float = Field(
        ge=0,
        description="Receiver balance before transaction",
    )
    receiver_new_balance: float = Field(
        ge=0,
        description="Receiver balance after transaction",
    )
    is_fraud: bool = Field(
        default=False,
        description="Ground truth fraud label",
    )
    is_flagged_fraud: bool = Field(
        default=False,
        description="Whether the system flagged this as fraud",
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="UTC timestamp of the transaction",
    )

    # ── Enrichment fields (populated in later pipeline stages) ──
    risk_score: Optional[float] = Field(
        default=None,
        ge=0,
        le=100,
        description="ML ensemble risk score (0–100), populated in Layer 5",
    )
    country_code: Optional[str] = Field(
        default=None,
        description="ISO-3166 country code of transaction origin",
    )

    @field_validator("amount")
    @classmethod
    def validate_amount_precision(cls, v: float) -> float:
        """Round to 2 decimal places."""
        return round(v, 2)

    def to_kafka_dict(self) -> dict:
        """Serialize for Kafka producer (JSON-safe)."""
        data = self.model_dump()
        data["timestamp"] = self.timestamp.isoformat()
        data["transaction_type"] = self.transaction_type.value
        return data

    @classmethod
    def from_paysim_row(cls, row: dict) -> "Transaction":
        """
        Create a Transaction from a PaySim CSV row.
        
        PaySim columns: step, type, amount, nameOrig, oldbalanceOrg,
                        newbalanceOrig, nameDest, oldbalanceDest,
                        newbalanceDest, isFraud, isFlaggedFraud
        """
        return cls(
            step=int(row["step"]),
            transaction_type=TransactionType(row["type"]),
            amount=float(row["amount"]),
            sender_id=row["nameOrig"],
            sender_name=row["nameOrig"],
            sender_old_balance=float(row["oldbalanceOrg"]),
            sender_new_balance=float(row["newbalanceOrig"]),
            receiver_id=row["nameDest"],
            receiver_name=row["nameDest"],
            receiver_old_balance=float(row["oldbalanceDest"]),
            receiver_new_balance=float(row["newbalanceDest"]),
            is_fraud=bool(int(row["isFraud"])),
            is_flagged_fraud=bool(int(row["isFlaggedFraud"])),
        )


class Account(BaseModel):
    """An account (customer/entity) in the AML system."""
    account_id: str = Field(description="Unique account identifier")
    name: str = Field(default="", description="Account holder name")
    balance: float = Field(ge=0, default=0.0, description="Current balance")
    country_code: str = Field(default="US", description="ISO country code")
    risk_tier: RiskTier = Field(default=RiskTier.LOW, description="Risk classification")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    is_pep: bool = Field(default=False, description="Politically Exposed Person flag")
    is_sanctioned: bool = Field(default=False, description="On sanctions list")
    total_transactions: int = Field(default=0, ge=0)
    total_volume: float = Field(default=0.0, ge=0)


class Alert(BaseModel):
    """An AML alert generated by the detection system."""
    alert_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique alert identifier",
    )
    transaction_id: str = Field(description="Triggering transaction ID")
    account_id: str = Field(description="Account under investigation")
    severity: AlertSeverity = Field(default=AlertSeverity.MEDIUM)
    status: AlertStatus = Field(default=AlertStatus.OPEN)
    risk_score: float = Field(ge=0, le=100, description="Risk score at alert time")
    reason: str = Field(default="", description="Human-readable alert reason")
    model_contributions: dict = Field(
        default_factory=dict,
        description="Per-model scores: {'xgboost': 0.85, 'gnn': 0.72, ...}",
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)
    resolved_at: Optional[datetime] = Field(default=None)
    analyst_notes: str = Field(default="")


# ── Streaming Event Wrapper ─────────────────────────────────────────

class TransactionEvent(BaseModel):
    """
    Kafka event envelope wrapping a transaction with metadata.
    Used for the streaming pipeline.
    """
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    event_type: str = Field(default="transaction.created")
    source: str = Field(default="paysim")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    payload: Transaction

    def to_kafka_bytes(self) -> bytes:
        """Serialize the event to JSON bytes for Kafka."""
        import json
        data = self.model_dump()
        data["timestamp"] = self.timestamp.isoformat()
        data["payload"] = self.payload.to_kafka_dict()
        return json.dumps(data).encode("utf-8")
