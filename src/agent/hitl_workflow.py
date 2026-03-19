"""
Human-in-the-Loop Workflow
============================
Alert review pipeline with analyst assignment, escalation
paths, and audit trail for compliance documentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class AlertStatus(str, Enum):
    PENDING = "PENDING"
    ASSIGNED = "ASSIGNED"
    INVESTIGATING = "INVESTIGATING"
    ESCALATED = "ESCALATED"
    SAR_FILED = "SAR_FILED"
    DISMISSED = "DISMISSED"
    CLOSED = "CLOSED"


class AlertPriority(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class AuditEntry:
    """Single audit trail entry."""
    timestamp: str
    action: str
    user: str
    details: str


@dataclass
class AlertCase:
    """An alert case for analyst review."""
    case_id: str
    transaction_id: str
    risk_score: float
    priority: AlertPriority
    status: AlertStatus = AlertStatus.PENDING
    assigned_to: Optional[str] = None
    rule_flags: list[str] = field(default_factory=list)
    ai_analysis: str = ""
    ai_recommendation: str = ""
    analyst_notes: str = ""
    sar_id: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    audit_trail: list[AuditEntry] = field(default_factory=list)
    sla_deadline: Optional[str] = None


class HITLWorkflow:
    """
    Human-in-the-Loop alert management workflow.

    Features:
        - Automatic priority assignment based on risk score
        - Analyst assignment and workload balancing
        - Escalation paths for high-severity alerts
        - Audit trail for regulatory compliance
        - SLA tracking for timely review
    """

    def __init__(self):
        self.cases: dict[str, AlertCase] = {}
        self.analysts: dict[str, list[str]] = {}  # analyst_id -> [case_ids]

    def create_case(
        self,
        transaction_id: str,
        risk_score: float,
        rule_flags: list[str] | None = None,
        ai_analysis: str = "",
        ai_recommendation: str = "",
    ) -> AlertCase:
        """
        Create a new alert case from a triggered alert.

        Auto-assigns priority based on risk score.
        """
        case_id = f"CASE-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}-{abs(hash(transaction_id)) % 10000:04d}"

        priority = self._assign_priority(risk_score)

        case = AlertCase(
            case_id=case_id,
            transaction_id=transaction_id,
            risk_score=risk_score,
            priority=priority,
            rule_flags=rule_flags or [],
            ai_analysis=ai_analysis,
            ai_recommendation=ai_recommendation,
        )

        case.audit_trail.append(AuditEntry(
            timestamp=datetime.utcnow().isoformat(),
            action="CASE_CREATED",
            user="SYSTEM",
            details=f"Alert case created with priority {priority.value} (score: {risk_score})",
        ))

        self.cases[case_id] = case
        return case

    def assign_case(self, case_id: str, analyst_id: str) -> AlertCase:
        """Assign a case to an analyst."""
        case = self._get_case(case_id)
        case.assigned_to = analyst_id
        case.status = AlertStatus.ASSIGNED
        case.updated_at = datetime.utcnow().isoformat()

        if analyst_id not in self.analysts:
            self.analysts[analyst_id] = []
        self.analysts[analyst_id].append(case_id)

        case.audit_trail.append(AuditEntry(
            timestamp=datetime.utcnow().isoformat(),
            action="CASE_ASSIGNED",
            user="SYSTEM",
            details=f"Assigned to analyst {analyst_id}",
        ))

        return case

    def update_status(
        self,
        case_id: str,
        new_status: AlertStatus,
        analyst_id: str,
        notes: str = "",
    ) -> AlertCase:
        """Update case status with audit trail."""
        case = self._get_case(case_id)
        old_status = case.status
        case.status = new_status
        case.updated_at = datetime.utcnow().isoformat()

        if notes:
            case.analyst_notes = notes

        case.audit_trail.append(AuditEntry(
            timestamp=datetime.utcnow().isoformat(),
            action=f"STATUS_CHANGE",
            user=analyst_id,
            details=f"{old_status.value} → {new_status.value}. {notes}",
        ))

        return case

    def escalate(self, case_id: str, analyst_id: str, reason: str) -> AlertCase:
        """Escalate a case to senior review."""
        case = self._get_case(case_id)
        case.status = AlertStatus.ESCALATED
        case.priority = AlertPriority.CRITICAL
        case.updated_at = datetime.utcnow().isoformat()

        case.audit_trail.append(AuditEntry(
            timestamp=datetime.utcnow().isoformat(),
            action="ESCALATED",
            user=analyst_id,
            details=f"Escalated: {reason}",
        ))

        return case

    def dismiss(self, case_id: str, analyst_id: str, reason: str) -> AlertCase:
        """Dismiss a case as non-suspicious."""
        case = self._get_case(case_id)
        case.status = AlertStatus.DISMISSED
        case.updated_at = datetime.utcnow().isoformat()

        case.audit_trail.append(AuditEntry(
            timestamp=datetime.utcnow().isoformat(),
            action="DISMISSED",
            user=analyst_id,
            details=f"Dismissed: {reason}",
        ))

        return case

    def file_sar(self, case_id: str, analyst_id: str, sar_id: str) -> AlertCase:
        """Mark case as SAR filed."""
        case = self._get_case(case_id)
        case.status = AlertStatus.SAR_FILED
        case.sar_id = sar_id
        case.updated_at = datetime.utcnow().isoformat()

        case.audit_trail.append(AuditEntry(
            timestamp=datetime.utcnow().isoformat(),
            action="SAR_FILED",
            user=analyst_id,
            details=f"SAR {sar_id} filed for transaction {case.transaction_id}",
        ))

        return case

    # ── Queries ─────────────────────────────────────────────────

    def get_pending_cases(self, priority: Optional[AlertPriority] = None) -> list[AlertCase]:
        """Get pending cases, optionally filtered by priority."""
        cases = [c for c in self.cases.values() if c.status == AlertStatus.PENDING]
        if priority:
            cases = [c for c in cases if c.priority == priority]
        return sorted(cases, key=lambda c: c.risk_score, reverse=True)

    def get_analyst_workload(self, analyst_id: str) -> list[AlertCase]:
        """Get active cases for an analyst."""
        case_ids = self.analysts.get(analyst_id, [])
        return [
            self.cases[cid] for cid in case_ids
            if cid in self.cases and self.cases[cid].status not in {
                AlertStatus.DISMISSED, AlertStatus.CLOSED
            }
        ]

    def get_stats(self) -> dict:
        """Get workflow statistics."""
        total = len(self.cases)
        by_status = {}
        by_priority = {}
        for case in self.cases.values():
            by_status[case.status.value] = by_status.get(case.status.value, 0) + 1
            by_priority[case.priority.value] = by_priority.get(case.priority.value, 0) + 1

        return {
            "total_cases": total,
            "by_status": by_status,
            "by_priority": by_priority,
            "analysts_active": len(self.analysts),
        }

    # ── Private ─────────────────────────────────────────────────

    def _get_case(self, case_id: str) -> AlertCase:
        if case_id not in self.cases:
            raise ValueError(f"Case {case_id} not found")
        return self.cases[case_id]

    def _assign_priority(self, risk_score: float) -> AlertPriority:
        if risk_score >= 75:
            return AlertPriority.CRITICAL
        elif risk_score >= 50:
            return AlertPriority.HIGH
        elif risk_score >= 25:
            return AlertPriority.MEDIUM
        else:
            return AlertPriority.LOW
