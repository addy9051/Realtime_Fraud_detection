"""
SAR (Suspicious Activity Report) Generator
=============================================
Automated generation of FinCEN-style Suspicious Activity
Reports from transaction alert data.

Produces structured SAR narratives following BSA/AML
filing requirements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class SARReport:
    """Structured Suspicious Activity Report."""
    sar_id: str
    filing_date: str
    transaction_id: str
    subject_name: str
    subject_id: str
    suspicious_activity_type: list[str]
    amount_involved: float
    date_of_activity: str
    narrative: str
    risk_indicators: list[str]
    recommendation: str
    filing_institution: str = "AML Detection System"
    status: str = "DRAFT"


class SARGenerator:
    """
    Generate Suspicious Activity Report drafts.

    Follows FinCEN SAR filing format with:
        - Subject information
        - Suspicious activity description
        - Supporting narrative
        - Risk indicators
    """

    # SAR activity type codes
    ACTIVITY_TYPES = {
        "structuring": "Structuring/Smurfing",
        "money_laundering": "Money Laundering",
        "terrorist_financing": "Terrorist Financing",
        "fraud": "Fraud",
        "identity_theft": "Identity Theft",
        "insider_abuse": "Insider Abuse",
        "sanctions": "OFAC/Sanctions",
        "other": "Other Suspicious Activity",
    }

    def generate(
        self,
        transaction_id: str,
        alert_reason: str,
        investigation_notes: str = "",
        transaction_data: Optional[dict] = None,
        risk_assessment: Optional[dict] = None,
    ) -> SARReport:
        """
        Generate a SAR report draft.

        Args:
            transaction_id: Transaction that triggered the alert.
            alert_reason: Primary reason for filing.
            investigation_notes: Additional investigator notes.
            transaction_data: Full transaction details.
            risk_assessment: Risk engine assessment.

        Returns:
            SARReport draft ready for human review.
        """
        tx = transaction_data or {}
        risk = risk_assessment or {}

        # Determine activity types
        activity_types = self._classify_activity(alert_reason, tx)

        # Extract subject info
        subject_name = tx.get("sender_name", tx.get("sender_id", "Unknown"))
        subject_id = tx.get("sender_id", "Unknown")
        amount = tx.get("amount", 0)

        # Generate narrative
        narrative = self._build_narrative(
            transaction_id=transaction_id,
            alert_reason=alert_reason,
            investigation_notes=investigation_notes,
            tx=tx,
            risk=risk,
        )

        # Identify risk indicators
        indicators = self._extract_indicators(tx, risk)

        # Recommendation
        risk_score = risk.get("risk_score", 50)
        if risk_score >= 85:
            recommendation = "FILE IMMEDIATELY — Critical risk level. Recommend account hold."
        elif risk_score >= 75:
            recommendation = "FILE SAR — High risk. Schedule enhanced monitoring."
        else:
            recommendation = "REVIEW REQUIRED — Analyst should verify before filing."

        sar_id = f"SAR-{datetime.utcnow().strftime('%Y%m%d')}-{abs(hash(transaction_id)) % 100000:05d}"

        return SARReport(
            sar_id=sar_id,
            filing_date=datetime.utcnow().strftime("%Y-%m-%d"),
            transaction_id=transaction_id,
            subject_name=subject_name,
            subject_id=subject_id,
            suspicious_activity_type=activity_types,
            amount_involved=amount,
            date_of_activity=tx.get("timestamp", datetime.utcnow().isoformat()),
            narrative=narrative,
            risk_indicators=indicators,
            recommendation=recommendation,
        )

    def generate_batch(
        self,
        alerts: list[dict],
    ) -> list[SARReport]:
        """Generate SAR reports for multiple alerts."""
        return [
            self.generate(
                transaction_id=alert.get("transaction_id", f"tx_{i}"),
                alert_reason=alert.get("alert_reason", "Automated alert"),
                transaction_data=alert,
                risk_assessment=alert.get("risk_assessment"),
            )
            for i, alert in enumerate(alerts)
        ]

    def format_for_filing(self, sar: SARReport) -> str:
        """Format SAR report as a text document for filing."""
        lines = [
            "=" * 60,
            "SUSPICIOUS ACTIVITY REPORT (SAR)",
            "=" * 60,
            f"SAR ID:        {sar.sar_id}",
            f"Filing Date:   {sar.filing_date}",
            f"Status:        {sar.status}",
            f"Institution:   {sar.filing_institution}",
            "",
            "─── SUBJECT INFORMATION ───",
            f"Name/ID:       {sar.subject_name}",
            f"Account ID:    {sar.subject_id}",
            "",
            "─── SUSPICIOUS ACTIVITY ───",
            f"Transaction:   {sar.transaction_id}",
            f"Amount:        ${sar.amount_involved:,.2f}",
            f"Date:          {sar.date_of_activity}",
            f"Activity Type: {', '.join(sar.suspicious_activity_type)}",
            "",
            "─── NARRATIVE ───",
            sar.narrative,
            "",
            "─── RISK INDICATORS ───",
        ]
        for indicator in sar.risk_indicators:
            lines.append(f"  • {indicator}")

        lines.extend([
            "",
            "─── RECOMMENDATION ───",
            sar.recommendation,
            "",
            "=" * 60,
        ])

        return "\n".join(lines)

    # ── Internal Methods ────────────────────────────────────────

    def _classify_activity(self, reason: str, tx: dict) -> list[str]:
        """Classify the type of suspicious activity."""
        types = []
        reason_lower = reason.lower()

        if "structur" in reason_lower or "smurfing" in reason_lower:
            types.append(self.ACTIVITY_TYPES["structuring"])
        if "launder" in reason_lower:
            types.append(self.ACTIVITY_TYPES["money_laundering"])
        if "sanction" in reason_lower:
            types.append(self.ACTIVITY_TYPES["sanctions"])
        if "fraud" in reason_lower:
            types.append(self.ACTIVITY_TYPES["fraud"])
        if "terror" in reason_lower:
            types.append(self.ACTIVITY_TYPES["terrorist_financing"])

        if not types:
            types.append(self.ACTIVITY_TYPES["other"])

        return types

    def _build_narrative(
        self,
        transaction_id: str,
        alert_reason: str,
        investigation_notes: str,
        tx: dict,
        risk: dict,
    ) -> str:
        """Build SAR narrative text."""
        amount = tx.get("amount", 0)
        sender = tx.get("sender_id", "unknown account")
        receiver = tx.get("receiver_id", "unknown account")
        risk_score = risk.get("risk_score", "N/A")

        parts = [
            f"On {tx.get('timestamp', datetime.utcnow().isoformat())}, the AML detection "
            f"system flagged transaction {transaction_id} for review.",
            "",
            f"The transaction involved a {'TRANSFER' if not tx.get('type') else tx['type']} "
            f"of ${amount:,.2f} from account {sender} to account {receiver}. "
            f"The automated risk scoring engine assigned a risk score of {risk_score}/100.",
            "",
            f"Primary alert reason: {alert_reason}",
        ]

        rule_flags = risk.get("rule_flags", []) or tx.get("rule_flags", [])
        if rule_flags:
            parts.append(f"\nTriggered compliance rules: {', '.join(rule_flags)}")

        if investigation_notes:
            parts.append(f"\nInvestigation notes: {investigation_notes}")

        parts.append(
            "\nThis SAR was auto-generated by the AML detection system and "
            "requires review by a qualified compliance analyst before filing "
            "with FinCEN."
        )

        return "\n".join(parts)

    def _extract_indicators(self, tx: dict, risk: dict) -> list[str]:
        """Extract risk indicators for the SAR."""
        indicators = []
        amount = tx.get("amount", 0)

        if amount >= 10000:
            indicators.append(f"Amount exceeds CTR threshold: ${amount:,.2f}")
        if 7000 <= amount < 10000:
            indicators.append("Amount just below CTR threshold — possible structuring")

        flags = risk.get("rule_flags", []) or tx.get("rule_flags", [])
        for flag in flags:
            if flag == "SANCTIONS_HIT":
                indicators.append("Entity matched on sanctions screening")
            elif flag == "PEP_INVOLVED":
                indicators.append("Politically Exposed Person involved")
            elif flag == "RAPID_MOVEMENT":
                indicators.append("Rapid fund movement pattern detected")
            elif flag == "STRUCTURING_SUSPECT":
                indicators.append("Transaction structuring pattern detected")
            elif flag == "DORMANT_REACTIVATION":
                indicators.append("Previously dormant account suddenly active")

        risk_score = risk.get("risk_score", 0)
        if risk_score >= 75:
            indicators.append(f"High ML risk score: {risk_score}/100")

        return indicators
