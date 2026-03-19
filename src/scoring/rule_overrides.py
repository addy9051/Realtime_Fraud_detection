"""
Rule-Based AML Overrides
===========================
Hard-coded AML compliance rules that override or boost
ML model scores. These provide a safety net for known
high-risk patterns that must always be flagged.

Rules are applied AFTER the ensemble scoring and can:
    - Force a minimum risk score (override)
    - Boost the existing score (additive)
    - Flag for mandatory review (annotation)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from rich.console import Console

console = Console()


@dataclass
class RuleResult:
    """Result from rule evaluation."""
    rule_name: str
    triggered: bool
    action: str         # "boost", "override", "flag"
    score_delta: float  # Score change (boost amount or override value)
    reason: str


class AMLRuleEngine:
    """
    Rule-based AML compliance layer.

    Evaluates transactions against regulatory rules and
    generates flags that modify risk scores.
    """

    def __init__(self, ctr_threshold: float = 10_000.0):
        self.ctr_threshold = ctr_threshold
        self.rules = self._register_rules()

    def evaluate(self, transaction: dict) -> list[RuleResult]:
        """
        Evaluate all rules against a transaction.

        Args:
            transaction: Dict with transaction fields.

        Returns:
            List of triggered RuleResults.
        """
        results = []
        for rule_fn in self.rules:
            result = rule_fn(transaction)
            if result.triggered:
                results.append(result)
        return results

    def apply_overrides(
        self,
        risk_score: float,
        rule_results: list[RuleResult],
    ) -> tuple[float, list[str]]:
        """
        Apply rule results to modify the risk score.

        Returns:
            Tuple of (modified_score, list_of_flag_names).
        """
        modified_score = risk_score
        flags = []

        for result in rule_results:
            flags.append(result.rule_name)

            if result.action == "override":
                modified_score = max(modified_score, result.score_delta)
            elif result.action == "boost":
                modified_score = min(100, modified_score + result.score_delta)
            # "flag" action doesn't change score, just annotates

        return float(np.clip(modified_score, 0, 100)), flags

    def get_flags(self, transaction: dict) -> list[str]:
        """Quick method: get flag names for a transaction."""
        results = self.evaluate(transaction)
        return [r.rule_name for r in results]

    # ── Rule Definitions ────────────────────────────────────────

    def _register_rules(self) -> list:
        """Register all AML compliance rules."""
        return [
            self._rule_ctr_threshold,
            self._rule_structuring,
            self._rule_rapid_movement,
            self._rule_round_amount,
            self._rule_new_account_large_tx,
            self._rule_high_risk_jurisdiction,
            self._rule_pep_transaction,
            self._rule_sanctions_hit,
            self._rule_balance_mismatch,
            self._rule_dormant_account,
        ]

    def _rule_ctr_threshold(self, tx: dict) -> RuleResult:
        """CTR: Currency Transaction Report — amounts >= $10K."""
        amount = tx.get("amount", 0)
        triggered = amount >= self.ctr_threshold
        return RuleResult(
            rule_name="CTR_THRESHOLD",
            triggered=triggered,
            action="flag",
            score_delta=0,
            reason=f"Amount ${amount:,.2f} exceeds CTR threshold ${self.ctr_threshold:,.0f}",
        )

    def _rule_structuring(self, tx: dict) -> RuleResult:
        """Structuring: Multiple transactions just below CTR threshold."""
        amount = tx.get("amount", 0)
        triggered = (
            amount >= self.ctr_threshold * 0.7
            and amount < self.ctr_threshold
        )
        return RuleResult(
            rule_name="STRUCTURING_SUSPECT",
            triggered=triggered,
            action="boost",
            score_delta=15.0,
            reason=f"Amount ${amount:,.2f} is {amount/self.ctr_threshold:.0%} of CTR threshold",
        )

    def _rule_rapid_movement(self, tx: dict) -> RuleResult:
        """Rapid movement: Large amount moved within hours of receipt."""
        time_since_last = tx.get("time_since_last_tx") or float("inf")
        amount = tx.get("amount", 0) or 0
        triggered = time_since_last < 3600 and amount > 5000  # Within 1 hour, > $5K
        return RuleResult(
            rule_name="RAPID_MOVEMENT",
            triggered=triggered,
            action="boost",
            score_delta=20.0,
            reason=f"${amount:,.2f} moved within {time_since_last:.0f}s of last transaction",
        )

    def _rule_round_amount(self, tx: dict) -> RuleResult:
        """Suspiciously round amounts (e.g., $5000, $9000)."""
        amount = tx.get("amount", 0)
        triggered = (
            amount >= 1000
            and (amount % 1000 < 0.01 or amount % 500 < 0.01)
        )
        return RuleResult(
            rule_name="ROUND_AMOUNT",
            triggered=triggered,
            action="boost",
            score_delta=5.0,
            reason=f"Round amount: ${amount:,.2f}",
        )

    def _rule_new_account_large_tx(self, tx: dict) -> RuleResult:
        """New account with large transaction."""
        is_first = tx.get("is_first_tx") or False
        amount = tx.get("amount", 0) or 0
        triggered = is_first and amount > 5000
        return RuleResult(
            rule_name="NEW_ACCOUNT_LARGE_TX",
            triggered=triggered,
            action="boost",
            score_delta=25.0,
            reason=f"First transaction on account: ${amount:,.2f}",
        )

    def _rule_high_risk_jurisdiction(self, tx: dict) -> RuleResult:
        """Transaction involving FATF high-risk jurisdiction."""
        geo_risk = tx.get("sender_geo_risk") or 0
        country = tx.get("country_code") or ""
        triggered = geo_risk >= 0.6
        return RuleResult(
            rule_name="HIGH_RISK_JURISDICTION",
            triggered=triggered,
            action="boost",
            score_delta=20.0,
            reason=f"High-risk jurisdiction: {country} (risk={geo_risk:.2f})",
        )

    def _rule_pep_transaction(self, tx: dict) -> RuleResult:
        """Transaction involving Politically Exposed Person."""
        is_pep = tx.get("is_pep", False)
        triggered = bool(is_pep)
        return RuleResult(
            rule_name="PEP_INVOLVED",
            triggered=triggered,
            action="override",
            score_delta=60.0,  # Minimum score 60 for PEP
            reason="Politically Exposed Person involved",
        )

    def _rule_sanctions_hit(self, tx: dict) -> RuleResult:
        """Transaction involving sanctioned entity."""
        is_sanctioned = tx.get("is_sanctioned", False)
        triggered = bool(is_sanctioned)
        return RuleResult(
            rule_name="SANCTIONS_HIT",
            triggered=triggered,
            action="override",
            score_delta=95.0,  # Near-automatic block
            reason="Sanctioned entity detected — immediate review required",
        )

    def _rule_balance_mismatch(self, tx: dict) -> RuleResult:
        """Balance before/after doesn't match amount."""
        mismatch = tx.get("balance_mismatch", 0)
        triggered = mismatch == 1
        return RuleResult(
            rule_name="BALANCE_MISMATCH",
            triggered=triggered,
            action="boost",
            score_delta=10.0,
            reason="Sender balance mismatch detected",
        )

    def _rule_dormant_account(self, tx: dict) -> RuleResult:
        """Previously dormant account suddenly active."""
        time_since = tx.get("time_since_last_tx") or 0
        amount = tx.get("amount", 0) or 0
        triggered = time_since > 86400 * 90 and amount > 1000  # 90 days + >$1K
        return RuleResult(
            rule_name="DORMANT_REACTIVATION",
            triggered=triggered,
            action="boost",
            score_delta=15.0,
            reason=f"Account dormant for {time_since/86400:.0f} days, now transacting ${amount:,.2f}",
        )
