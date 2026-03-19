"""
Risk Score Calibration Engine
===============================
Transforms raw ensemble probabilities into calibrated
risk scores (0–100) with configurable alert thresholds.

Score bands:
    0–25:  LOW risk
    25–50: MEDIUM risk
    50–75: HIGH risk
    75–100: CRITICAL risk
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from rich.console import Console

console = Console()


@dataclass
class RiskThresholds:
    """Alert threshold configuration."""
    low_max: float = 25.0
    medium_max: float = 50.0
    high_max: float = 75.0
    # Anything above high_max is CRITICAL

    alert_threshold: float = 50.0     # Score above this triggers an alert
    auto_block_threshold: float = 85.0  # Score above this auto-blocks transaction
    sar_threshold: float = 75.0        # Score above this queues for SAR review


@dataclass
class RiskAssessment:
    """Result of a risk scoring evaluation."""
    transaction_id: str
    risk_score: float           # 0–100
    risk_tier: str              # LOW, MEDIUM, HIGH, CRITICAL
    should_alert: bool
    should_block: bool
    should_sar_review: bool
    model_contributions: dict = field(default_factory=dict)
    rule_flags: list[str] = field(default_factory=list)
    explanation: str = ""


class RiskEngine:
    """
    Calibrates raw model probabilities into actionable risk scores.

    Pipeline:
        raw_proba (0–1) → isotonic calibration → scale to 0–100
        → apply rule overrides → determine risk tier → generate assessment
    """

    def __init__(
        self,
        thresholds: Optional[RiskThresholds] = None,
        calibration_method: str = "isotonic",
    ):
        self.thresholds = thresholds or RiskThresholds()
        self.calibration_method = calibration_method
        self.calibrator = None
        self.is_calibrated = False

    def calibrate(
        self,
        raw_scores: np.ndarray,
        y_true: np.ndarray,
    ):
        """
        Fit calibration model to map raw scores to true probabilities.

        Uses isotonic regression for monotonic probability calibration.
        """
        if self.calibration_method == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            self.calibrator = IsotonicRegression(out_of_bounds="clip")
            self.calibrator.fit(raw_scores, y_true)
        elif self.calibration_method == "platt":
            from sklearn.linear_model import LogisticRegression
            self.calibrator = LogisticRegression()
            self.calibrator.fit(raw_scores.reshape(-1, 1), y_true)

        self.is_calibrated = True
        console.print(f"  ✓ Calibration fitted ({self.calibration_method})")

    def score(
        self,
        raw_proba: float | np.ndarray,
        model_contributions: Optional[dict] = None,
        rule_flags: Optional[list[str]] = None,
    ) -> float | np.ndarray:
        """
        Convert raw probability to calibrated risk score (0–100).

        Args:
            raw_proba: Raw fraud probability (0–1).
            model_contributions: Per-model scores for explainability.
            rule_flags: Rule-based flags to boost score.

        Returns:
            Risk score 0–100.
        """
        if self.is_calibrated and self.calibrator is not None:
            if isinstance(raw_proba, np.ndarray):
                calibrated = self.calibrator.predict(raw_proba)
            else:
                calibrated = self.calibrator.predict(np.array([raw_proba]))[0]
        else:
            calibrated = raw_proba

        # Scale to 0-100 with sigmoid-like mapping
        # Emphasizes differences in the mid-range
        risk_score = self._scale_to_100(calibrated)

        # Apply rule-based boosts
        if rule_flags:
            boost = len(rule_flags) * 5.0  # +5 per rule flag
            risk_score = np.clip(risk_score + boost, 0, 100)

        return risk_score

    def assess(
        self,
        transaction_id: str,
        raw_proba: float,
        model_contributions: Optional[dict] = None,
        rule_flags: Optional[list[str]] = None,
    ) -> RiskAssessment:
        """
        Generate a full risk assessment for a transaction.

        Returns:
            RiskAssessment with score, tier, and action recommendations.
        """
        risk_score = float(self.score(raw_proba, model_contributions, rule_flags))
        risk_tier = self._get_tier(risk_score)

        return RiskAssessment(
            transaction_id=transaction_id,
            risk_score=round(risk_score, 2),
            risk_tier=risk_tier,
            should_alert=risk_score >= self.thresholds.alert_threshold,
            should_block=risk_score >= self.thresholds.auto_block_threshold,
            should_sar_review=risk_score >= self.thresholds.sar_threshold,
            model_contributions=model_contributions or {},
            rule_flags=rule_flags or [],
            explanation=self._generate_explanation(risk_score, risk_tier, model_contributions, rule_flags),
        )

    def batch_assess(
        self,
        transaction_ids: list[str],
        raw_probas: np.ndarray,
        model_contributions_list: Optional[list[dict]] = None,
        rule_flags_list: Optional[list[list[str]]] = None,
    ) -> list[RiskAssessment]:
        """Assess a batch of transactions."""
        results = []
        for i, (tid, proba) in enumerate(zip(transaction_ids, raw_probas)):
            mc = model_contributions_list[i] if model_contributions_list else None
            rf = rule_flags_list[i] if rule_flags_list else None
            results.append(self.assess(tid, float(proba), mc, rf))
        return results

    def get_alert_stats(self, assessments: list[RiskAssessment]) -> dict:
        """Compute alert statistics from a batch of assessments."""
        total = len(assessments)
        alerts = sum(1 for a in assessments if a.should_alert)
        blocks = sum(1 for a in assessments if a.should_block)
        sars = sum(1 for a in assessments if a.should_sar_review)

        tiers = {}
        for a in assessments:
            tiers[a.risk_tier] = tiers.get(a.risk_tier, 0) + 1

        stats = {
            "total": total,
            "alerts": alerts,
            "alert_rate": alerts / max(total, 1),
            "blocks": blocks,
            "sar_reviews": sars,
            "tier_distribution": tiers,
            "avg_risk_score": np.mean([a.risk_score for a in assessments]),
        }

        console.print(f"\n[bold]📊 Alert Statistics[/]")
        console.print(f"  Total:       {total:,}")
        console.print(f"  Alerts:      {alerts:,} ({stats['alert_rate']:.2%})")
        console.print(f"  Auto-blocks: {blocks:,}")
        console.print(f"  SAR reviews: {sars:,}")
        console.print(f"  Avg score:   {stats['avg_risk_score']:.1f}")
        for tier, count in sorted(tiers.items()):
            console.print(f"  {tier:10s}   {count:,} ({count/total:.1%})")

        return stats

    # ── Private ────────────────────────────────────────────────

    def _scale_to_100(self, p: float | np.ndarray) -> float | np.ndarray:
        """Scale probability to 0-100 risk score."""
        # Nonlinear scaling: emphasizes the tails
        # sigmoid(logit(p) * stretch) * 100
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.clip(p * 100, 0, 100)

    def _get_tier(self, score: float) -> str:
        if score < self.thresholds.low_max:
            return "LOW"
        elif score < self.thresholds.medium_max:
            return "MEDIUM"
        elif score < self.thresholds.high_max:
            return "HIGH"
        else:
            return "CRITICAL"

    def _generate_explanation(
        self,
        score: float,
        tier: str,
        model_contributions: Optional[dict],
        rule_flags: Optional[list[str]],
    ) -> str:
        parts = [f"Risk score: {score:.1f}/100 ({tier})"]
        if model_contributions:
            top_model = max(model_contributions, key=model_contributions.get)
            parts.append(f"Primary signal: {top_model} ({model_contributions[top_model]:.2f})")
        if rule_flags:
            parts.append(f"Rule flags: {', '.join(rule_flags)}")
        return " | ".join(parts)
