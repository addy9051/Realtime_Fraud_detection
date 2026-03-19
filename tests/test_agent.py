"""Tests for the AI strategy agent layer (Phase 5)."""

import pytest

from src.agent.agent_core import AMLAgent, AgentResponse
from src.agent.sar_generator import SARGenerator, SARReport
from src.agent.regulatory_kb import RegulatoryKB
from src.agent.hitl_workflow import (
    HITLWorkflow, AlertStatus, AlertPriority, AlertCase,
)


# ── Agent Core Tests ────────────────────────────────────────────────

class TestAMLAgent:
    def setup_method(self):
        self.agent = AMLAgent()

    def test_agent_has_tools(self):
        assert len(self.agent.tools) >= 5
        assert "lookup_transaction" in self.agent.tools
        assert "generate_sar_narrative" in self.agent.tools

    def test_tools_schema(self):
        schema = self.agent.get_tools_schema()
        assert isinstance(schema, list)
        assert len(schema) >= 5
        assert schema[0]["type"] == "function"
        assert "name" in schema[0]["function"]

    def test_analyze_alert_critical(self):
        response = self.agent.analyze_alert({
            "transaction_id": "tx_001",
            "risk_score": 90,
            "amount": 25000,
            "rule_flags": ["SANCTIONS_HIT"],
        })
        assert isinstance(response, AgentResponse)
        assert "CRITICAL" in response.risk_assessment["severity"]
        assert response.confidence > 0.7

    def test_analyze_alert_low(self):
        response = self.agent.analyze_alert({
            "transaction_id": "tx_002",
            "risk_score": 15,
            "amount": 500,
        })
        assert response.risk_assessment["severity"] == "LOW"

    def test_investigate_transaction(self):
        response = self.agent.investigate_transaction("tx_test_001")
        assert isinstance(response, AgentResponse)
        assert len(response.tool_calls_made) == 3

    def test_answer_regulatory_query(self):
        response = self.agent.answer_query("What is the CTR threshold?")
        assert isinstance(response, AgentResponse)
        assert len(response.message) > 0

    def test_answer_risk_query(self):
        response = self.agent.answer_query("How do risk scores work?")
        assert "0-25" in response.message or "LOW" in response.message

    def test_answer_general_query(self):
        response = self.agent.answer_query("Tell me about your features")
        assert isinstance(response.message, str)


# ── SAR Generator Tests ─────────────────────────────────────────────

class TestSARGenerator:
    def setup_method(self):
        self.generator = SARGenerator()

    def test_generate_basic(self):
        sar = self.generator.generate(
            transaction_id="tx_001",
            alert_reason="Suspected structuring activity",
        )
        assert isinstance(sar, SARReport)
        assert sar.transaction_id == "tx_001"
        assert sar.status == "DRAFT"
        assert "SAR-" in sar.sar_id
        assert len(sar.narrative) > 50

    def test_generate_with_transaction_data(self):
        sar = self.generator.generate(
            transaction_id="tx_002",
            alert_reason="Large cash transaction — money laundering",
            transaction_data={
                "amount": 50000,
                "sender_id": "C0001",
                "receiver_id": "M0001",
                "type": "CASH_OUT",
            },
            risk_assessment={"risk_score": 85, "rule_flags": ["CTR_THRESHOLD"]},
        )
        assert sar.amount_involved == 50000
        assert "Money Laundering" in sar.suspicious_activity_type

    def test_classify_structuring(self):
        sar = self.generator.generate("tx_s", "Structuring detected")
        assert any("Structuring" in t for t in sar.suspicious_activity_type)

    def test_classify_sanctions(self):
        sar = self.generator.generate("tx_s", "Sanctions match found")
        assert any("Sanctions" in t for t in sar.suspicious_activity_type)

    def test_format_for_filing(self):
        sar = self.generator.generate("tx_f", "Test filing")
        formatted = self.generator.format_for_filing(sar)
        assert "SUSPICIOUS ACTIVITY REPORT" in formatted
        assert "NARRATIVE" in formatted
        assert "RECOMMENDATION" in formatted

    def test_batch_generate(self):
        alerts = [
            {"transaction_id": f"tx_{i}", "alert_reason": "Test", "amount": 1000 * i}
            for i in range(3)
        ]
        sars = self.generator.generate_batch(alerts)
        assert len(sars) == 3


# ── Regulatory KB Tests ─────────────────────────────────────────────

class TestRegulatoryKB:
    def setup_method(self):
        self.kb = RegulatoryKB()

    def test_query_ctr(self):
        result = self.kb.query("CTR currency transaction report threshold")
        assert "answer" in result
        assert "10,000" in result["answer"] or "10000" in result["answer"] or "$10" in result["answer"]

    def test_query_sar(self):
        result = self.kb.query("When do I need to file a SAR?")
        assert "answer" in result
        assert "suspicious" in result["answer"].lower()

    def test_query_pep(self):
        result = self.kb.query("PEP screening requirements")
        assert "answer" in result
        assert "pep" in result["answer"].lower() or "politically" in result["answer"].lower()

    def test_query_unknown(self):
        result = self.kb.query("xyzzy gibberish unrelated query")
        assert "answer" in result

    def test_list_topics(self):
        topics = self.kb.list_topics()
        assert len(topics) >= 8
        assert any("FATF" in t for t in topics)

    def test_thresholds(self):
        assert self.kb.get_ctr_threshold() == 10000
        assert self.kb.get_sar_threshold() == 5000


# ── HITL Workflow Tests ─────────────────────────────────────────────

class TestHITLWorkflow:
    def setup_method(self):
        self.workflow = HITLWorkflow()

    def test_create_case(self):
        case = self.workflow.create_case(
            transaction_id="tx_001",
            risk_score=80,
            rule_flags=["CTR_THRESHOLD"],
        )
        assert isinstance(case, AlertCase)
        assert case.priority == AlertPriority.CRITICAL
        assert case.status == AlertStatus.PENDING
        assert len(case.audit_trail) == 1

    def test_priority_assignment(self):
        low = self.workflow.create_case("t1", 10)
        assert low.priority == AlertPriority.LOW
        med = self.workflow.create_case("t2", 35)
        assert med.priority == AlertPriority.MEDIUM
        high = self.workflow.create_case("t3", 60)
        assert high.priority == AlertPriority.HIGH
        crit = self.workflow.create_case("t4", 90)
        assert crit.priority == AlertPriority.CRITICAL

    def test_assign_case(self):
        case = self.workflow.create_case("tx_a", 50)
        assigned = self.workflow.assign_case(case.case_id, "analyst_01")
        assert assigned.status == AlertStatus.ASSIGNED
        assert assigned.assigned_to == "analyst_01"
        assert len(assigned.audit_trail) == 2

    def test_escalate(self):
        case = self.workflow.create_case("tx_e", 60)
        escalated = self.workflow.escalate(case.case_id, "analyst_01", "Complex pattern")
        assert escalated.status == AlertStatus.ESCALATED
        assert escalated.priority == AlertPriority.CRITICAL

    def test_dismiss(self):
        case = self.workflow.create_case("tx_d", 20)
        dismissed = self.workflow.dismiss(case.case_id, "analyst_02", "False positive")
        assert dismissed.status == AlertStatus.DISMISSED

    def test_file_sar(self):
        case = self.workflow.create_case("tx_s", 85)
        filed = self.workflow.file_sar(case.case_id, "analyst_01", "SAR-001")
        assert filed.status == AlertStatus.SAR_FILED
        assert filed.sar_id == "SAR-001"

    def test_get_pending(self):
        self.workflow.create_case("t1", 80)
        self.workflow.create_case("t2", 30)
        self.workflow.create_case("t3", 90)
        pending = self.workflow.get_pending_cases()
        assert len(pending) == 3
        assert pending[0].risk_score >= pending[1].risk_score  # Sorted desc

    def test_get_pending_by_priority(self):
        self.workflow.create_case("t1", 80)
        self.workflow.create_case("t2", 30)
        critical = self.workflow.get_pending_cases(AlertPriority.CRITICAL)
        assert all(c.priority == AlertPriority.CRITICAL for c in critical)

    def test_analyst_workload(self):
        c1 = self.workflow.create_case("t1", 50)
        c2 = self.workflow.create_case("t2", 60)
        self.workflow.assign_case(c1.case_id, "analyst_01")
        self.workflow.assign_case(c2.case_id, "analyst_01")
        workload = self.workflow.get_analyst_workload("analyst_01")
        assert len(workload) == 2

    def test_stats(self):
        self.workflow.create_case("t1", 80)
        self.workflow.create_case("t2", 30)
        stats = self.workflow.get_stats()
        assert stats["total_cases"] == 2

    def test_audit_trail(self):
        case = self.workflow.create_case("tx_audit", 70)
        self.workflow.assign_case(case.case_id, "analyst_01")
        self.workflow.update_status(
            case.case_id, AlertStatus.INVESTIGATING, "analyst_01", "Reviewing patterns"
        )
        self.workflow.escalate(case.case_id, "analyst_01", "Needs senior review")
        case = self.workflow.cases[case.case_id]
        assert len(case.audit_trail) == 4
        assert case.audit_trail[-1].action == "ESCALATED"
