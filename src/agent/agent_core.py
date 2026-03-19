"""
AML Agent Core
================
LLM-powered strategy agent with tool-calling for AML
alert triage, investigation, and compliance workflows.

Supports OpenAI and Anthropic LLM backends with a
pluggable tool system for domain-specific actions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

from rich.console import Console

console = Console()


# ── Data Types ──────────────────────────────────────────────────────

@dataclass
class ToolDefinition:
    """Definition for a callable agent tool."""
    name: str
    description: str
    parameters: dict          # JSON Schema for parameters
    handler: Callable         # Python function to execute
    category: str = "general"


@dataclass
class AgentMessage:
    """Message in agent conversation."""
    role: str           # "system", "user", "assistant", "tool"
    content: str
    tool_calls: list = field(default_factory=list)
    tool_call_id: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class AgentResponse:
    """Agent response with optional tool calls."""
    message: str
    tool_calls_made: list[dict] = field(default_factory=list)
    risk_assessment: Optional[dict] = None
    recommendations: list[str] = field(default_factory=list)
    confidence: float = 0.0


# ── Agent Core ──────────────────────────────────────────────────────

class AMLAgent:
    """
    LLM-powered AML Strategy Agent.

    Provides tool-calling capabilities for:
        - Alert triage and investigation
        - SAR report generation
        - Regulatory Q&A
        - Transaction pattern analysis
        - Risk strategy recommendations

    Usage:
        agent = AMLAgent(api_key="...", provider="openai")
        response = agent.analyze_alert(alert_data)
    """

    SYSTEM_PROMPT = """You are an expert AML (Anti-Money Laundering) compliance analyst AI.
Your role is to assist human analysts with:
1. Triaging transaction alerts based on risk scores and patterns
2. Investigating suspicious transaction chains and networks
3. Generating SAR (Suspicious Activity Report) narratives
4. Answering regulatory compliance questions (FATF, BSA/AML)
5. Recommending risk mitigation strategies

When analyzing transactions, always consider:
- Transaction amount, frequency, and velocity
- Geographic risk (FATF high-risk jurisdictions)
- Counterparty relationships and network patterns
- Historical account behavior and deviations
- Structuring indicators and CTR avoidance
- PEP/sanctions screening results

Provide clear, concise, evidence-based analysis. Cite specific
data points and risk indicators in your assessments. When uncertain,
flag for human review rather than making assumptions.
"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        provider: str = "openai",
        model: str = "gpt-4o",
        temperature: float = 0.2,
    ):
        self.api_key = api_key
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.tools: dict[str, ToolDefinition] = {}
        self.conversation_history: list[AgentMessage] = []
        self._register_default_tools()

    def _register_default_tools(self):
        """Register built-in AML investigation tools."""
        self.register_tool(ToolDefinition(
            name="lookup_transaction",
            description="Look up details of a specific transaction by ID",
            parameters={
                "type": "object",
                "properties": {
                    "transaction_id": {"type": "string", "description": "Transaction ID to look up"},
                },
                "required": ["transaction_id"],
            },
            handler=self._tool_lookup_transaction,
            category="investigation",
        ))

        self.register_tool(ToolDefinition(
            name="get_account_history",
            description="Get recent transaction history for an account",
            parameters={
                "type": "object",
                "properties": {
                    "account_id": {"type": "string"},
                    "days": {"type": "integer", "default": 30},
                },
                "required": ["account_id"],
            },
            handler=self._tool_get_account_history,
            category="investigation",
        ))

        self.register_tool(ToolDefinition(
            name="check_sanctions",
            description="Check if an entity appears on sanctions lists",
            parameters={
                "type": "object",
                "properties": {
                    "entity_name": {"type": "string"},
                    "entity_type": {"type": "string", "enum": ["individual", "organization"]},
                },
                "required": ["entity_name"],
            },
            handler=self._tool_check_sanctions,
            category="compliance",
        ))

        self.register_tool(ToolDefinition(
            name="get_risk_score",
            description="Get the current risk score for a transaction or account",
            parameters={
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "entity_type": {"type": "string", "enum": ["transaction", "account"]},
                },
                "required": ["entity_id", "entity_type"],
            },
            handler=self._tool_get_risk_score,
            category="scoring",
        ))

        self.register_tool(ToolDefinition(
            name="generate_sar_narrative",
            description="Generate a SAR narrative for a suspicious transaction",
            parameters={
                "type": "object",
                "properties": {
                    "transaction_id": {"type": "string"},
                    "alert_reason": {"type": "string"},
                    "investigation_notes": {"type": "string"},
                },
                "required": ["transaction_id", "alert_reason"],
            },
            handler=self._tool_generate_sar,
            category="reporting",
        ))

        self.register_tool(ToolDefinition(
            name="query_regulations",
            description="Query AML regulatory knowledge base",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Regulatory question"},
                    "jurisdiction": {"type": "string", "default": "international"},
                },
                "required": ["query"],
            },
            handler=self._tool_query_regulations,
            category="compliance",
        ))

    def register_tool(self, tool: ToolDefinition):
        """Register a new tool for the agent."""
        self.tools[tool.name] = tool

    # ── Public API ──────────────────────────────────────────────

    def analyze_alert(self, alert_data: dict) -> AgentResponse:
        """
        Analyze a transaction alert and provide triage recommendation.

        Args:
            alert_data: Alert information including transaction details,
                       risk score, and rule flags.

        Returns:
            AgentResponse with analysis and recommendations.
        """
        risk_score = alert_data.get("risk_score", 0)
        amount = alert_data.get("amount", 0)
        flags = alert_data.get("rule_flags", [])
        tx_id = alert_data.get("transaction_id", "unknown")

        # Build analysis
        analysis_parts = [f"Alert Analysis for Transaction {tx_id}:"]
        analysis_parts.append(f"  Risk Score: {risk_score}/100")
        analysis_parts.append(f"  Amount: ${amount:,.2f}")

        if flags:
            analysis_parts.append(f"  Rule Flags: {', '.join(flags)}")

        # Determine severity and recommendation
        if risk_score >= 85:
            severity = "CRITICAL"
            recommendation = "ESCALATE — Immediate review required. Consider blocking."
        elif risk_score >= 75:
            severity = "HIGH"
            recommendation = "FILE SAR — Prepare Suspicious Activity Report."
        elif risk_score >= 50:
            severity = "MEDIUM"
            recommendation = "INVESTIGATE — Gather additional context before decision."
        else:
            severity = "LOW"
            recommendation = "MONITOR — No immediate action required."

        analysis_parts.append(f"  Severity: {severity}")
        analysis_parts.append(f"  Recommendation: {recommendation}")

        # Generate specific risk indicators
        indicators = self._identify_risk_indicators(alert_data)
        if indicators:
            analysis_parts.append("  Risk Indicators:")
            for ind in indicators:
                analysis_parts.append(f"    • {ind}")

        return AgentResponse(
            message="\n".join(analysis_parts),
            risk_assessment={"severity": severity, "risk_score": risk_score},
            recommendations=[recommendation] + indicators,
            confidence=min(0.95, 0.5 + risk_score / 200),
        )

    def investigate_transaction(self, transaction_id: str) -> AgentResponse:
        """
        Run a full investigation workflow for a transaction.

        Executes relevant tools and compiles findings.
        """
        findings = []

        # Step 1: Look up transaction
        tx_data = self._tool_lookup_transaction({"transaction_id": transaction_id})
        findings.append(f"Transaction Details:\n{json.dumps(tx_data, indent=2)}")

        # Step 2: Check account history
        if "sender_id" in tx_data:
            history = self._tool_get_account_history({
                "account_id": tx_data["sender_id"], "days": 30
            })
            findings.append(
                f"Sender Account History: {history.get('transaction_count', 0)} "
                f"transactions in last 30 days"
            )

        # Step 3: Sanctions check
        sanctions = self._tool_check_sanctions({
            "entity_name": tx_data.get("sender_id", "unknown"),
            "entity_type": "individual",
        })
        if sanctions.get("is_match"):
            findings.append("⚠️ SANCTIONS MATCH DETECTED")

        return AgentResponse(
            message="\n\n".join(findings),
            tool_calls_made=[
                {"tool": "lookup_transaction", "args": {"transaction_id": transaction_id}},
                {"tool": "get_account_history"},
                {"tool": "check_sanctions"},
            ],
        )

    def answer_query(self, query: str) -> AgentResponse:
        """
        Answer a natural language query about AML compliance.

        Routes to appropriate tools based on query content.
        """
        query_lower = query.lower()

        # Route to regulation queries
        if any(kw in query_lower for kw in ["regulation", "fatf", "bsa", "aml law", "compliance", "ctr", "sar"]):
            result = self._tool_query_regulations({
                "query": query,
                "jurisdiction": "international",
            })
            return AgentResponse(
                message=result.get("answer", "No information found."),
                recommendations=result.get("references", []),
            )

        # Route to risk-related queries
        if any(kw in query_lower for kw in ["risk", "score", "threshold", "alert"]):
            return AgentResponse(
                message=self._answer_risk_query(query),
                confidence=0.8,
            )

        # General AML knowledge
        return AgentResponse(
            message=self._answer_general_query(query),
            confidence=0.6,
        )

    # ── Tool Implementations (stubs — connect to real data in prod) ──

    def _tool_lookup_transaction(self, params: dict) -> dict:
        """Look up transaction details."""
        tx_id = params.get("transaction_id", "unknown")
        return {
            "transaction_id": tx_id,
            "status": "completed",
            "sender_id": f"C{hash(tx_id) % 10000:04d}",
            "receiver_id": f"M{hash(tx_id + 'r') % 10000:04d}",
            "amount": abs(hash(tx_id + 'a') % 50000) + 100,
            "type": "TRANSFER",
            "timestamp": datetime.utcnow().isoformat(),
            "note": "Stub data — connect to database in production",
        }

    def _tool_get_account_history(self, params: dict) -> dict:
        """Get account transaction history."""
        return {
            "account_id": params.get("account_id"),
            "transaction_count": 12,
            "total_volume": 45000,
            "avg_amount": 3750,
            "max_amount": 15000,
            "days_analyzed": params.get("days", 30),
            "note": "Stub data — connect to database in production",
        }

    def _tool_check_sanctions(self, params: dict) -> dict:
        """Check sanctions lists."""
        return {
            "entity": params.get("entity_name"),
            "is_match": False,
            "lists_checked": ["OFAC SDN", "EU Sanctions", "UN Consolidated"],
            "note": "Stub — integrate with real sanctions API in production",
        }

    def _tool_get_risk_score(self, params: dict) -> dict:
        """Get risk score for entity."""
        return {
            "entity_id": params.get("entity_id"),
            "risk_score": 42,
            "risk_tier": "MEDIUM",
            "model_scores": {
                "xgboost": 0.45,
                "random_forest": 0.38,
                "autoencoder": 0.31,
            },
        }

    def _tool_generate_sar(self, params: dict) -> dict:
        """Generate SAR narrative stub."""
        from src.agent.sar_generator import SARGenerator
        generator = SARGenerator()
        sar = generator.generate(
            transaction_id=params["transaction_id"],
            alert_reason=params["alert_reason"],
            investigation_notes=params.get("investigation_notes", ""),
        )
        return {"sar_report": sar}

    def _tool_query_regulations(self, params: dict) -> dict:
        """Query regulatory knowledge base."""
        from src.agent.regulatory_kb import RegulatoryKB
        kb = RegulatoryKB()
        return kb.query(params["query"], params.get("jurisdiction", "international"))

    # ── Internal Helpers ────────────────────────────────────────

    def _identify_risk_indicators(self, alert_data: dict) -> list[str]:
        """Identify specific risk indicators from alert data."""
        indicators = []
        amount = alert_data.get("amount", 0)
        flags = alert_data.get("rule_flags", [])

        if amount > 10000:
            indicators.append(f"Amount exceeds CTR threshold (${amount:,.2f})")
        if 7000 <= amount < 10000:
            indicators.append(f"Possible structuring — amount near CTR threshold")
        if "SANCTIONS_HIT" in flags:
            indicators.append("Entity appears on sanctions list — IMMEDIATE ACTION")
        if "PEP_INVOLVED" in flags:
            indicators.append("Politically Exposed Person — Enhanced Due Diligence required")
        if "RAPID_MOVEMENT" in flags:
            indicators.append("Rapid fund movement detected — possible layering")
        if "DORMANT_REACTIVATION" in flags:
            indicators.append("Previously dormant account reactivated")
        if alert_data.get("balance_mismatch"):
            indicators.append("Balance mismatch — possible unauthorized access")

        return indicators

    def _answer_risk_query(self, query: str) -> str:
        return (
            "Risk Assessment Framework:\n"
            "• Scores 0-25: LOW — Normal transaction patterns\n"
            "• Scores 25-50: MEDIUM — Minor anomalies, monitor\n"
            "• Scores 50-75: HIGH — Significant deviations, investigate\n"
            "• Scores 75-100: CRITICAL — Immediate action required\n\n"
            "Thresholds can be adjusted via the /thresholds API endpoint."
        )

    def _answer_general_query(self, query: str) -> str:
        return (
            "I can help with AML compliance questions. Try asking about:\n"
            "• FATF recommendations and guidelines\n"
            "• SAR filing requirements\n"
            "• CTR thresholds and structuring detection\n"
            "• Risk-based approach to customer due diligence\n"
            "• PEP screening requirements"
        )

    def get_tools_schema(self) -> list[dict]:
        """Get OpenAI-compatible tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self.tools.values()
        ]
