"""
Regulatory Knowledge Base
===========================
FATF recommendations, BSA/AML regulations, and compliance
guidelines for the AI strategy agent.

Provides queryable reference material for regulatory Q&A.
"""

from __future__ import annotations

from typing import Optional


# ── FATF Knowledge Base ─────────────────────────────────────────────

FATF_RECOMMENDATIONS = {
    "cdd": {
        "title": "Customer Due Diligence (FATF Rec. 10)",
        "summary": (
            "Financial institutions should identify and verify the identity of "
            "customers, beneficial owners, and understand the nature of business "
            "relationships. Enhanced due diligence (EDD) is required for higher-risk "
            "categories including PEPs, high-risk countries, and correspondent banking."
        ),
        "key_requirements": [
            "Identify and verify customer identity using reliable documents",
            "Identify beneficial owners and take steps to verify identity",
            "Understand the purpose and intended nature of the business relationship",
            "Conduct ongoing due diligence and transaction monitoring",
            "Apply enhanced measures for high-risk situations",
        ],
    },
    "reporting": {
        "title": "Suspicious Transaction Reporting (FATF Rec. 20)",
        "summary": (
            "If a financial institution suspects that funds are the proceeds of "
            "crime or are related to terrorist financing, it should file a "
            "suspicious transaction report (STR) with the FIU. Tipping off the "
            "customer is prohibited."
        ),
        "key_requirements": [
            "Report suspicious transactions regardless of amount",
            "File reports promptly with the Financial Intelligence Unit (FIU)",
            "Do not tip off the customer about the STR filing",
            "Maintain records of all STRs filed",
            "Include all relevant transaction details and suspicious indicators",
        ],
    },
    "record_keeping": {
        "title": "Record Keeping (FATF Rec. 11)",
        "summary": (
            "Financial institutions should maintain transaction records for at "
            "least 5 years. CDD records should be kept for 5 years after the "
            "end of the business relationship."
        ),
        "key_requirements": [
            "Keep transaction records for at least 5 years",
            "Maintain CDD records for 5 years after relationship ends",
            "Records must be sufficient to reconstruct individual transactions",
            "Records must be available to domestic competent authorities",
        ],
    },
    "pep": {
        "title": "Politically Exposed Persons (FATF Rec. 12)",
        "summary": (
            "Financial institutions should implement risk management systems to "
            "determine whether a customer or beneficial owner is a PEP. Enhanced "
            "due diligence is required including senior management approval, "
            "establishing source of wealth, and enhanced ongoing monitoring."
        ),
        "key_requirements": [
            "Implement systems to identify PEPs",
            "Obtain senior management approval for PEP relationships",
            "Establish source of wealth and source of funds",
            "Conduct enhanced ongoing monitoring",
            "Apply to domestic and foreign PEPs based on risk",
        ],
    },
    "wire_transfers": {
        "title": "Wire Transfers (FATF Rec. 16)",
        "summary": (
            "Countries should ensure that financial institutions include "
            "originator and beneficiary information in wire transfers. "
            "This is known as the 'travel rule' for virtual assets."
        ),
        "key_requirements": [
            "Include originator name, account number, and address",
            "Include beneficiary name and account number",
            "Intermediary institutions must retain transfer information",
            "Screening against sanctions lists before processing",
        ],
    },
    "rba": {
        "title": "Risk-Based Approach (FATF Rec. 1)",
        "summary": (
            "Countries and financial institutions should identify, assess, and "
            "understand their ML/TF risks and apply a risk-based approach. "
            "Higher-risk areas require enhanced measures, while lower-risk "
            "areas may allow simplified measures."
        ),
        "key_requirements": [
            "Conduct national and institutional risk assessments",
            "Apply proportionate AML/CFT measures based on risk",
            "Allocate resources based on risk priorities",
            "Document risk assessment methodology and findings",
        ],
    },
}


BSA_AML_RULES = {
    "ctr": {
        "title": "Currency Transaction Report (31 CFR 1010.311)",
        "threshold": 10000,
        "summary": (
            "Financial institutions must file a CTR for each deposit, withdrawal, "
            "exchange, or transfer of more than $10,000 in currency. Multiple "
            "transactions by or on behalf of any person that aggregate to more than "
            "$10,000 in a single day must also be reported."
        ),
    },
    "sar": {
        "title": "Suspicious Activity Report (31 CFR 1020.320)",
        "threshold": 5000,
        "summary": (
            "Financial institutions must file SARs for suspicious transactions "
            "that aggregate $5,000 or more involving potential money laundering, "
            "BSA violations, terrorist financing, or other illegal activity. "
            "SARs must be filed within 30 calendar days of initial detection."
        ),
    },
    "structuring": {
        "title": "Anti-Structuring (31 USC 5324)",
        "summary": (
            "It is illegal to structure transactions to evade CTR requirements. "
            "This includes breaking up a large transaction into smaller ones, "
            "conducting transactions at multiple branches, or using multiple "
            "accounts to stay below the $10,000 threshold."
        ),
    },
}


# ── Knowledge Base Query Engine ─────────────────────────────────────

class RegulatoryKB:
    """
    Queryable knowledge base for AML regulations.

    Searches FATF recommendations and BSA/AML rules
    based on keyword matching and topic classification.
    """

    def __init__(self):
        self.fatf = FATF_RECOMMENDATIONS
        self.bsa = BSA_AML_RULES

    def query(self, question: str, jurisdiction: str = "international") -> dict:
        """
        Answer a regulatory question.

        Args:
            question: Natural language question.
            jurisdiction: 'international' (FATF) or 'us' (BSA/AML).

        Returns:
            Dict with 'answer', 'source', and 'references'.
        """
        question_lower = question.lower()
        matches = []

        # Search FATF recommendations
        for key, rec in self.fatf.items():
            relevance = self._compute_relevance(question_lower, key, rec)
            if relevance > 0:
                matches.append((relevance, "FATF", key, rec))

        # Search BSA/AML rules
        for key, rule in self.bsa.items():
            relevance = self._compute_relevance(question_lower, key, rule)
            if relevance > 0:
                matches.append((relevance, "BSA/AML", key, rule))

        if not matches:
            return {
                "answer": "No specific regulation found for this query. Please consult your compliance officer.",
                "source": "N/A",
                "references": [],
            }

        # Sort by relevance
        matches.sort(key=lambda x: x[0], reverse=True)
        best = matches[0]

        _, source, key, content = best
        answer_parts = [content["title"], "", content["summary"]]

        if "key_requirements" in content:
            answer_parts.append("\nKey Requirements:")
            for req in content["key_requirements"]:
                answer_parts.append(f"  • {req}")

        if "threshold" in content:
            answer_parts.append(f"\nReporting Threshold: ${content['threshold']:,}")

        references = [f"{source}: {m[3]['title']}" for m in matches[:3]]

        return {
            "answer": "\n".join(answer_parts),
            "source": source,
            "topic": key,
            "references": references,
        }

    def list_topics(self) -> list[str]:
        """List all available regulatory topics."""
        topics = []
        for key, rec in self.fatf.items():
            topics.append(f"FATF — {rec['title']}")
        for key, rule in self.bsa.items():
            topics.append(f"BSA/AML — {rule['title']}")
        return topics

    def get_ctr_threshold(self) -> float:
        """Get the current CTR reporting threshold."""
        return self.bsa["ctr"]["threshold"]

    def get_sar_threshold(self) -> float:
        """Get the current SAR reporting threshold."""
        return self.bsa["sar"]["threshold"]

    def _compute_relevance(self, query: str, key: str, content: dict) -> float:
        """Compute relevance score for a regulation against a query."""
        score = 0
        title = content.get("title", "").lower()
        summary = content.get("summary", "").lower()

        # Keywords that map to topics
        keyword_map = {
            "cdd": ["due diligence", "kyc", "know your customer", "verify", "identification"],
            "reporting": ["str", "suspicious", "report", "filing"],
            "record_keeping": ["record", "retention", "archive", "keep"],
            "pep": ["pep", "politically exposed", "politician", "government official"],
            "wire_transfers": ["wire", "transfer", "travel rule", "originator"],
            "rba": ["risk-based", "risk approach", "assessment"],
            "ctr": ["ctr", "currency transaction", "10000", "10,000", "cash report"],
            "sar": ["sar", "suspicious activity", "filing", "fincen"],
            "structuring": ["structuring", "smurfing", "break up", "split"],
        }

        # Direct key match
        if key in query:
            score += 3

        # Keyword matching
        for mapped_key, keywords in keyword_map.items():
            if mapped_key == key:
                for kw in keywords:
                    if kw in query:
                        score += 2

        # Title word overlap
        query_words = set(query.split())
        title_words = set(title.split())
        overlap = len(query_words & title_words)
        score += overlap * 0.5

        return score
