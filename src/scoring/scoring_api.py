"""
FastAPI Scoring API
====================
Real-time transaction risk scoring endpoint with
production-grade security: API key auth, rate limiting,
CORS, and Prometheus metrics.

Usage:
    uvicorn src.scoring.scoring_api:app --reload --port 8000
"""

from __future__ import annotations

import os
import time
import secrets
from collections import defaultdict
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field


# ── Security Configuration ──────────────────────────────────────────

API_KEY = os.getenv("AML_API_KEY", "")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))


# ── Rate Limiter ────────────────────────────────────────────────────

class RateLimiter:
    """Simple in-memory rate limiter by client IP."""

    def __init__(self, requests_per_minute: int = 120):
        self.rpm = requests_per_minute
        self._buckets: dict[str, list[float]] = defaultdict(list)

    def check(self, client_ip: str) -> bool:
        now = time.time()
        window = now - 60
        self._buckets[client_ip] = [
            t for t in self._buckets[client_ip] if t > window
        ]
        if len(self._buckets[client_ip]) >= self.rpm:
            return False
        self._buckets[client_ip].append(now)
        return True

_rate_limiter = RateLimiter(RATE_LIMIT_PER_MINUTE)


# ── API Key Auth ────────────────────────────────────────────────────

async def verify_api_key(request: Request):
    """
    Verify API key from X-API-Key header.
    Skips auth for /health and /docs endpoints.
    Skips auth when AML_API_KEY is not set (dev mode).
    """
    if request.url.path in ("/health", "/docs", "/openapi.json", "/metrics"):
        return

    if not API_KEY:
        return  # No API key set — dev mode

    key = request.headers.get("X-API-Key", "")
    if not secrets.compare_digest(key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


async def rate_limit_check(request: Request):
    """Check rate limit for the client."""
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.check(client_ip):
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({RATE_LIMIT_PER_MINUTE} req/min)"
        )


# ── App Initialization ─────────────────────────────────────────────

app = FastAPI(
    title="AML Risk Scoring API",
    description="Real-time Anti-Money Laundering transaction risk scoring",
    version="1.0.0",
    dependencies=[Depends(verify_api_key), Depends(rate_limit_check)],
)

# CORS — restrict to known origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Request / Response models ───────────────────────────────────────

class TransactionRequest(BaseModel):
    """Incoming transaction for scoring."""
    transaction_id: str = Field(description="Unique transaction ID", max_length=128)
    amount: float = Field(gt=0, le=1e9, description="Transaction amount")
    sender_id: str = Field(description="Sender account ID", max_length=128)
    receiver_id: str = Field(description="Receiver account ID", max_length=128)
    transaction_type: str = Field(description="CASH_IN, CASH_OUT, TRANSFER, etc.", max_length=32)
    sender_old_balance: float = Field(ge=0, default=0)
    sender_new_balance: float = Field(ge=0, default=0)
    receiver_old_balance: float = Field(ge=0, default=0)
    receiver_new_balance: float = Field(ge=0, default=0)
    country_code: Optional[str] = Field(default=None, max_length=8)
    is_pep: bool = Field(default=False)
    is_sanctioned: bool = Field(default=False)
    timestamp: Optional[str] = Field(default=None)

    # Optional pre-computed features
    time_since_last_tx: Optional[float] = Field(default=None)
    is_first_tx: Optional[bool] = Field(default=None)


class RiskScoreResponse(BaseModel):
    """Risk scoring result."""
    transaction_id: str
    risk_score: float = Field(ge=0, le=100, description="Risk score 0-100")
    risk_tier: str = Field(description="LOW, MEDIUM, HIGH, CRITICAL")
    should_alert: bool
    should_block: bool
    should_sar_review: bool
    rule_flags: list[str] = Field(default_factory=list)
    model_contributions: dict = Field(default_factory=dict)
    explanation: str = ""
    scored_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    latency_ms: Optional[float] = None


class HealthResponse(BaseModel):
    """API health check response."""
    status: str
    models_loaded: bool
    version: str
    timestamp: str


class BatchRequest(BaseModel):
    """Batch scoring request."""
    transactions: list[TransactionRequest] = Field(max_length=100)


class BatchResponse(BaseModel):
    """Batch scoring response."""
    results: list[RiskScoreResponse]
    total: int
    avg_risk_score: float
    alerts_count: int


# ── In-memory state (replaced by model loading in production) ───────

_models_loaded = False
_rule_engine = None
_risk_engine = None


def _get_rule_engine():
    """Lazy-load the rule engine."""
    global _rule_engine
    if _rule_engine is None:
        from src.scoring.rule_overrides import AMLRuleEngine
        _rule_engine = AMLRuleEngine()
    return _rule_engine


def _get_risk_engine():
    """Lazy-load the risk engine."""
    global _risk_engine
    if _risk_engine is None:
        from src.scoring.risk_engine import RiskEngine
        _risk_engine = RiskEngine()
    return _risk_engine


def _score_transaction_stub(tx: TransactionRequest) -> dict[str, float]:
    """
    Stub scoring function — returns heuristic scores.
    In production, this loads trained models and runs inference.
    """
    import hashlib

    # Heuristic scoring based on transaction features
    amount_score = min(tx.amount / 50000, 1.0) * 0.3
    balance_ratio = (
        tx.amount / max(tx.sender_old_balance, 1) if tx.sender_old_balance > 0 else 0.8
    )
    balance_score = min(balance_ratio, 1.0) * 0.3

    # Deterministic "random" based on transaction ID
    hash_val = int(hashlib.md5(tx.transaction_id.encode()).hexdigest()[:8], 16)
    noise = (hash_val % 100) / 500  # 0-0.2 noise

    base_score = amount_score + balance_score + noise

    return {
        "xgboost": min(base_score * 1.1, 1.0),
        "random_forest": min(base_score * 0.9, 1.0),
        "autoencoder": min(base_score * 0.7, 1.0),
        "sequence_model": min(base_score * 0.8, 1.0),
    }


# ── API Endpoints ───────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """API health check."""
    return HealthResponse(
        status="healthy",
        models_loaded=_models_loaded,
        version="1.0.0",
        timestamp=datetime.utcnow().isoformat(),
    )


@app.post("/score", response_model=RiskScoreResponse)
async def score_transaction(request: TransactionRequest):
    """
    Score a single transaction for fraud risk.

    Returns a risk assessment with score (0-100), tier,
    and recommended actions.
    """
    start = time.perf_counter()

    try:
        # Get model scores
        model_scores = _score_transaction_stub(request)

        # Compute ensemble score (weighted average)
        weights = {"xgboost": 0.35, "random_forest": 0.25, "autoencoder": 0.20, "sequence_model": 0.20}
        ensemble_proba = sum(
            weights[m] * model_scores[m] for m in weights
        )

        # Apply rule engine
        rule_engine = _get_rule_engine()
        tx_dict = request.model_dump()
        rule_results = rule_engine.evaluate(tx_dict)
        rule_flags = [r.rule_name for r in rule_results]

        # Get risk assessment
        risk_engine = _get_risk_engine()
        assessment = risk_engine.assess(
            transaction_id=request.transaction_id,
            raw_proba=ensemble_proba,
            model_contributions=model_scores,
            rule_flags=rule_flags,
        )

        # Apply rule overrides to risk score
        final_score, all_flags = rule_engine.apply_overrides(
            assessment.risk_score, rule_results
        )

        latency = (time.perf_counter() - start) * 1000

        return RiskScoreResponse(
            transaction_id=request.transaction_id,
            risk_score=round(final_score, 2),
            risk_tier=assessment.risk_tier,
            should_alert=final_score >= risk_engine.thresholds.alert_threshold,
            should_block=final_score >= risk_engine.thresholds.auto_block_threshold,
            should_sar_review=final_score >= risk_engine.thresholds.sar_threshold,
            rule_flags=all_flags,
            model_contributions=model_scores,
            explanation=assessment.explanation,
            latency_ms=round(latency, 2),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/score/batch", response_model=BatchResponse)
async def score_batch(request: BatchRequest):
    """Score a batch of transactions (max 100)."""
    results = []
    for tx in request.transactions:
        result = await score_transaction(tx)
        results.append(result)

    scores = [r.risk_score for r in results]
    alerts = sum(1 for r in results if r.should_alert)

    return BatchResponse(
        results=results,
        total=len(results),
        avg_risk_score=round(sum(scores) / max(len(scores), 1), 2),
        alerts_count=alerts,
    )


@app.get("/thresholds")
async def get_thresholds():
    """Get current risk thresholds."""
    engine = _get_risk_engine()
    return {
        "alert_threshold": engine.thresholds.alert_threshold,
        "auto_block_threshold": engine.thresholds.auto_block_threshold,
        "sar_threshold": engine.thresholds.sar_threshold,
        "tiers": {
            "LOW": f"0-{engine.thresholds.low_max}",
            "MEDIUM": f"{engine.thresholds.low_max}-{engine.thresholds.medium_max}",
            "HIGH": f"{engine.thresholds.medium_max}-{engine.thresholds.high_max}",
            "CRITICAL": f"{engine.thresholds.high_max}-100",
        },
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    """Prometheus-compatible metrics endpoint."""
    try:
        from src.deployment.monitoring import metrics
        return metrics.format_prometheus()
    except ImportError:
        return "# metrics module not available\n"
