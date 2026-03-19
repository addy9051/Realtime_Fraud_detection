"""
Monitoring & Observability
============================
Prometheus-compatible metrics for the AML scoring API.

Tracks:
    - Request latency, throughput, error rate
    - Risk score distribution
    - Alert/block/SAR rates
    - Model prediction confidence
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MetricPoint:
    """Single metric observation."""
    value: float
    timestamp: float = field(default_factory=time.time)
    labels: dict = field(default_factory=dict)


class Counter:
    """Prometheus-style counter metric."""

    def __init__(self, name: str, description: str, labels: list[str] | None = None):
        self.name = name
        self.description = description
        self.label_names = labels or []
        self._values: dict[tuple, float] = defaultdict(float)

    def inc(self, amount: float = 1.0, **labels):
        key = tuple(sorted(labels.items()))
        self._values[key] += amount

    def get(self, **labels) -> float:
        key = tuple(sorted(labels.items()))
        return self._values.get(key, 0)

    def collect(self) -> list[dict]:
        results = []
        for key, value in self._values.items():
            results.append({
                "name": self.name,
                "type": "counter",
                "value": value,
                "labels": dict(key),
            })
        return results


class Histogram:
    """Prometheus-style histogram metric."""

    DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

    def __init__(self, name: str, description: str, buckets: tuple | None = None):
        self.name = name
        self.description = description
        self.buckets = buckets or self.DEFAULT_BUCKETS
        self._observations: list[float] = []
        self._sum: float = 0
        self._count: int = 0

    def observe(self, value: float):
        self._observations.append(value)
        self._sum += value
        self._count += 1

    def collect(self) -> dict:
        bucket_counts = {}
        for b in self.buckets:
            bucket_counts[b] = sum(1 for v in self._observations if v <= b)

        return {
            "name": self.name,
            "type": "histogram",
            "count": self._count,
            "sum": self._sum,
            "buckets": bucket_counts,
            "mean": self._sum / max(self._count, 1),
        }


class Gauge:
    """Prometheus-style gauge metric."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self._value: float = 0

    def set(self, value: float):
        self._value = value

    def inc(self, amount: float = 1.0):
        self._value += amount

    def dec(self, amount: float = 1.0):
        self._value -= amount

    def get(self) -> float:
        return self._value

    def collect(self) -> dict:
        return {"name": self.name, "type": "gauge", "value": self._value}


class AMLMetrics:
    """
    Application metrics for the AML scoring service.

    Provides Prometheus-compatible metrics for monitoring
    API performance, model behavior, and alert volumes.
    """

    def __init__(self):
        # API metrics
        self.request_count = Counter(
            "aml_requests_total",
            "Total scoring requests",
            labels=["endpoint", "status"],
        )
        self.request_latency = Histogram(
            "aml_request_duration_seconds",
            "Request latency in seconds",
            buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
        )
        self.active_requests = Gauge(
            "aml_active_requests",
            "Currently processing requests",
        )

        # Risk scoring metrics
        self.risk_score_distribution = Histogram(
            "aml_risk_score",
            "Distribution of risk scores",
            buckets=(10, 20, 30, 40, 50, 60, 70, 80, 90, 100),
        )
        self.alerts_total = Counter(
            "aml_alerts_total",
            "Total alerts triggered",
            labels=["tier"],
        )
        self.blocks_total = Counter(
            "aml_blocks_total",
            "Total transactions blocked",
        )
        self.sar_filings = Counter(
            "aml_sar_filings_total",
            "Total SAR filings queued",
        )

        # Model metrics
        self.model_predictions = Counter(
            "aml_model_predictions_total",
            "Predictions per model",
            labels=["model"],
        )
        self.model_latency = Histogram(
            "aml_model_inference_seconds",
            "Per-model inference latency",
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1),
        )

        # Rule engine metrics
        self.rule_triggers = Counter(
            "aml_rule_triggers_total",
            "Rule trigger counts",
            labels=["rule"],
        )

    def record_request(self, endpoint: str, status: int, latency_s: float):
        """Record an API request."""
        self.request_count.inc(endpoint=endpoint, status=str(status))
        self.request_latency.observe(latency_s)

    def record_scoring(
        self,
        risk_score: float,
        tier: str,
        should_alert: bool,
        should_block: bool,
        should_sar: bool,
        rule_flags: list[str] | None = None,
    ):
        """Record a scoring event."""
        self.risk_score_distribution.observe(risk_score)

        if should_alert:
            self.alerts_total.inc(tier=tier)
        if should_block:
            self.blocks_total.inc()
        if should_sar:
            self.sar_filings.inc()

        for flag in (rule_flags or []):
            self.rule_triggers.inc(rule=flag)

    def record_model_prediction(self, model_name: str, latency_s: float):
        """Record a model prediction."""
        self.model_predictions.inc(model=model_name)
        self.model_latency.observe(latency_s)

    def collect_all(self) -> list[dict]:
        """Collect all metrics for /metrics endpoint."""
        metrics = []
        metrics.extend(self.request_count.collect())
        metrics.append(self.request_latency.collect())
        metrics.append(self.active_requests.collect())
        metrics.append(self.risk_score_distribution.collect())
        metrics.extend(self.alerts_total.collect())
        metrics.extend(self.blocks_total.collect())
        metrics.extend(self.sar_filings.collect())
        metrics.extend(self.model_predictions.collect())
        metrics.append(self.model_latency.collect())
        metrics.extend(self.rule_triggers.collect())
        return metrics

    def format_prometheus(self) -> str:
        """Format metrics as Prometheus text exposition."""
        lines = []
        all_metrics = self.collect_all()
        for m in all_metrics:
            if isinstance(m, dict):
                name = m.get("name", "unknown")
                mtype = m.get("type", "untyped")

                if mtype == "counter":
                    labels = m.get("labels", {})
                    label_str = ",".join(f'{k}="{v}"' for k, v in labels.items())
                    if label_str:
                        lines.append(f'{name}{{{label_str}}} {m["value"]}')
                    else:
                        lines.append(f'{name} {m["value"]}')

                elif mtype == "gauge":
                    lines.append(f'{name} {m["value"]}')

                elif mtype == "histogram":
                    lines.append(f'# TYPE {name} histogram')
                    for bucket, count in m.get("buckets", {}).items():
                        lines.append(f'{name}_bucket{{le="{bucket}"}} {count}')
                    lines.append(f'{name}_count {m.get("count", 0)}')
                    lines.append(f'{name}_sum {m.get("sum", 0)}')

        return "\n".join(lines) + "\n"


# Global metrics instance
metrics = AMLMetrics()
