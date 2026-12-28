"""Telemetry recording, cost guardrails, and terminal/JSON reporting."""

from __future__ import annotations

import json
import statistics
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pytest_semantic_assert.exceptions import BudgetExceededError


@dataclass
class AssertionRecord:
    """Structured telemetry for a single semantic assertion evaluation."""

    test_id: str
    assertion_type: str
    tier: str  # "deterministic" | "local_embedding" | "local_nli" | "jev" | "llm" | "hybrid"
    passed: bool
    score: float | None = None
    threshold: float | None = None
    model: str = ""
    latency_ms: float = 0.0
    cache_hit: bool = False
    cost_usd: float = 0.0
    confidence: float | None = None
    rationale: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-compatible dictionary."""
        return asdict(self)


class SemanticReporter:
    """Thread-safe session telemetry collector, budget guard, and report generator."""

    def __init__(self, max_cost_usd: float | None = None) -> None:
        """Initialize reporter with optional per-session spend cap.

        Args:
            max_cost_usd: Optional hard spending limit in USD for paid tiers.
        """
        self._lock = threading.Lock()
        self._records: list[AssertionRecord] = []
        self.max_cost_usd = max_cost_usd

    @property
    def records(self) -> list[AssertionRecord]:
        """Return a snapshot copy of all recorded assertion results."""
        with self._lock:
            return list(self._records)

    @property
    def total_cost_usd(self) -> float:
        """Return total accumulated USD cost across all recorded assertions."""
        with self._lock:
            return sum(r.cost_usd for r in self._records)

    def check_budget(self, additional_cost_usd: float = 0.0) -> None:
        """Verify that session spend stays within `max_cost_usd`.

        Raises:
            BudgetExceededError: If accumulated + additional spend exceeds the cap.
        """
        if self.max_cost_usd is None:
            return
        projected = self.total_cost_usd + additional_cost_usd
        if projected > self.max_cost_usd:
            raise BudgetExceededError(projected, self.max_cost_usd)

    def record(self, entry: AssertionRecord) -> None:
        """Record an assertion result and enforce budget cap if configured."""
        with self._lock:
            self._records.append(entry)
            total = sum(r.cost_usd for r in self._records)
        if self.max_cost_usd is not None and total > self.max_cost_usd:
            raise BudgetExceededError(total, self.max_cost_usd)

    def clear(self) -> None:
        """Clear all recorded entries."""
        with self._lock:
            self._records.clear()

    def summary(self) -> dict[str, Any]:
        """Compute aggregate session metrics for terminal display and JSON export."""
        records = self.records
        total = len(records)
        passed = sum(1 for r in records if r.passed)
        failed = total - passed
        cache_hits = sum(1 for r in records if r.cache_hit)
        scores = [r.score for r in records if r.score is not None]
        latencies = [r.latency_ms for r in records]
        total_cost = sum(r.cost_usd for r in records)

        by_tier: dict[str, int] = {}
        for r in records:
            by_tier[r.tier] = by_tier.get(r.tier, 0) + 1

        return {
            "total_assertions": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": round(passed / total, 4) if total else 1.0,
            "cache_hits": cache_hits,
            "cache_hit_rate": round(cache_hits / total, 4) if total else 0.0,
            "score_min": round(min(scores), 4) if scores else None,
            "score_median": round(statistics.median(scores), 4) if scores else None,
            "score_mean": round(statistics.mean(scores), 4) if scores else None,
            "total_latency_ms": round(sum(latencies), 2),
            "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "total_cost_usd": round(total_cost, 6),
            "by_tier": by_tier,
        }

    def format_terminal_summary(self) -> str:
        """Render a concise human-readable summary for pytest_terminal_summary."""
        stats = self.summary()
        if stats["total_assertions"] == 0:
            return "No semantic assertions recorded."

        lines = [
            f"Assertions: {stats['total_assertions']} "
            f"(passed: {stats['passed']}, failed: {stats['failed']}, "
            f"pass rate: {stats['pass_rate'] * 100:.1f}%)",
            f"Cache: {stats['cache_hits']}/{stats['total_assertions']} hits "
            f"({stats['cache_hit_rate'] * 100:.1f}%) | "
            f"Latency: total {stats['total_latency_ms']:.1f}ms "
            f"(avg {stats['avg_latency_ms']:.1f}ms)",
        ]
        if stats["score_min"] is not None:
            lines.append(
                f"Scores: min={stats['score_min']:.3f}, "
                f"median={stats['score_median']:.3f}, "
                f"mean={stats['score_mean']:.3f}"
            )
        tiers_str = ", ".join(f"{tier}={count}" for tier, count in sorted(stats["by_tier"].items()))
        lines.append(f"Tiers: {tiers_str} | Estimated Cost: ${stats['total_cost_usd']:.6f}")
        return "\n".join(lines)

    def write_json_report(self, output_path: str | Path) -> Path:
        """Write full structured JSON telemetry report for CI gates and coding agents."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.summary(),
            "assertions": [r.to_dict() for r in self.records],
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return path
