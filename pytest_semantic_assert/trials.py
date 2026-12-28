"""Stochastic multi-trial evaluation support (pass@k, pass^k, and pass-rate gates)."""

from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable

VALID_TRIAL_MODES = ("pass_rate", "pass_at_k", "pass_pow_k")


@dataclass
class TrialSummary:
    """Aggregated outcome across `k` stochastic runs of a test or agent task."""

    k: int
    passes: int
    failures: int
    pass_rate: float
    pass_at_k: bool
    pass_pow_k: bool
    mode: str
    min_pass_rate: float | None
    passed: bool
    latency_ms: float
    failure_messages: list[str] = field(default_factory=list)


def evaluate_trial_outcomes(
    outcomes: list[tuple[bool, str | None]],
    *,
    mode: str = "pass_rate",
    min_pass_rate: float | None = None,
    latency_ms: float = 0.0,
) -> TrialSummary:
    """Compute pass@k, pass^k, pass_rate, and overall gate decision from trial outcomes."""
    if mode not in VALID_TRIAL_MODES:
        raise ValueError(f"trial mode must be one of {VALID_TRIAL_MODES}, got: {mode!r}")

    k = len(outcomes)
    if k <= 0:
        raise ValueError("k must be a positive integer")

    passes = sum(1 for ok, _ in outcomes if ok)
    failures = k - passes
    pass_rate = passes / k
    pass_at_k = passes >= 1
    pass_pow_k = passes == k
    failure_msgs = [
        f"  Trial {idx + 1}: {msg}"
        for idx, (ok, msg) in enumerate(outcomes)
        if not ok and msg is not None
    ]

    if mode == "pass_at_k":
        passed = pass_at_k
    elif mode == "pass_pow_k":
        passed = pass_pow_k
    else:
        required_rate = 1.0 if min_pass_rate is None else min_pass_rate
        if not 0.0 <= required_rate <= 1.0:
            raise ValueError(f"min_pass_rate must be between 0.0 and 1.0, got: {required_rate}")
        passed = pass_rate >= required_rate

    return TrialSummary(
        k=k,
        passes=passes,
        failures=failures,
        pass_rate=pass_rate,
        pass_at_k=pass_at_k,
        pass_pow_k=pass_pow_k,
        mode=mode,
        min_pass_rate=min_pass_rate,
        passed=passed,
        latency_ms=latency_ms,
        failure_messages=failure_msgs,
    )


def format_trial_failure(summary: TrialSummary) -> str:
    """Format a clear diagnostic AssertionError message for failed stochastic trials."""
    lines = [
        f"Stochastic semantic trials failed (mode={summary.mode}, k={summary.k})",
        f"  Passed: {summary.passes}/{summary.k} (pass_rate={summary.pass_rate:.2%})",
        f"  pass@{summary.k}: {summary.pass_at_k} | pass^{summary.k}: {summary.pass_pow_k}",
    ]
    if summary.min_pass_rate is not None:
        lines.append(f"  Required min_pass_rate: {summary.min_pass_rate:.2%}")
    if summary.failure_messages:
        lines.append("  Failing trials:")
        lines.extend(summary.failure_messages)
    return "\n".join(lines)


def run_trials(
    fn: Callable[..., Any],
    *,
    k: int = 3,
    min_pass_rate: float | None = None,
    mode: str = "pass_rate",
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
) -> TrialSummary:
    """Execute a sync or async callable `k` times and gate on pass@k, pass^k, or pass_rate.

    Raises:
        AssertionError: If the aggregate trial gate is not met.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got: {k}")

    call_kwargs = kwargs or {}
    is_coro = inspect.iscoroutinefunction(fn)
    start = time.perf_counter()
    outcomes: list[tuple[bool, str | None]] = []

    for _ in range(k):
        try:
            if is_coro:
                asyncio.run(fn(*args, **call_kwargs))
            else:
                result = fn(*args, **call_kwargs)
                if inspect.iscoroutine(result):
                    asyncio.run(result)
            outcomes.append((True, None))
        except AssertionError as exc:
            outcomes.append((False, str(exc)))

    summary = evaluate_trial_outcomes(
        outcomes,
        mode=mode,
        min_pass_rate=min_pass_rate,
        latency_ms=(time.perf_counter() - start) * 1000.0,
    )
    if not summary.passed:
        raise AssertionError(format_trial_failure(summary))
    return summary
