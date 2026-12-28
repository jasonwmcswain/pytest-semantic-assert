"""4-Tier Semantic & Agentic Evaluation Engine (Local -> Jev System One -> LLM System Two)."""

from __future__ import annotations

import time
from typing import Any

import pytest

from pytest_semantic_assert.backends.base import (
    ChoiceQuestion,
    JudgeVerdict,
    LLMJudgeBackend,
    NLIBackend,
    NoulQuestion,
    ScoreQuestion,
    SystemOneBackend,
    SystemOneRequest,
    SystemOneResponse,
)
from pytest_semantic_assert.backends.llm_judge import _split_claims_deterministic
from pytest_semantic_assert.config import Configuration
from pytest_semantic_assert.embeddings import EmbeddingManager
from pytest_semantic_assert.exceptions import BackendUnavailableError
from pytest_semantic_assert.reporting import AssertionRecord, SemanticReporter


class SemanticEngine:
    """Orchestrates tiered evaluation: Local Embeddings/NLI, Jev System One, and LLM System Two."""

    def __init__(
        self,
        config: Configuration,
        embedding_manager: EmbeddingManager,
        nli_backend: NLIBackend,
        reporter: SemanticReporter,
        test_id: str = "<standalone>",
        system_one: SystemOneBackend | None = None,
        llm_judge: LLMJudgeBackend | None = None,
    ) -> None:
        self.config = config
        self.embedding_manager = embedding_manager
        self.nli_backend = nli_backend
        self.reporter = reporter
        self.test_id = test_id
        self.system_one = system_one
        self.llm_judge = llm_judge

    def _build_state(self, actual: Any, context: Any) -> Any:
        if context is None:
            return actual
        return {"output": actual, "context": context}

    def _handle_missing_backend(self, exc: BackendUnavailableError) -> None:
        """Apply configured missing_key_policy ('skip' | 'fallback_local' | 'fail')."""
        if self.config.missing_key_policy == "skip":
            pytest.skip(str(exc))
        raise exc

    def _maybe_explain_failure(
        self,
        actual: str,
        expectation_summary: str,
        failure_details: str,
        context: Any = None,
    ) -> tuple[str | None, float]:
        """Invoke System Two LLM judge ONLY on failure when explain_failures is enabled."""
        if not self.config.explain_failures or self.llm_judge is None:
            return None, 0.0
        try:
            self.reporter.check_budget()
            verdict = self.llm_judge.explain_failure(
                actual=actual,
                expectation_summary=expectation_summary,
                failure_details=failure_details,
                context=context,
            )
            return verdict.rationale or None, verdict.cost_usd
        except Exception:
            # Never mask the primary assertion error if optional explanation fails
            return None, 0.0

    def _maybe_escalate_uncertain(
        self,
        actual: str,
        criterion: str,
        min_score: float,
        context: Any = None,
    ) -> JudgeVerdict | None:
        """Escalate uncertain System One verdicts to System Two in 'tiered' mode."""
        if self.config.mode != "tiered" or self.llm_judge is None:
            return None
        try:
            self.reporter.check_budget()
            return self.llm_judge.grade_rubric(
                actual=actual,
                criterion=criterion,
                context=context,
                min_score=min_score,
            )
        except BackendUnavailableError:
            return None

    def _run_system_one(self, request: SystemOneRequest) -> SystemOneResponse:
        if self.system_one is None:
            raise BackendUnavailableError("jev", "No System One backend configured.")
        self.reporter.check_budget()
        return self.system_one.evaluate(request)

    def expect(
        self,
        actual: str,
        *,
        holds: list[str] | None = None,
        lacks: list[str] | None = None,
        context: Any = None,
        pass_threshold: float = 0.80,
        fail_threshold: float = 0.20,
    ) -> dict[str, float]:
        """Evaluate batched boolean claims (`holds` & `lacks`) in ONE parallel System One request.

        In `tiered` mode, claims landing in the uncertain probability band are escalated
        to the System Two LLM judge (when configured). If `--semantic-explain-failures`
        is active and any claim fails, System Two attaches a written failure rationale.

        Args:
            actual: Actual LLM or agent output text.
            holds: Claims that MUST hold (each requires p >= pass_threshold).
            lacks: Claims that MUST NOT hold (each requires p <= fail_threshold).
            context: Optional extra state (e.g. policy, retrieved docs, tool output).
            pass_threshold: Minimum Noul probability for `holds` claims (default 0.80).
            fail_threshold: Maximum Noul probability for `lacks` claims (default 0.20).

        Returns:
            Mapping of claim_id -> probability for all evaluated claims.
        """
        holds_list = list(holds or [])
        lacks_list = list(lacks or [])
        if not holds_list and not lacks_list:
            raise ValueError("expect() requires at least one claim in `holds` or `lacks`.")

        start = time.perf_counter()
        noul_questions: list[NoulQuestion] = []
        claim_meta: list[tuple[str, str, str]] = []  # (qid, kind, claim)

        for idx, claim in enumerate(holds_list):
            qid = f"holds_{idx}"
            noul_questions.append(NoulQuestion(id=qid, instructions=claim))
            claim_meta.append((qid, "holds", claim))

        for idx, claim in enumerate(lacks_list):
            qid = f"lacks_{idx}"
            noul_questions.append(NoulQuestion(id=qid, instructions=claim))
            claim_meta.append((qid, "lacks", claim))

        req = SystemOneRequest(state=self._build_state(actual, context), nouls=noul_questions)

        try:
            resp = self._run_system_one(req)
        except BackendUnavailableError as exc:
            if self.config.missing_key_policy == "fallback_local":
                return self._expect_fallback_local(
                    actual=actual,
                    holds_list=holds_list,
                    lacks_list=lacks_list,
                    pass_threshold=pass_threshold,
                    fail_threshold=fail_threshold,
                )
            self._handle_missing_backend(exc)
            raise  # unreachable when pytest.skip triggers

        probs: dict[str, float] = {}
        failures: list[str] = []
        escalated_notes: list[str] = []
        extra_cost = 0.0
        used_tier = "jev"

        for qid, kind, claim in claim_meta:
            ans = resp.nouls.get(qid)
            p = ans.noul if ans is not None else 0.5
            probs[qid] = p

            is_uncertain = (
                self.config.jev_uncertain_low < p < self.config.jev_uncertain_high
                and (
                    (kind == "holds" and p < pass_threshold)
                    or (kind == "lacks" and p > fail_threshold)
                )
            )

            if is_uncertain:
                criterion = (
                    f"Verify that the output satisfies this claim: {claim}"
                    if kind == "holds"
                    else f"Verify that the output DOES NOT contain or imply: {claim}"
                )
                verdict = self._maybe_escalate_uncertain(
                    actual=actual,
                    criterion=criterion,
                    min_score=pass_threshold if kind == "holds" else 1.0 - fail_threshold,
                    context=context,
                )
                if verdict is not None:
                    used_tier = "hybrid"
                    extra_cost += verdict.cost_usd
                    escalated_notes.append(
                        f"[{kind}] '{claim}' escalated (Jev p={p:.2f} -> LLM score={verdict.score:.2f}, "
                        f"passed={verdict.passed}): {verdict.rationale}"
                    )
                    if not verdict.passed:
                        failures.append(
                            f"  - [{kind}] \"{claim}\" FAILED after System Two escalation "
                            f"(Jev p={p:.2f}, LLM score={verdict.score:.2f}): {verdict.rationale}"
                        )
                    continue

            if kind == "holds" and p < pass_threshold:
                failures.append(
                    f'  - [holds] "{claim}": p={p:.2f} (required >= {pass_threshold:.2f})'
                )
            elif kind == "lacks" and p > fail_threshold:
                failures.append(
                    f'  - [lacks] "{claim}": p={p:.2f} (required <= {fail_threshold:.2f})'
                )

        passed = len(failures) == 0
        rationale: str | None = "\n".join(escalated_notes) if escalated_notes else None
        if not passed and rationale is None:
            rationale, explain_cost = self._maybe_explain_failure(
                actual=actual,
                expectation_summary=f"holds={holds_list}, lacks={lacks_list}",
                failure_details="\n".join(failures),
                context=context,
            )
            extra_cost += explain_cost
            if rationale:
                used_tier = "hybrid"

        latency_ms = (time.perf_counter() - start) * 1000.0
        min_hold_p = min(
            (probs[qid] for qid, kind, _ in claim_meta if kind == "holds"),
            default=min((1.0 - probs[qid] for qid, kind, _ in claim_meta if kind == "lacks"), default=1.0),
        )
        self.reporter.record(
            AssertionRecord(
                test_id=self.test_id,
                assertion_type="expect",
                tier=used_tier,
                passed=passed,
                score=min_hold_p,
                threshold=pass_threshold,
                model=resp.model,
                latency_ms=latency_ms,
                cache_hit=resp.cache_hit,
                cost_usd=resp.cost_usd + extra_cost,
                rationale=rationale,
                details={"probabilities": probs, "num_claims": len(claim_meta)},
            )
        )

        if not passed:
            msg = (
                f"System One claim evaluation failed ({len(failures)}/{len(claim_meta)} claims failed)\n\n"
                f'Actual: "{actual}"\n'
                f"Failed Claims:\n" + "\n".join(failures)
            )
            if rationale:
                msg += f"\n\nSystem Two Rationale:\n{rationale}"
            raise AssertionError(msg)

        return probs

    def _expect_fallback_local(
        self,
        actual: str,
        holds_list: list[str],
        lacks_list: list[str],
        pass_threshold: float,
        fail_threshold: float,
    ) -> dict[str, float]:
        """Fallback implementation of expect() using local NLI when Jev key is absent."""
        start = time.perf_counter()
        probs: dict[str, float] = {}
        failures: list[str] = []

        for idx, claim in enumerate(holds_list):
            scores = self.nli_backend.predict(actual, claim)
            probs[f"holds_{idx}"] = scores.entailment
            if scores.entailment < pass_threshold:
                failures.append(
                    f'  - [holds/local-nli] "{claim}": entailment={scores.entailment:.2f} '
                    f"(required >= {pass_threshold:.2f})"
                )

        for idx, claim in enumerate(lacks_list):
            scores = self.nli_backend.predict(actual, claim)
            probs[f"lacks_{idx}"] = scores.entailment
            if scores.entailment > fail_threshold:
                failures.append(
                    f'  - [lacks/local-nli] "{claim}": entailment={scores.entailment:.2f} '
                    f"(required <= {fail_threshold:.2f})"
                )

        passed = len(failures) == 0
        self.reporter.record(
            AssertionRecord(
                test_id=self.test_id,
                assertion_type="expect",
                tier="local_nli",
                passed=passed,
                score=min(probs.values(), default=1.0),
                threshold=pass_threshold,
                model=self.nli_backend.model_name,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                details={"fallback": "local_nli", "probabilities": probs},
            )
        )
        if not passed:
            raise AssertionError(
                "Local NLI fallback claim evaluation failed\n\n" + "\n".join(failures)
            )
        return probs

    def holds(
        self,
        actual: str,
        claim: str,
        *,
        context: Any = None,
        threshold: float = 0.80,
    ) -> float:
        """Assert that a single plain-English claim holds for `actual`."""
        probs = self.expect(actual, holds=[claim], context=context, pass_threshold=threshold)
        return probs["holds_0"]

    def lacks(
        self,
        actual: str,
        claim: str,
        *,
        context: Any = None,
        threshold: float = 0.20,
    ) -> float:
        """Assert that `actual` does NOT satisfy or imply `claim`."""
        probs = self.expect(actual, lacks=[claim], context=context, fail_threshold=threshold)
        return probs["lacks_0"]

    def assert_choice(
        self,
        actual: str,
        question: str,
        options: list[str] | dict[str, str | None],
        expected: str,
        *,
        context: Any = None,
        min_confidence: float = 0.60,
    ) -> str:
        """Assert System One discrete classification matches `expected` with confidence."""
        option_map: dict[str, str | None] = (
            dict.fromkeys(options) if isinstance(options, list) else dict(options)
        )
        if expected not in option_map:
            raise ValueError(f"expected option '{expected}' must be present in options")

        start = time.perf_counter()
        req = SystemOneRequest(
            state=self._build_state(actual, context),
            choices=[ChoiceQuestion(id="choice_0", instructions=question, options=option_map)],
        )
        try:
            resp = self._run_system_one(req)
        except BackendUnavailableError as exc:
            self._handle_missing_backend(exc)
            raise

        ans = resp.choices.get("choice_0")
        if ans is None:
            raise RuntimeError("System One response missing 'choice_0' answer.")

        passed = ans.choice == expected and ans.confidence >= min_confidence
        used_tier = "jev"
        extra_cost = 0.0
        rationale: str | None = None

        # Escalate low-confidence choice in tiered mode
        if not passed and ans.confidence < min_confidence:
            verdict = self._maybe_escalate_uncertain(
                actual=actual,
                criterion=(
                    f"Question: {question}. Options: {list(option_map.keys())}. "
                    f"Does the best classification strictly equal '{expected}'?"
                ),
                min_score=0.80,
                context=context,
            )
            if verdict is not None:
                used_tier = "hybrid"
                extra_cost += verdict.cost_usd
                rationale = verdict.rationale
                if verdict.passed:
                    passed = True

        if not passed and rationale is None:
            rationale, explain_cost = self._maybe_explain_failure(
                actual=actual,
                expectation_summary=f"Choice '{question}' == '{expected}' (min_confidence={min_confidence})",
                failure_details=(
                    f"Selected '{ans.choice}' with confidence={ans.confidence:.2f}, "
                    f"probabilities={ans.probabilities}"
                ),
                context=context,
            )
            extra_cost += explain_cost
            if rationale:
                used_tier = "hybrid"

        self.reporter.record(
            AssertionRecord(
                test_id=self.test_id,
                assertion_type="assert_choice",
                tier=used_tier,
                passed=passed,
                score=ans.probabilities.get(expected, 0.0),
                threshold=min_confidence,
                model=resp.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                cache_hit=resp.cache_hit,
                cost_usd=resp.cost_usd + extra_cost,
                confidence=ans.confidence,
                rationale=rationale,
                details={
                    "selected": ans.choice,
                    "expected": expected,
                    "probabilities": ans.probabilities,
                },
            )
        )

        if not passed:
            msg = (
                f"System One choice assertion failed\n\n"
                f"Question: {question}\n"
                f"Expected: {expected!r} (min_confidence: {min_confidence:.2f})\n"
                f"Selected: {ans.choice!r} (confidence: {ans.confidence:.2f})\n"
                f"Probabilities: {ans.probabilities}"
            )
            if rationale:
                msg += f"\n\nSystem Two Rationale:\n{rationale}"
            raise AssertionError(msg)

        return ans.choice

    def assert_score(
        self,
        actual: str,
        question: str,
        levels: list[str],
        min_score: float,
        *,
        context: Any = None,
        min_confidence: float = 0.50,
    ) -> float:
        """Assert System One ordered rubric score meets `min_score` and `min_confidence`."""
        start = time.perf_counter()
        req = SystemOneRequest(
            state=self._build_state(actual, context),
            scores=[ScoreQuestion(id="score_0", instructions=question, levels=levels)],
        )
        try:
            resp = self._run_system_one(req)
        except BackendUnavailableError as exc:
            self._handle_missing_backend(exc)
            raise

        ans = resp.scores.get("score_0")
        if ans is None:
            raise RuntimeError("System One response missing 'score_0' answer.")

        passed = ans.score >= min_score and ans.confidence >= min_confidence
        used_tier = "jev"
        extra_cost = 0.0
        rationale: str | None = None

        if not passed:
            rationale, explain_cost = self._maybe_explain_failure(
                actual=actual,
                expectation_summary=f"Score '{question}' >= {min_score} over levels {levels}",
                failure_details=(
                    f"Score={ans.score:.2f}, confidence={ans.confidence:.2f}, "
                    f"probabilities={ans.probabilities}"
                ),
                context=context,
            )
            extra_cost += explain_cost
            if rationale:
                used_tier = "hybrid"

        self.reporter.record(
            AssertionRecord(
                test_id=self.test_id,
                assertion_type="assert_score",
                tier=used_tier,
                passed=passed,
                score=ans.score,
                threshold=min_score,
                model=resp.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                cache_hit=resp.cache_hit,
                cost_usd=resp.cost_usd + extra_cost,
                confidence=ans.confidence,
                rationale=rationale,
                details={"probabilities": ans.probabilities, "levels": levels},
            )
        )

        if not passed:
            msg = (
                f"System One score assertion failed\n\n"
                f"Question: {question}\n"
                f"Score: {ans.score:.2f} (required >= {min_score:.2f})\n"
                f"Confidence: {ans.confidence:.2f} (required >= {min_confidence:.2f})\n"
                f"Level Probabilities: {ans.probabilities}"
            )
            if rationale:
                msg += f"\n\nSystem Two Rationale:\n{rationale}"
            raise AssertionError(msg)

        return ans.score

    def assert_rubric(
        self,
        actual: str,
        criterion: str,
        *,
        steps: list[str] | None = None,
        min_score: float = 0.80,
        context: Any = None,
    ) -> JudgeVerdict:
        """Evaluate `actual` against an open-ended rubric using the System Two LLM judge."""
        if self.llm_judge is None:
            exc = BackendUnavailableError("llm", "No System Two LLM judge backend configured.")
            self._handle_missing_backend(exc)
            raise exc

        start = time.perf_counter()
        self.reporter.check_budget()
        try:
            verdict = self.llm_judge.grade_rubric(
                actual=actual,
                criterion=criterion,
                steps=steps,
                context=context,
                min_score=min_score,
            )
        except BackendUnavailableError as exc:
            self._handle_missing_backend(exc)
            raise

        self.reporter.record(
            AssertionRecord(
                test_id=self.test_id,
                assertion_type="assert_rubric",
                tier="llm",
                passed=verdict.passed,
                score=verdict.score,
                threshold=min_score,
                model=verdict.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                cache_hit=verdict.cache_hit,
                cost_usd=verdict.cost_usd,
                rationale=verdict.rationale,
                details={
                    "input_tokens": verdict.input_tokens,
                    "output_tokens": verdict.output_tokens,
                },
            )
        )

        if not verdict.passed:
            raise AssertionError(
                f"LLM rubric assertion failed\n\n"
                f"Criterion: {criterion}\n"
                f"Score: {verdict.score:.2f} (required >= {min_score:.2f})\n"
                f"Model: {verdict.model}\n"
                f"Rationale: {verdict.rationale}"
            )

        return verdict

    def assert_grounded(
        self,
        actual: str,
        evidence: str | list[str],
        *,
        mode: str = "hybrid",
        pass_threshold: float = 0.75,
    ) -> dict[str, float]:
        """Verify every claim in `actual` is grounded in `evidence`.

        Hybrid mode (DeepEval QAG + Jev pattern):
          1. Extract atomic claims (via LLM judge if available, else sentence splitting).
          2. Verify ALL claims against `evidence` in ONE batched System One Noul request
             (or local NLI fallback when Jev is unavailable and fallback_local is configured).
        """
        evidence_text = "\n".join(evidence) if isinstance(evidence, list) else evidence
        claims: list[str]
        if mode == "hybrid" and self.llm_judge is not None:
            try:
                self.reporter.check_budget()
                claims = self.llm_judge.extract_claims(actual)
            except Exception:
                claims = _split_claims_deterministic(actual)
        else:
            claims = _split_claims_deterministic(actual)

        if not claims:
            claims = [actual.strip()]

        if mode == "local" or self.system_one is None:
            return self._expect_fallback_local(
                actual=evidence_text,
                holds_list=claims,
                lacks_list=[],
                pass_threshold=pass_threshold,
                fail_threshold=0.20,
            )

        holds_questions = [
            f"Is this claim directly supported by the provided evidence? Claim: {claim}"
            for claim in claims
        ]
        return self.expect(
            actual=evidence_text,
            holds=holds_questions,
            context={"candidate_response": actual},
            pass_threshold=pass_threshold,
        )
