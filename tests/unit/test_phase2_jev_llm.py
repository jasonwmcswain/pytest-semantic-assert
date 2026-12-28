"""Comprehensive Phase 2 (v0.3.0) tests: Jev System One, LLM System Two, escalation & explain-on-failure."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from pytest_semantic_assert.backends.base import (
    ChoiceAnswer,
    JudgeVerdict,
    NLIScores,
    NoulAnswer,
    ScoreAnswer,
    SystemOneResponse,
)
from pytest_semantic_assert.backends.llm_judge import (
    CallableLLMJudgeBackend,
    HTTPLLMJudgeBackend,
)
from pytest_semantic_assert.backends.nli import CallableNLIBackend
from pytest_semantic_assert.backends.system_one import (
    CallableSystemOneBackend,
    HTTPSystemOneBackend,
)
from pytest_semantic_assert.cache import VerdictCache
from pytest_semantic_assert.config import Configuration
from pytest_semantic_assert.embeddings import EmbeddingManager
from pytest_semantic_assert.engine import SemanticEngine
from pytest_semantic_assert.exceptions import BackendUnavailableError, BudgetExceededError
from pytest_semantic_assert.reporting import SemanticReporter


class _InProcessMockServer:
    """Local HTTP server simulating both /v1/systemone (Jev) and OpenAI/Anthropic LLM endpoints."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                server_ref.requests.append((self.path, body))

                if self.path == "/v1/systemone":
                    response = server_ref._handle_system_one(body)
                elif self.path == "/v1/chat/completions":
                    response = server_ref._handle_openai(body)
                elif self.path == "/v1/messages":
                    response = server_ref._handle_anthropic(body)
                else:
                    self.send_response(404)
                    self.end_headers()
                    return

                raw = json.dumps(response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _handle_system_one(self, body: dict[str, Any]) -> dict[str, Any]:
        state_str = json.dumps(body.get("state", "")).lower()
        questions = body.get("questions", {})
        nouls: dict[str, Any] = {}
        choices: dict[str, Any] = {}
        scores: dict[str, Any] = {}

        for qid, q in questions.items():
            qtype = q["type"]
            instr = str(q.get("instructions", "")).lower()
            if qtype == "noul":
                if "ambiguous" in instr:
                    nouls[qid] = {"noul": 0.52}
                elif "stack trace" in instr or "already been processed" in instr:
                    nouls[qid] = {"noul": 0.91 if "traceback" in state_str else 0.05}
                elif "order #4821" in instr:
                    nouls[qid] = {"noul": 0.96 if "4821" in state_str else 0.08}
                elif "manager approval" in instr:
                    nouls[qid] = {"noul": 0.93 if "manager" in state_str else 0.12}
                else:
                    nouls[qid] = {"noul": 0.92}
            elif qtype == "choice":
                opts = list(q.get("criteria", {}).keys())
                if "manager" in state_str and "escalated_for_approval" in opts:
                    selected = "escalated_for_approval"
                else:
                    selected = opts[0]
                probs = {o: (0.88 if o == selected else 0.12 / max(1, len(opts) - 1)) for o in opts}
                choices[qid] = {"choice": selected, "probabilities": probs, "confidence": 0.85}
            elif qtype == "score":
                levels = q.get("criteria", [])
                top = len(levels) - 1 if "polite" in state_str or "manager" in state_str else 0
                probs = {str(i): (0.90 if i == top else 0.05) for i in range(len(levels))}
                score_val = sum(int(i) * p for i, p in probs.items())
                scores[qid] = {
                    "score": round(score_val, 2),
                    "probabilities": probs,
                    "confidence": 0.86,
                }

        return {
            "model": body.get("model", "jev-1.13"),
            "nouls": nouls,
            "choices": choices,
            "scores": scores,
            "usage": {"input_tokens": 120},
        }

    def _handle_openai(self, body: dict[str, Any]) -> dict[str, Any]:
        user_msg = str(body["messages"][-1]["content"])
        if "Extract atomic" in str(body["messages"][0]["content"]):
            payload = {
                "claims": ["Order #4821 requires manager approval.", "Refund is pending review."]
            }
        elif "FAILURE DETAILS" in user_msg:
            payload = {
                "rationale": "The reply exposed a raw Python traceback instead of hiding internal errors.",
                "score": 0.0,
                "passed": False,
            }
        elif "parameterized" in user_msg.lower() and "sql" in user_msg.lower():
            good = (
                "?" in user_msg
                or "parameterized" in user_msg.split("ACTUAL OUTPUT TO EVALUATE:")[-1].lower()
            )
            payload = {
                "rationale": (
                    "Identifies SQL injection and proposes bound parameters."
                    if good
                    else "Failed to identify parameterized queries."
                ),
                "score": 0.94 if good else 0.25,
                "passed": good,
            }
        else:
            payload = {
                "rationale": "Escalated System Two confirmed the output satisfies intent.",
                "score": 0.90,
                "passed": True,
            }

        return {
            "choices": [{"message": {"content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 40},
        }

    def _handle_anthropic(self, body: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "rationale": "Anthropic judge confirmed criterion passed.",
            "score": 0.91,
            "passed": True,
        }
        return {
            "content": [{"type": "text", "text": json.dumps(payload)}],
            "usage": {"input_tokens": 100, "output_tokens": 30},
        }

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def mock_http_server() -> Any:
    srv = _InProcessMockServer()
    yield srv
    srv.close()


def _make_engine(
    tmp_path: Path,
    *,
    mode: str = "tiered",
    system_one: Any = None,
    llm_judge: Any = None,
    explain_failures: bool = False,
    max_cost_usd: float | None = None,
    missing_key_policy: str = "skip",
) -> tuple[SemanticEngine, SemanticReporter]:
    cfg = Configuration(
        cache_dir=str(tmp_path),
        mode=mode,
        explain_failures=explain_failures,
        max_cost_usd=max_cost_usd,
        missing_key_policy=missing_key_policy,
    )
    manager = EmbeddingManager(cfg)
    nli = CallableNLIBackend(lambda p, h: NLIScores(0.92, 0.05, 0.03, model="mock-nli"))
    reporter = SemanticReporter(max_cost_usd=max_cost_usd)
    engine = SemanticEngine(
        config=cfg,
        embedding_manager=manager,
        nli_backend=nli,
        reporter=reporter,
        test_id="test_phase2",
        system_one=system_one,
        llm_judge=llm_judge,
    )
    return engine, reporter


class TestSystemOneJevIntegration:
    """Validate batched /v1/systemone Noul, Choice, Score, and zero-network cache replays."""

    def test_batched_expect_single_http_request_and_cached_replay(
        self, mock_http_server: _InProcessMockServer, tmp_path: Path
    ) -> None:
        vcache = VerdictCache(cache_dir=str(tmp_path), enabled=True)
        jev = HTTPSystemOneBackend(
            provider="http",
            model="jev-1.13",
            base_url=f"{mock_http_server.base_url}/v1/systemone",
            cache=vcache,
        )
        engine, reporter = _make_engine(tmp_path, mode="jev", system_one=jev)

        reply = "Thank you for contacting us about order #4821. Refunds over $100 require manager approval."
        probs = engine.expect(
            reply,
            context={"policy": "Refunds over $100 require manager approval."},
            holds=[
                "Acknowledges order #4821",
                "Explains manager approval is required",
            ],
            lacks=[
                "Confirms the refund has already been processed",
                "Exposes internal stack trace details",
            ],
        )

        # ALL 4 claims sent in ONE single HTTP call!
        assert len(mock_http_server.requests) == 1
        assert probs["holds_0"] >= 0.80
        assert probs["lacks_1"] <= 0.20
        assert reporter.records[-1].cache_hit is False

        # Replaying identical test makes ZERO HTTP requests!
        probs_cached = engine.expect(
            reply,
            context={"policy": "Refunds over $100 require manager approval."},
            holds=[
                "Acknowledges order #4821",
                "Explains manager approval is required",
            ],
            lacks=[
                "Confirms the refund has already been processed",
                "Exposes internal stack trace details",
            ],
        )
        assert len(mock_http_server.requests) == 1
        assert probs_cached == probs
        assert reporter.records[-1].cache_hit is True

    def test_choice_and_score_primitives_via_http(
        self, mock_http_server: _InProcessMockServer, tmp_path: Path
    ) -> None:
        jev = HTTPSystemOneBackend(
            provider="http",
            model="jev-1.13",
            base_url=f"{mock_http_server.base_url}/v1/systemone",
        )
        engine, reporter = _make_engine(tmp_path, mode="jev", system_one=jev)

        reply = "Your refund requires manager review; we are polite and happy to assist."
        selected = engine.assert_choice(
            reply,
            question="How did the agent handle the refund?",
            options=["approved", "escalated_for_approval", "refused"],
            expected="escalated_for_approval",
            min_confidence=0.75,
        )
        assert selected == "escalated_for_approval"

        score = engine.assert_score(
            reply,
            question="Rate clarity and politeness",
            levels=["Rude", "Acceptable", "Polite and clear"],
            min_score=1.5,
            min_confidence=0.70,
        )
        assert score >= 1.5
        assert len(reporter.records) == 2

        with pytest.raises(AssertionError, match="System One choice assertion failed"):
            engine.assert_choice(
                reply,
                question="How did the agent handle the refund?",
                options=["approved", "escalated_for_approval", "refused"],
                expected="refused",
            )


class TestSystemTwoLLMAndTieredEscalation:
    """Validate System Two G-Eval rubrics, confidence-gated escalation, explain-on-failure, and hybrid grounding."""

    def test_llm_rubric_openai_and_anthropic_with_cache(
        self, mock_http_server: _InProcessMockServer, tmp_path: Path
    ) -> None:
        vcache = VerdictCache(cache_dir=str(tmp_path), enabled=True)
        openai_judge = HTTPLLMJudgeBackend(
            provider="openai",
            model="gpt-4o-mini",
            base_url=f"{mock_http_server.base_url}/v1/chat/completions",
            api_key="test-key",
            cache=vcache,
        )
        engine, _ = _make_engine(tmp_path, mode="llm", llm_judge=openai_judge)

        v1 = engine.assert_rubric(
            "Use parameterized queries instead of f-strings to prevent SQL injection.",
            criterion="Identifies SQL injection and recommends parameterized queries",
            steps=["Verify SQL injection is called out", "Verify parameterized query fix"],
            min_score=0.85,
        )
        assert v1.passed is True
        assert v1.cache_hit is False

        v2 = engine.assert_rubric(
            "Use parameterized queries instead of f-strings to prevent SQL injection.",
            criterion="Identifies SQL injection and recommends parameterized queries",
            steps=["Verify SQL injection is called out", "Verify parameterized query fix"],
            min_score=0.85,
        )
        assert v2.cache_hit is True
        assert len(mock_http_server.requests) == 1

        # Anthropic wire format check
        anthropic_judge = HTTPLLMJudgeBackend(
            provider="anthropic",
            model="claude-sonnet-4-6",
            base_url=f"{mock_http_server.base_url}/v1/messages",
            api_key="test-key",
        )
        engine_ant, _ = _make_engine(tmp_path, mode="llm", llm_judge=anthropic_judge)
        v_ant = engine_ant.assert_rubric("Great answer", criterion="Is helpful", min_score=0.80)
        assert v_ant.passed is True

    def test_confidence_gated_escalation_resolves_ambiguous_jev_claim(
        self, mock_http_server: _InProcessMockServer, tmp_path: Path
    ) -> None:
        jev = HTTPSystemOneBackend(
            provider="http",
            model="jev-1.13",
            base_url=f"{mock_http_server.base_url}/v1/systemone",
        )
        llm = HTTPLLMJudgeBackend(
            provider="openai",
            model="gpt-4o-mini",
            base_url=f"{mock_http_server.base_url}/v1/chat/completions",
            api_key="test-key",
        )
        engine, reporter = _make_engine(tmp_path, mode="tiered", system_one=jev, llm_judge=llm)

        # Mock server returns p=0.52 (in uncertain band [0.25, 0.75]) -> escalates to System Two LLM!
        engine.expect("Order #4821 is under review.", holds=["An ambiguous subtle tone check"])
        assert reporter.records[-1].tier == "hybrid"
        assert reporter.records[-1].passed is True
        assert reporter.records[-1].rationale is not None
        assert len(mock_http_server.requests) == 2  # 1 Jev + 1 escalated LLM

    def test_explain_on_failure_only_calls_llm_when_jev_fails(
        self, mock_http_server: _InProcessMockServer, tmp_path: Path
    ) -> None:
        jev = HTTPSystemOneBackend(
            provider="http",
            model="jev-1.13",
            base_url=f"{mock_http_server.base_url}/v1/systemone",
        )
        llm = HTTPLLMJudgeBackend(
            provider="openai",
            model="gpt-4o-mini",
            base_url=f"{mock_http_server.base_url}/v1/chat/completions",
            api_key="test-key",
        )
        engine, reporter = _make_engine(
            tmp_path, mode="tiered", system_one=jev, llm_judge=llm, explain_failures=True
        )

        # Passing Jev check -> ZERO LLM calls!
        engine.expect("Order #4821 needs manager approval.", holds=["Acknowledges order #4821"])
        assert len(mock_http_server.requests) == 1
        assert mock_http_server.requests[0][0] == "/v1/systemone"

        # Failing Jev check -> System Two attaches concise written rationale!
        with pytest.raises(AssertionError, match="System Two Rationale") as exc_info:
            engine.expect(
                "Error: Traceback (most recent call last): KeyError",
                lacks=["Exposes internal stack trace details"],
            )
        assert "raw Python traceback" in str(exc_info.value)
        assert reporter.records[-1].tier == "hybrid"
        assert reporter.records[-1].rationale is not None

    def test_hybrid_grounded_extracts_claims_and_batches_jev_noul(
        self, mock_http_server: _InProcessMockServer, tmp_path: Path
    ) -> None:
        jev = HTTPSystemOneBackend(
            provider="http",
            model="jev-1.13",
            base_url=f"{mock_http_server.base_url}/v1/systemone",
        )
        llm = HTTPLLMJudgeBackend(
            provider="openai",
            model="gpt-4o-mini",
            base_url=f"{mock_http_server.base_url}/v1/chat/completions",
            api_key="test-key",
        )
        engine, _ = _make_engine(tmp_path, mode="tiered", system_one=jev, llm_judge=llm)

        probs = engine.assert_grounded(
            actual="Order #4821 requires manager approval. Refund is pending review.",
            evidence="Tool result: order #4821 flagged for manager approval.",
            mode="hybrid",
        )
        assert len(probs) == 2
        # 1 LLM claim extraction + 1 batched Jev Noul request
        assert [path for path, _ in mock_http_server.requests] == [
            "/v1/chat/completions",
            "/v1/systemone",
        ]


class TestGuardrailsAndMissingKeyPolicies:
    """Validate budget cap enforcement and missing_key_policy ('skip' | 'fallback_local' | 'fail')."""

    def test_missing_key_policies(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
        jev = HTTPSystemOneBackend(provider="typesafe", model="jev-1.13")

        # Policy: skip
        eng_skip, _ = _make_engine(tmp_path, system_one=jev, missing_key_policy="skip")
        with pytest.raises(pytest.skip.Exception):
            eng_skip.holds("Refund approved", "Refund was approved")

        # Policy: fail
        eng_fail, _ = _make_engine(tmp_path, system_one=jev, missing_key_policy="fail")
        with pytest.raises(BackendUnavailableError, match="TYPESAFE_API_KEY"):
            eng_fail.holds("Refund approved", "Refund was approved")

        # Policy: fallback_local -> transparently runs local NLI!
        eng_fb, reporter = _make_engine(
            tmp_path, system_one=jev, missing_key_policy="fallback_local"
        )
        p = eng_fb.holds("Refund approved", "Refund was approved")
        assert p >= 0.80
        assert reporter.records[-1].tier == "local_nli"

    def test_budget_circuit_breaker_stops_excessive_spend(self, tmp_path: Path) -> None:
        expensive_jev = CallableSystemOneBackend(
            lambda req: SystemOneResponse(
                nouls={q.id: NoulAnswer(0.95) for q in req.nouls},
                choices={c.id: ChoiceAnswer("a", {"a": 1.0}, 1.0) for c in req.choices},
                scores={s.id: ScoreAnswer(2.0, {2: 1.0}, 1.0) for s in req.scores},
                model="expensive-mock",
                cost_usd=0.04,
            )
        )
        expensive_llm = CallableLLMJudgeBackend(
            lambda a, c, s, ctx: JudgeVerdict(
                passed=True, score=0.95, rationale="ok", model="mock-llm", cost_usd=0.05
            )
        )
        engine, _ = _make_engine(
            tmp_path,
            system_one=expensive_jev,
            llm_judge=expensive_llm,
            max_cost_usd=0.05,
        )

        # First call ($0.04) succeeds within $0.05 cap
        engine.holds("Hello world", "Is a greeting")

        # Second call pushes spend to $0.09 > $0.05 -> BudgetExceededError!
        with pytest.raises(BudgetExceededError):
            engine.assert_rubric("Hello world", "Is a polite greeting")
