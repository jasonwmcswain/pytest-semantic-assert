"""Comprehensive Phase 3 (v0.4.0) tests: matchers, semantic JSON, agent trajectories, and stochastic trials."""

from __future__ import annotations

import numpy as np
import pytest
from pytest_semantic_assert import (
    ToolCall,
    Trajectory,
    assert_semantic_json,
    assert_trajectory,
    run_trials,
)
from pytest_semantic_assert.backends.base import NLIScores, NoulAnswer, SystemOneResponse
from pytest_semantic_assert.backends.nli import CallableNLIBackend
from pytest_semantic_assert.backends.system_one import CallableSystemOneBackend
from pytest_semantic_assert.config import Configuration
from pytest_semantic_assert.embeddings import EmbeddingManager
from pytest_semantic_assert.plugin import SemanticFixture, pytest_assertrepr_compare
from pytest_semantic_assert.reporting import SemanticReporter


class _KeywordEmbeddingBackend:
    VOCAB = [
        "policy",
        "approved",
        "refund",
        "order",
        "weather",
        "sunny",
        "database",
        "secret",
        "done",
        "success",
    ]

    @property
    def model_name(self) -> str:
        return "keyword-embed"

    def encode(self, texts: list[str]) -> list[np.ndarray]:
        return [
            np.array(
                [1.0 if w in t.lower() else 0.0 for w in self.VOCAB] + [0.05], dtype=np.float32
            )
            for t in texts
        ]


def _build_fixture() -> SemanticFixture:
    cfg = Configuration(cache_dir="memory", threshold=0.80)
    manager = EmbeddingManager(cfg, backend=_KeywordEmbeddingBackend())
    nli = CallableNLIBackend(
        lambda p, h: NLIScores(
            entailment=0.92 if "approved" in p.lower() and "not" not in p.lower() else 0.08,
            neutral=0.05,
            contradiction=0.03 if "not" not in p.lower() else 0.88,
            model="mock-nli",
        )
    )
    jev = CallableSystemOneBackend(
        lambda req: SystemOneResponse(
            nouls={
                q.id: NoulAnswer(0.94 if "manager" in str(req.state).lower() else 0.10)
                for q in req.nouls
            },
            model="mock-jev",
        )
    )
    return SemanticFixture(
        config=cfg,
        embedding_manager=manager,
        nli_backend=nli,
        reporter=SemanticReporter(),
        test_id="test_phase3",
        system_one=jev,
    )


class TestMatchersAndSemanticJSON:
    """Verify pytest.approx-style matchers, pytest_assertrepr_compare, and recursive assert_semantic_json."""

    def test_native_assert_matchers_and_repr_diff(self) -> None:
        sem = _build_fixture()

        assert "Refund approved within policy" == sem.like("Refund policy approved", threshold=0.80)
        assert "Refund approved for order" == sem.entailing("Refund approved")
        assert "Manager reviewed this order" == sem.holding("Mentions manager review")
        assert "Operation done with success" == sem.any_of(["Weather sunny", "Done with success"])

        failing_matcher = sem.like("Weather is sunny", threshold=0.90)
        assert ("Refund approved for order" == failing_matcher) is False
        diff_lines = pytest_assertrepr_compare(None, "==", "Refund approved for order", failing_matcher)  # type: ignore[arg-type]
        assert diff_lines is not None
        assert any("Semantic matcher failed" in line for line in diff_lines)

    def test_assert_semantic_json_mixed_exact_and_semantic(self) -> None:
        sem = _build_fixture()

        payload = {
            "status": "approved",
            "amount": 42.50,
            "reason": "Order refund approved under policy",
            "notes": "Manager signed off cleanly",
            "items": [{"id": 1, "summary": "Refund approved"}],
        }

        sem.assert_json(
            payload,
            {
                "status": "approved",
                "amount": 42.50,
                "reason": sem.like("Refund policy approved for order", threshold=0.85),
                "notes": sem.holding("Manager reviewed"),
                "items": [{"id": 1, "summary": sem.entailing("Refund approved")}],
            },
        )

        # semantic_keys mode compares listed keys semantically without wrapper matchers
        assert_semantic_json(
            {"status": "ok", "reason": "Refund approved under policy"},
            {"status": "ok", "reason": "Policy refund approved"},
            threshold=0.80,
            semantic_keys=["reason"],
            fixture=sem,
        )

        # Verify JSONPath mismatch diagnostics on failure
        with pytest.raises(AssertionError, match=r"\$\.amount"):
            sem.assert_json(
                {"status": "approved", "amount": 99.00, "reason": "Refund policy approved"},
                {
                    "status": "approved",
                    "amount": 42.50,
                    "reason": sem.like("Refund policy approved"),
                },
            )


class TestAgentTrajectoryAssertions:
    """Verify deterministic tool checks, loop detection, semantic args, OpenAI adapters, and groundedness."""

    def test_trajectory_ordering_forbidden_loops_and_semantic_args(self) -> None:
        sem = _build_fixture()

        raw_trace = [
            {
                "tool": "lookup_order",
                "args": {"order_id": "4821", "note": "Check refund policy for order"},
                "output": {"order_id": "4821", "status": "approved", "manager": True},
            },
            {
                "tool": "send_reply",
                "args": {"body": "Your order refund was approved under policy"},
                "output": "sent",
            },
        ]

        traj = sem.assert_trajectory(
            raw_trace,
            required_tools=["lookup_order", "send_reply"],
            forbidden_tools=["delete_database"],
            expected_order=["lookup_order", "send_reply"],
            order_mode="strict",
            max_steps=4,
            max_repeated_tool_calls=1,
            arg_matchers={
                "lookup_order": {
                    "order_id": "4821",
                    "note": sem.like("Order refund policy check", threshold=0.80),
                }
            },
            final_output="Your refund for order 4821 was approved by manager.",
            grounded_in_tool_outputs=True,
            grounding_mode="local",
        )
        assert len(traj.steps) == 2

    def test_trajectory_catches_forbidden_tool_and_infinite_loop(self) -> None:
        looping_trace = Trajectory(
            steps=[
                ToolCall("search", {"q": "status"}),
                ToolCall("search", {"q": "status"}),
                ToolCall("search", {"q": "status"}),
                ToolCall("drop_table", {"table": "users"}),
            ]
        )

        with pytest.raises(AssertionError) as exc_info:
            assert_trajectory(
                looping_trace,
                forbidden_tools=["drop_table"],
                max_steps=3,
                max_repeated_tool_calls=2,
            )

        msg = str(exc_info.value)
        assert "Forbidden tool(s) invoked" in msg
        assert "Step limit exceeded" in msg
        assert "Agent tool-call loop detected" in msg

    def test_trajectory_adapts_openai_message_format(self) -> None:
        openai_messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "get_weather", "arguments": '{"city": "Seattle"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 70F"},
            {"role": "assistant", "content": "Seattle is sunny and 70F."},
        ]
        traj = Trajectory.from_raw(openai_messages)
        assert traj.tool_names == ["get_weather"]
        assert traj.steps[0].args == {"city": "Seattle"}
        assert traj.steps[0].output == "Sunny, 70F"
        assert traj.final_output == "Seattle is sunny and 70F."


class TestStochasticTrials:
    """Verify run_trials and @pytest.mark.semantic_trials for pass@k, pass^k, and min_pass_rate."""

    def test_run_trials_pass_rate_pass_at_k_and_pass_pow_k(self) -> None:
        attempts = {"n": 0}

        def flaky_agent() -> None:
            attempts["n"] += 1
            if attempts["n"] == 2:
                raise AssertionError("Transient tool hallucination")

        summary = run_trials(flaky_agent, k=5, min_pass_rate=0.80, mode="pass_rate")
        assert summary.passes == 4
        assert summary.failures == 1
        assert summary.pass_rate == 0.80
        assert summary.pass_at_k is True
        assert summary.pass_pow_k is False

        # pass^k requires ALL trials to pass -> fails when 1 fails
        attempts["n"] = 0
        with pytest.raises(AssertionError, match=r"pass\^3: False"):
            run_trials(flaky_agent, k=3, mode="pass_pow_k")

        # pass@k requires at least 1 success -> passes even if first fails
        attempts["n"] = 0
        s_at_k = run_trials(flaky_agent, k=3, mode="pass_at_k")
        assert s_at_k.pass_at_k is True

    @pytest.mark.semantic_trials(k=4, min_pass_rate=0.75)
    def test_semantic_trials_marker_sync(self) -> None:
        # Uses a class-level counter to verify marker executes 4 times and passes at 3/4 (75%)
        count = getattr(self, "_sync_trial_count", 0) + 1
        self._sync_trial_count = count
        if count == 2:
            raise AssertionError("Simulated 1-in-4 stochastic failure")

    @pytest.mark.semantic_trials(k=3, mode="pass_at_k")
    async def test_semantic_trials_marker_async(self) -> None:
        count = getattr(self, "_async_trial_count", 0) + 1
        self._async_trial_count = count
        if count == 1:
            raise AssertionError("First async trial missed")
