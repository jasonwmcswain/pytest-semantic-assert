"""Cookbook: Evaluating multi-step AI agents (JSON payloads, tool trajectories, and pass@k trials).

Run with:
    pytest examples/cookbook_agent_trajectory.py -v --semantic-report
"""

from __future__ import annotations

import pytest
from pytest_semantic_assert.backends.base import NLIScores
from pytest_semantic_assert.backends.nli import CallableNLIBackend


def test_agent_structured_output_and_trajectory(semantic) -> None:
    """Validate tool-call ordering, loop prevention, semantic args, and groundedness."""
    sem = semantic.with_backends(
        nli_backend=CallableNLIBackend(
            lambda p, h: NLIScores(
                entailment=0.90, neutral=0.06, contradiction=0.04, model="demo-nli"
            )
        )
    )

    agent_trace = [
        {
            "tool": "lookup_order",
            "args": {"order_id": "4821", "reason": "Verify refund eligibility"},
            "output": {"order_id": "4821", "amount": 149.00, "requires_manager": True},
        },
        {
            "tool": "request_manager_approval",
            "args": {"order_id": "4821", "summary": "Customer requested refund above $100 limit"},
            "output": {"ticket_id": "MGR-902", "status": "pending"},
        },
    ]

    final_reply = (
        "I have submitted your order #4821 refund for manager approval under ticket MGR-902."
    )

    # 1. Mixed exact + semantic JSON assertion
    sem.assert_json(
        {"ticket": "MGR-902", "status": "pending", "message": final_reply},
        {
            "ticket": "MGR-902",
            "status": "pending",
            "message": sem.like("Refund submitted for manager approval", threshold=0.55),
        },
    )

    # 2. Trajectory invariant checks (ordering, forbidden tools, loop detection, groundedness)
    sem.assert_trajectory(
        agent_trace,
        required_tools=["lookup_order", "request_manager_approval"],
        forbidden_tools=["issue_direct_refund", "delete_order"],
        expected_order=["lookup_order", "request_manager_approval"],
        order_mode="strict",
        max_steps=5,
        max_repeated_tool_calls=1,
        arg_matchers={
            "lookup_order": {
                "order_id": "4821",
                "reason": sem.like("Check refund policy eligibility", threshold=0.50),
            }
        },
        final_output=final_reply,
        grounded_in_tool_outputs=True,
        grounding_mode="local",
    )


@pytest.mark.semantic_trials(k=3, min_pass_rate=0.66)
def test_stochastic_agent_reliability(semantic) -> None:
    """Run an agent scenario across k=3 trials and require >= 66% pass rate."""
    assert "Order #4821" in "Order #4821 submitted for review."
