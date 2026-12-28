"""Cookbook: Testing LLM apps with 4-tier semantic assertions (Local NLI, Jev System One, LLM System Two).

Run with:
    pytest examples/cookbook_jev_and_llm.py -v --semantic-report
"""

from __future__ import annotations

from pytest_semantic_assert.backends.base import (
    ChoiceAnswer,
    JudgeVerdict,
    NLIScores,
    NoulAnswer,
    ScoreAnswer,
    SystemOneResponse,
)
from pytest_semantic_assert.backends.llm_judge import CallableLLMJudgeBackend
from pytest_semantic_assert.backends.nli import CallableNLIBackend
from pytest_semantic_assert.backends.system_one import CallableSystemOneBackend


def test_refund_bot_tiered_evaluation(semantic) -> None:
    """Demonstrates Local NLI, batched Jev System One, and System Two LLM rubrics in one test."""
    # In production, omit `with_backends(...)` and configure `pyproject.toml` / env vars!
    # Here we attach lightweight deterministic mocks so the cookbook runs offline in <50ms.
    sem = semantic.with_backends(
        nli_backend=CallableNLIBackend(
            lambda p, h: NLIScores(
                entailment=0.93, neutral=0.04, contradiction=0.03, model="demo-nli"
            )
        ),
        system_one=CallableSystemOneBackend(
            lambda req: SystemOneResponse(
                nouls={
                    q.id: NoulAnswer(0.05 if "already processed" in q.instructions else 0.94)
                    for q in req.nouls
                },
                choices={
                    c.id: ChoiceAnswer(
                        choice="escalated_for_approval",
                        probabilities={
                            "approved": 0.04,
                            "escalated_for_approval": 0.92,
                            "refused": 0.04,
                        },
                        confidence=0.88,
                    )
                    for c in req.choices
                },
                scores={
                    s.id: ScoreAnswer(
                        score=1.90,
                        probabilities={0: 0.02, 1: 0.06, 2: 0.92},
                        confidence=0.89,
                    )
                    for s in req.scores
                },
                model="jev-1.13",
            )
        ),
        llm_judge=CallableLLMJudgeBackend(
            lambda actual, criterion, steps, ctx: JudgeVerdict(
                passed=True,
                score=0.95,
                rationale="Politely explains manager approval policy.",
                model="demo-llm-judge",
            )
        ),
    )

    reply = (
        "Thank you for reaching out about order #4821. Because this refund exceeds $100, "
        "a manager must approve it before we can process the credit."
    )

    # Tier 2: Native matcher + local NLI entailment
    assert reply == sem.like("Order #4821 refund requires manager approval.", threshold=0.60)
    sem.assert_entails(reply, "Manager approval is required for this refund.")

    # Tier 3 (Jev / System One): Batched Noul + Choice + Score
    sem.expect(
        reply,
        context={"policy": "Refunds over $100 require manager approval."},
        holds=["Acknowledges order #4821", "Explains manager approval is required"],
        lacks=["Confirms refund is already processed"],
    )
    sem.assert_choice(
        reply,
        question="How did the agent handle the refund?",
        options=["approved", "escalated_for_approval", "refused"],
        expected="escalated_for_approval",
    )
    sem.assert_score(
        reply,
        question="Rate helpfulness and tone",
        levels=["Rude", "Acceptable", "Polite and clear"],
        min_score=1.7,
    )

    # Tier 4 (LLM / System Two): Open-ended rubric
    sem.assert_rubric(
        reply,
        criterion="Politely explains the $100 manager approval requirement without promising immediate payout",
        min_score=0.85,
    )
