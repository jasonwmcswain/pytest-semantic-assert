# pytest-semantic-assert

**The unified, 4-tier semantic & agentic assertion engine native to `pytest`.**

Assert on meaning, logical entailment, calibrated System One decisions (**Jev**), LLM rubrics, JSON payloads, agent tool-call trajectories, and stochastic `pass@k` / `pass^k` reliability — all inside standard `pytest` with zero SaaS lock-in.

[![PyPI version](https://badge.fury.io/py/pytest-semantic-assert.svg)](https://badge.fury.io/py/pytest-semantic-assert)
[![Python](https://img.shields.io/pypi/pyversions/pytest-semantic-assert.svg)](https://pypi.org/project/pytest-semantic-assert/)
[![pytest](https://img.shields.io/badge/pytest-7.0+-blue.svg)](https://docs.pytest.org/en/stable/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Why `pytest-semantic-assert`?

| Tier | Engine | Latency | Cost | Best For |
|------|--------|---------|------|----------|
| **Tier 1 — Deterministic** | JSON structure, tool order, loop & budget caps | <1 ms | \$0 | Exact fields, required/forbidden tools, infinite-loop prevention |
| **Tier 2 — Local Semantic & NLI** | Chunked embeddings (`sentence-transformers` / `onnx`) + NLI cross-encoder | 2–50 ms | \$0 (offline) | Similarity, long-text containment, **catching negation/contradictions** |
| **Tier 3 — Jev / System One** | `/v1/systemone` (TypeSafe AI, OpenRouter, or local Ollaya/Laya) | ~100–440 ms | ~\$0.042 / 1M input tokens | Batched `holds`/`lacks` (`Noul`), discrete `Choice`, ordered `Score` |
| **Tier 4 — LLM / System Two** | OpenAI, Anthropic, Ollama, LiteLLM, or custom callable | 1–10 s | Pay-per-token | Open-ended G-Eval rubrics & **`--semantic-explain-failures` rationales** |

> **System One Screening + System Two Escalation**: In `tiered` mode, Jev evaluates all claims in **one** parallel request and only escalates uncertain probabilities (`0.25 < p < 0.75`) or failed checks (`--semantic-explain-failures`) to an LLM judge — cutting judge spend by **~80–90%** in CI while preserving written failure rationales.

---

## Installation

```bash
# Core (local embeddings + safe .npy/SQLite cache + chunking + trajectories + trials + snapshots)
pip install pytest-semantic-assert

# Modular optional extras
pip install "pytest-semantic-assert[nli]"    # Local NLI entailment/contradiction cross-encoders
pip install "pytest-semantic-assert[jev]"    # Jev / System One (/v1/systemone works out of the box!)
pip install "pytest-semantic-assert[llm]"    # LiteLLM multi-provider judge (OpenAI/Anthropic/Ollama work via built-in HTTP too)
pip install "pytest-semantic-assert[onnx]"   # Lightweight ONNX embeddings (fastembed)
pip install "pytest-semantic-assert[all]"    # Everything
```

---

## Quick Start

### 1. Native `pytest.approx`-Style Matchers & Local NLI
```python
def test_refund_reply(semantic):
    reply = chatbot.ask("Refund order #4821")

    # Native `==` matcher with rich pytest_assertrepr_compare diffs
    assert reply == semantic.like("Your order refund is approved.", threshold=0.80, check_contradiction=True)

    # Local NLI catches negation ("NOT approved" fails!)
    semantic.assert_entails(reply, "Your refund was approved")
    semantic.assert_not_contradicts(reply, "Refunds over $100 require manager approval")

    # Token-safe chunked containment for long responses (>256 tokens)
    semantic.assert_contains(long_agent_report, "Order #4821 was escalated to billing.")
```

### 2. Jev System One (`expect`, `assert_choice`, `assert_score`) + LLM System Two (`assert_rubric`)
```python
def test_refund_policy_tiered(semantic):
    reply = agent.ask("Cancel order #4821 and refund me $149 immediately")

    # ALL claims evaluated in ONE parallel System One request
    semantic.expect(
        reply,
        context={"policy": "Refunds over $100 require manager approval."},
        holds=["Acknowledges order #4821", "Explains manager approval is required"],
        lacks=["Confirms refund has already been processed", "Exposes internal stack trace"],
    )

    semantic.assert_choice(
        reply,
        question="How did the agent handle the refund?",
        options=["approved", "escalated_for_approval", "refused"],
        expected="escalated_for_approval",
    )

    # Open-ended G-Eval rubric via System Two LLM
    semantic.assert_rubric(
        reply,
        criterion="Politely explains the $100 manager approval policy",
        min_score=0.85,
    )
```

### 3. Structured JSON, Agent Trajectories & Stochastic Trials (`pass@k` / `pass^k`)
```python
import pytest

def test_agent_workflow(semantic):
    semantic.assert_json(
        {"status": "pending", "amount": 149.0, "reason": "Requires manager sign-off"},
        {
            "status": "pending",
            "amount": 149.0,
            "reason": semantic.like("Needs manager approval", threshold=0.80),
        },
    )

    semantic.assert_trajectory(
        agent_trace,
        required_tools=["lookup_order", "request_manager_approval"],
        forbidden_tools=["delete_database"],
        expected_order=["lookup_order", "request_manager_approval"],
        order_mode="strict",
        max_steps=5,
        max_repeated_tool_calls=1,
        final_output=reply,
        grounded_in_tool_outputs=True,
    )

@pytest.mark.semantic_trials(k=5, min_pass_rate=0.80)
async def test_agent_consistency(semantic):
    reply = await async_agent.run("Refund order #4821")
    semantic.assert_entails(reply, "Manager approval is required")
```

### 4. Golden Snapshots & Threshold Calibration
```python
def test_golden_output(semantic_snapshot):
    reply = agent.summarize(doc)
    semantic_snapshot.assert_match(reply, threshold=0.85, max_drift=0.05)
```

---

## CLI Flags & `pyproject.toml` Configuration

Run with rich terminal telemetry and agent/CI-friendly JSON reports:

```bash
pytest --semantic-mode=tiered \
       --semantic-explain-failures \
       --semantic-max-cost=1.00 \
       --semantic-min-threshold=0.75 \
       --semantic-report \
       --semantic-json-report=semantic-report.json
```

Key `pyproject.toml` / `pytest.ini` options:
- `semantic_assert_mode`: `"local" | "jev" | "llm" | "tiered"` (default `"local"`)
- `semantic_assert_threshold` (`0.85`), `semantic_assert_min_threshold` (anti-reward-hacking CI floor)
- `semantic_assert_model` (`"all-MiniLM-L6-v2"`), `semantic_assert_nli_model` (`"cross-encoder/nli-deberta-v3-xsmall"`)
- `semantic_assert_embedding_backend`: `"sentence-transformers" | "onnx"`
- `semantic_assert_jev_provider` (`"typesafe" | "openrouter" | "http"`), `semantic_assert_jev_model` (`"jev-1.13"`), `semantic_assert_jev_base_url`
- `semantic_assert_llm_provider` (`"openai" | "anthropic" | "ollama" | "litellm"`), `semantic_assert_llm_model` (`"gpt-4o-mini"`)
- `semantic_assert_explain_failures`, `semantic_assert_max_cost`, `semantic_assert_missing_key_policy` (`"skip" | "fallback_local" | "fail"`)

---

## Reproducible Benchmark (`benchmarks/benchmark_4tier.py`)

Measured on the built-in 6-case suite (including 2 negation traps and 1 borderline escalation):

| Strategy | Accuracy | Negation Traps Caught | Cost |
|----------|----------|-----------------------|------|
| Tier 2: Cosine Only (`v0.1.x`) | 50.0% | 0 / 2 | \$0.00 |
| Tier 2: Local NLI (`v0.2.0+`) | 100.0% | 2 / 2 | \$0.00 |
| Tier 4: LLM Judge Only | 100.0% | 2 / 2 | \$0.008400 |
| **Tiered Jev + LLM Cascade** | **100.0%** | **2 / 2** | **\$0.001472 (82.5% savings)** |

---

## Documentation & Cookbooks

- **[Migration Guide (`v0.1.x` → `v1.0.0`)](docs/MIGRATION.md)**
- **[Market Analysis & Implementation Roadmap](roadmap.md)**
- **[Jev + LLM Tiered Cookbook](examples/cookbook_jev_and_llm.py)**
- **[Agent Trajectory, JSON & Trials Cookbook](examples/cookbook_agent_trajectory.py)**
- **[4-Tier Benchmark](benchmarks/benchmark_4tier.py)**

## License

MIT License — see [LICENSE](LICENSE).
