# Migration Guide: `v0.1.x` → `v1.0.0`

`pytest-semantic-assert` `v1.0.0` is **100% backward compatible** with `v0.1.x` standalone assertion calls (`assert_semantically_similar`, `assert_semantically_similar_to_any`, and their `*_async` counterparts). Existing tests continue to work without modification.

---

## What Changed & How to Upgrade

### 1. Cache Format Upgrade (`pickle` → `.npy` + SQLite WAL)
- **Before (`v0.1.x`)**: Embeddings were stored as `.pkl` files in `.pytest-semantic-cache/`.
- **Now (`v1.0.0`)**: Embeddings are stored as safe NumPy `.npy` files (`allow_pickle=False`), and NLI / Jev / LLM verdicts are stored in `.pytest-semantic-cache/verdicts.sqlite3`.
- **Action**: Clear any legacy `.pytest-semantic-cache/*.pkl` directory once (`rm -rf .pytest-semantic-cache/`). The cache will repopulate automatically on the next run.

### 2. Adopt the `semantic` Pytest Fixture (Recommended)
While standalone imports still work, using the `semantic` fixture unlocks live CLI overrides, telemetry reporting (`--semantic-report` / `--semantic-json-report`), Jev System One, LLM System Two, matchers, and trajectory checks:

```python
# v0.1.x style (still supported)
from pytest_semantic_assert import assert_semantically_similar

def test_greeting():
    assert_semantically_similar(reply, "Hello! How can I help?", threshold=0.85)

# v1.0.0 recommended style
def test_greeting(semantic):
    assert reply == semantic.like("Hello! How can I help?", threshold=0.85)
```

### 3. Fix Negation Blindness with Local NLI
Pure cosine similarity scores `"Refund approved"` and `"Refund NOT approved"` above `0.85`. Upgrade sensitive tests with `check_contradiction=True` or NLI assertions:

```python
def test_refund_policy(semantic):
    semantic.assert_similar(reply, "Refund approved", check_contradiction=True)
    semantic.assert_entails(reply, "Your refund has been approved")
    semantic.assert_not_contradicts(reply, "Refunds over $100 require manager approval")
```

### 4. Fix Long-Text Silent Truncation
For responses longer than ~200 words (256 tokens), use `semantic.assert_contains(long_reply, expected_fact)` instead of comparing the full string against a short sentence.

### 5. Add Jev System One + LLM System Two Tiers
Configure `pyproject.toml` or `pytest.ini` to run fast batched `semantic.expect(...)` checks with optional LLM failure rationales (`--semantic-explain-failures`) and spend caps (`--semantic-max-cost=1.00`):

```toml
[tool.pytest.ini_options]
semantic_assert_mode = "tiered"
semantic_assert_jev_provider = "typesafe"   # or "openrouter" or "http" (local Ollaya/Laya)
semantic_assert_llm_provider = "openai"     # or "anthropic" | "ollama" | "litellm"
semantic_assert_explain_failures = true
semantic_assert_max_cost = "1.00"
semantic_assert_missing_key_policy = "skip" # "skip" | "fallback_local" | "fail"
```

### 6. Agentic Testing Primitives
- **Mixed JSON**: `semantic.assert_json(payload, {"status": "ok", "reason": semantic.like("Within policy")})`
- **Trajectories**: `semantic.assert_trajectory(trace, required_tools=[...], max_repeated_tool_calls=1, grounded_in_tool_outputs=True)`
- **Stochastic Reliability**: `@pytest.mark.semantic_trials(k=5, min_pass_rate=0.8)`
- **Golden Snapshots**: `semantic_snapshot.assert_match(reply, max_drift=0.05)`
