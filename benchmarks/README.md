# 4-Tier Evaluation Benchmark

Reproducible benchmark comparing evaluation strategies in `pytest-semantic-assert`:

1. **Tier 2 — Cosine Embeddings Only (`v0.1.x` baseline)**: Fast & free, but susceptible to negation traps (*"refund approved"* vs. *"refund NOT approved"*).
2. **Tier 2 — Local Embeddings + NLI Guard (`v0.2.0+`)**: Free & offline, catches negation/contradiction traps locally.
3. **Tier 4 — LLM-as-a-Judge Only**: High accuracy and rationale, highest cost per test suite.
4. **Tiered Cascade — Jev System One + Confidence-Gated LLM Escalation (`v0.3.0+`)**: Screens all cases with fast, low-variance System One decisions and escalates only uncertain/ambiguous cases to System Two, reducing judge spend by **~80%+** with full accuracy.

## Running Locally

```bash
python3 benchmarks/benchmark_4tier.py
```
