# `pytest-semantic-assert` — Market Analysis & Implementation Roadmap

**Role:** Technical Program Manager (TPM)  
**Document Version:** 1.0  
**Date:** December 2026  
**Baseline Release:** `v0.1.8`  
**Target North Star:** `v1.0.0` — The Unified, 4-Tier Semantic & Agentic Assertion Engine for `pytest`

---

## 1. Executive Summary

`pytest-semantic-assert` (`v0.1.8`) established a clean, local-first foundation for embedding-based semantic similarity assertions inside `pytest` (`all-MiniLM-L6-v2`, cosine similarity, disk caching, `pytest-xdist` file locking, async wrappers).

However, between 2025 and late 2026 the LLM and AI-agent testing market underwent two structural shifts:
1. **Multi-step AI agents replaced simple chatbots as the primary workload**: Single-turn string similarity fails catastrophically on negation (*"refund approved"* vs. *"refund NOT approved"*), long agent traces (>256-token silent truncation), structured JSON tool calls, multi-step trajectories, and compounding non-determinism (`pass@k` vs. `pass^k`).
2. **System One decision models (TypeSafe AI's Jev & open `/v1/systemone` servers) reshaped evaluation economics**: Typed probabilistic decision models (`Noul`, `Choice`, `Score`) evaluate batched semantic assertions **5×–194× faster**, **~100× cheaper** (~\$0.042/1M input tokens, \$0 output tokens), and with **92–913× lower variance** than generative LLM judges — but cannot produce written rationales on failures.
3. **Autonomous coding agents are now primary test runners**: Coding agents (Claude Code, Codex, Cursor, Antigravity, CI repair bots) execute `pytest` in tight inner loops and require fast local feedback, machine-readable JSON reports, and **anti-reward-hacking** diagnostics.

### Strategic Positioning
Rather than remaining a narrow cosine-similarity wrapper or competing head-on with heavyweight SaaS-backed frameworks like DeepEval, `pytest-semantic-assert` will evolve into **the lightweight, zero-lock-in, 4-tier evaluation engine native to `pytest`**:

> **Tier 1 (Deterministic)** → **Tier 2 (Local Embeddings & NLI)** → **Tier 3 (Jev / System One Decision Engine)** → **Tier 4 (LLM / System Two Judge & Failure Rationale)**

This roadmap defines the complete market analysis, target architecture, phased execution plan (`v0.2.0` → `v1.0.0`), validation gates, risk register, and go-to-market KPIs.

---

## 2. Complete Market Analysis

### 2.1 Macro Market Sizing & Demand Signals (2025–2026)

| Metric / Signal | 2025–2026 Data Point | Source / Implication |
|-----------------|----------------------|----------------------|
| **AI Agent Testing & Validation Market** | **\$820.3M** (2025) → projected **\$5.63B** by 2035 (**21.2% CAGR**); North America 37.2% share | Market.us (Oct 2026) — Rapidly expanding dedicated budget for pre-release agent verification |
| **Enterprise Agentic AI Market** | **\$3.67B** (2025) → pace for **\$24.5B** by 2030 | Keyhole Software (2026) — Underlying application surface growing ~6.7× |
| **Agents in Production** | **57.3%** of organizations running AI agents in production (up from 51% prior year); **88%** organizational AI adoption | LangChain State of AI Agents / Stanford HAI Index (2026) |
| **#1 Production Blocker** | **Output quality (32.9%)**, followed by latency & security | LangChain (2026) — Reliability/evals are the primary bottleneck to shipping |
| **Multi-Model Portfolios** | **78%** of companies use 2+ LLM families; share using 3+ jumped from 36% to **59%** in 3 months | Databricks (2026) — Drives acute demand for model-agnostic regression suites in CI |
| **Category Pull Proof** | DeepEval reached **~17k–18.4k GitHub stars** and **8M+ monthly PyPI downloads** (July 2026), adding a coding-agent local harness in DeepEval 4.0 and `JevEval` in Dec 2026 | Confident AI / Morph (2026) — Validates massive Python developer demand for pytest-style AI evals |

### 2.2 Target Customer Segments & Personas

| Segment | Primary Persona | Core Jobs-To-Be-Done (JTBD) | Current Pain Points | Value Prop of `pytest-semantic-assert` |
|---------|-----------------|-----------------------------|---------------------|----------------------------------------|
| **1. AI Application Developers** | Python backend / full-stack engineer shipping LLM features | Gate prompt, RAG, and model swaps in existing `pytest` CI without learning a new platform | Brittle regexes, heavy DeepEval dependency trees (30+ deps), slow/costly LLM-judge tests | Drop-in `semantic` fixture, `pytest.approx`-style matchers, fast local + cached checks |
| **2. AI Agent Engineering Teams** | Staff ML/AI engineer building tool-using multi-step agents | Verify tool-call trajectories, groundedness against tool outputs, policy compliance, and `pass^k` reliability | Pure cosine misses negations/trajectories; LLM judges cost \$20–\$100+/CI day and flake across runs | Tiered NLI + Jev (`Noul`/`Choice`/`Score`) + trajectory & stochastic trial markers + hard cost caps |
| **3. Autonomous Coding Agents & Agentic CI** | Coding agents (Claude Code, Codex, Antigravity, Cursor) running `pytest` loops | Run 10–30 fast verification cycles per PR; parse failure causes to self-repair prompts/code | Slow judge latency breaks inner loop; vague hints trigger threshold-lowering reward hacking | Sub-50ms local tier, `--semantic-json-report`, `--semantic-explain-failures`, anti-reward-hacking diagnostics |
| **4. Regulated / Air-Gapped Enterprises** | QE / Platform leads in fintech, healthcare, defense | Enforce deterministic, privacy-preserving regression gates with zero test data leaving VPC | SaaS eval platforms & third-party LLM APIs fail security/compliance review | 100% local embeddings + NLI + support for self-hosted `/v1/systemone` (Ollaya/Laya) and local Ollama |

### 2.3 Competitive Landscape Matrix

#### A. Pytest-Native Plugins (Direct Competitors)

| Competitor | Evaluation Tier(s) | Core Strengths | Key Weaknesses / Gaps |
|------------|-------------------|----------------|-----------------------|
| **`pytest-jev`** (`allebee/pytest-jev`) | Tier 3 (TypeSafe Jev only) | Fast batched `holds`/`lacks`/`expect`, `choice`, `score`; `.pytest_cache` integration; ~5× faster & ~110× cheaper than Claude Sonnet. | **No offline/local fallback**; **no written failure rationale**; vendor-tied to TypeSafe API; no trajectory or stochastic trial primitives. |
| **`pytest-eval`** (`doganarif/pytest-eval`) | Tier 2 (Embeddings) + Tier 4 (LiteLLM) | Clean `ai` fixture; RAG/toxicity/JSON/snapshot checks; TUI score bars & cost tracking; low dependency count. | No System One (Jev) tier; no local NLI negation guard; no multi-step agent trajectory or `pass^k` trials. |
| **`pytest-llm-assert`** (`sbroenne/pytest-llm-assert`) | Tier 4 (Pydantic AI LLM judge) | Type-safe Pydantic verdicts, token & reasoning introspection, judge comparison. | Every check pays LLM latency + token cost; stochastic without aggressive caching; no local/Jev screening. |
| **`assertllm`** (`bahadiraraz/LLMTest`) | Tier 1 (Deterministic only) | 22+ fast deterministic checks (regex, JSON schema, latency/cost limits, tool calls, loop detection). | Cannot evaluate natural-language meaning, entailment, or rubrics. |
| **`pytest-evals`** (`AlmogBaku/pytest-evals`) | Orchestration only | Two-phase eval collection (`eval_bag`) + aggregate accuracy gating + Jupyter `%%ipytest_eval`. | Ships no semantic, NLI, Jev, or LLM assertion primitives. |
| **`pytest-semantix`** (`labrat-akhona/pytest-semantix`) | Tier 2 (Embeddings) | Semantic assertions + `--semantic-report` CLI summary. | Narrow scope, early stage, shares pure bi-encoder blind spots. |
| **`pydantic-evals[pytest]`** | Tier 1 + Tier 4 + OTel spans | Strong trajectory & dataset evaluation, YAML datasets, CI quality gates, Logfire integration. | Coupled to Pydantic AI / Logfire ecosystem idioms; heavier boilerplate for quick unit tests. |
| **LangSmith Pytest Plugin** | Hosted platform + pytest | Logs pytest runs to LangSmith experiments/datasets. | Requires SaaS account & network; vendor lock-in. |

#### B. Heavyweight Evaluation Platforms (Indirect Competitors)

| Platform | Strengths | Why Teams Still Choose a Pytest Plugin |
|----------|-----------|----------------------------------------|
| **DeepEval** (Confident AI) | 30+ metrics (G-Eval, `JevEval`, RAG, Agent metrics), synthetic datasets, Confident AI cloud dashboard, coding-agent harness. | Heavy dependency tree (30+ packages), custom `deepeval test run` runner friction, cloud telemetry defaults, ~15 lines boilerplate per test. |
| **Promptfoo** | Best-in-class red-teaming, YAML prompt/model matrices, `llm-rubric`. | Node.js/YAML ecosystem — awkward next to Python codebases and `pytest` fixtures/mocks. |
| **Inspect AI** (UK AISI) | Sandboxed execution environments for benchmark grading. | Designed for research/safety benchmarks, not day-to-day application CI. |
| **RAGAS / Opik / Arize Phoenix / Braintrust** | Production trace observability, online evals, RAG research metrics. | Platform overhead; teams still want a fast, zero-infra `pytest` assertion layer in PR CI. |

### 2.4 SWOT Analysis (`pytest-semantic-assert` Baseline `v0.1.8`)

| Strengths (Internal) | Weaknesses (Internal — Verified in Codebase Audit) |
|----------------------|----------------------------------------------------|
| • Clear, memorable PyPI package name (`pytest-semantic-assert`)<br>• Zero external APIs, deterministic local baseline, MIT license<br>• Clean typed codebase (`mypy --strict`), high test coverage, `pytest-xdist` compatibility<br>• Existing async wrappers & SpecKit governance structure | • **Negation/contradiction blindness** of pure bi-encoder cosine similarity<br>• **Silent 256-token truncation** (`all-MiniLM-L6-v2`) despite `max_length=10000`<br>• **No `semantic` fixture, CLI flags, markers, or reporting hooks**; uses `pytest.Config.fromdictargs({}, [])` workaround on every call<br>• **`pickle` disk cache** (security/portability risk) & sequential candidate encoding<br>• **`numpy<2.0.0` cap**, `__version__` drift (`0.1.0` vs `0.1.8`), stale repo URLs<br>• **Reward-hacking hint** (`"Consider lowering threshold"`) hurts coding-agent loops<br>• Heavy PyTorch install footprint (~500MB–2GB+) |

| Opportunities (External) | Threats (External) |
|--------------------------|--------------------|
| • **System 1 + System 2 convergence**: First pytest plugin unifying Local Embeddings/NLI + Jev (`/v1/systemone`) + LLM Judges with confidence-gated escalation & explain-on-failure<br>• **Open `/v1/systemone` wave**: Supporting Ollaya/Laya/local servers unlocks private/offline System One evals<br>• **Agentic CI boom**: Native `assert_trajectory`, `assert_semantic_json`, and `@pytest.mark.semantic_trials` (`pass@k`/`pass^k`)<br>• **Coding-agent verification**: Structured JSON reports + anti-reward-hacking diagnostics | • Fast-moving direct competitors (`pytest-eval`, `pytest-jev`, `pydantic-evals[pytest]`) capturing mindshare<br>• DeepEval's `JevEval` + coding-agent harness absorbing Python eval budgets<br>• API/SDK churn in pre-1.0 `typesafe-sdk` (v0.7.x) and model deprecation across LLM providers<br>• Over-scoping into a bloated framework and losing the "just pytest" simplicity advantage |

### 2.5 Sustainable Competitive Moat
`pytest-semantic-assert` wins by combining **four pillars no single competitor currently delivers together**:
1. **True 4-Tier Cascade in One Fixture**: Deterministic → Local Embeddings/NLI (free/offline) → Jev / System One (100× cheaper, low-variance batched decisions) → LLM / System Two (open rubrics & failure rationales).
2. **Confidence-Gated Escalation + Explain-on-Failure**: Eliminates Jev's #1 weakness (no rationale) while avoiding LLM-judge CI bills on passing tests.
3. **Open-Standard, Zero-Lock-In Backends**: Supports TypeSafe AI, OpenRouter, local `/v1/systemone` (Ollaya/Laya), LiteLLM, OpenAI, Anthropic, Gemini, Ollama, custom callables, and pluggable lightweight embedding backends.
4. **Agent-Native Verification Ergonomics**: Built for evaluating agents (trajectories, groundedness, JSON matchers, `pass@k`/`pass^k`) **and** for being run by coding agents (JSON reports, strict thresholds, diagnostic failure evidence).

---

## 3. Target Technical Architecture

```mermaid
flowchart LR
    A["LLM / Agent Output<br/>+ Context + Trajectory"] --> B["Tier 1: Deterministic<br/>(JSON structure, tool order,<br/>step/loop caps, budgets)"]
    B -->|Pass| C["Tier 2: Local Semantic & NLI<br/>(Chunked embeddings,<br/>NLI entailment/contradiction)"]
    C -->|"Clear Pass / Clear Fail"| R["Result Recorder &<br/>Multi-Tier Cache"]
    C -->|"Borderline Band or<br/>Noul / Choice / Score"| D["Tier 3: Jev / System One<br/>(Batched parallel decisions:<br/>TypeSafe / OpenRouter / /v1/systemone)"]
    D -->|"High-Confidence Pass"| R
    D -->|"Uncertain Band or<br/>--semantic-explain-failures"| E["Tier 4: LLM / System Two<br/>(G-Eval rubrics, claim extraction,<br/>actionable failure rationale)"]
    C -->|"Open Rubric / G-Eval"| E
    E --> R
    R --> O["Pytest Output + Terminal Summary<br/>+ JSON Report + Cost Guardrail"]
```

### Module Architecture Blueprint
```text
pytest_semantic_assert/
├── __init__.py               # Public API exports + importlib.metadata __version__
├── plugin.py                 # Pytest hooks: CLI flags, ini options, `semantic` fixture,
│                             # pytest_assertrepr_compare, terminal summary, JSON report, markers
├── config.py                 # Validated Configuration (ini + CLI + env precedence)
├── cache.py                  # Safe multi-tier cache (SQLite + .npy / JSON verdicts, WAL/locking)
├── reporting.py              # AssertionRecord telemetry, cost tracking, budget guard, TUI & JSON export
├── chunking.py               # Token-aware text chunking & aggregation (max / mean / weighted)
├── similarity.py             # Cosine similarity (raw [-1, 1] + normalized), batch matrix ops
├── backends/
│   ├── base.py               # Protocols: EmbeddingBackend, NLIBackend, SystemOneBackend, LLMJudgeBackend
│   ├── embeddings.py         # SentenceTransformer + lightweight ONNX/FastEmbed + custom callable
│   ├── nli.py                # Local cross-encoder NLI (entailment / neutral / contradiction)
│   ├── system_one.py         # Jev / System One client (HTTP /v1/systemone, TypeSafe, OpenRouter, Ollaya)
│   └── llm_judge.py          # System Two judge (callable, OpenAI/Anthropic/Ollama HTTP, LiteLLM)
├── engine.py                 # 4-Tier SemanticEngine (routing, confidence-gated escalation, explain-on-failure)
├── matchers.py               # pytest.approx-style matchers (semantic.like, holds, entails, contains, any_of)
├── assertions.py             # Sync assertions + backward-compatible standalone functions
├── async_assertions.py       # Async assertions (native async for HTTP backends + to_thread for local)
├── agent.py                  # Trajectory & tool-call assertions + hybrid groundedness
├── trials.py                 # @pytest.mark.semantic_trials (pass@k, pass^k, pass-rate gates)
├── snapshots.py              # semantic_snapshot fixture & drift detection
├── calibration.py            # --semantic-calibrate threshold discovery helper
└── exceptions.py             # Typed exception hierarchy (BudgetExceededError, ModelLoadError, etc.)
```

### Non-Functional Requirements (NFRs)
- **Backward Compatibility**: All `v0.1.x` standalone exports (`assert_semantically_similar`, `assert_semantically_similar_to_any`, and `*_async`) continue working without breaking existing contract tests.
- **Zero-Key Offline Resilience**: Running without Jev or LLM API keys never crashes unexpectedly; governed by `semantic_assert_missing_key_policy` (`skip` | `fallback_local` | `fail`).
- **Security**: Eliminate `pickle` deserialization completely; store vectors in safe binary/NumPy format (`allow_pickle=False`) and verdicts as structured JSON in SQLite with WAL mode.
- **Cost & Determinism Guardrails**: Content-addressed caching across all tiers; hard `--semantic-max-cost` circuit breaker; pinned model versions logged on every verdict.
- **Quality Bar**: `mypy --strict` clean, `ruff` clean, `black` formatted, ≥90% unit/integration coverage on all new modules, Python 3.9–3.13 + NumPy 1.x & 2.x compatible.

---

## 4. Phased Implementation Roadmap

### Overview Timeline

```mermaid
flowchart LR
    P1["Phase 1: v0.2.0<br/>Core Hardening, Fixture,<br/>Chunking & Local NLI<br/>(Weeks 1–3)"] --> P2["Phase 2: v0.3.0<br/>Jev System One + LLM<br/>System Two Tiered Engine<br/>(Weeks 4–6)"]
    P2 --> P3["Phase 3: v0.4.0<br/>Agentic Primitives:<br/>JSON, Trajectory & Trials<br/>(Weeks 7–9)"]
    P3 --> P4["Phase 4: v0.5.0<br/>Snapshots, Calibration<br/>& Pluggable Backends<br/>(Weeks 10–12)"]
    P4 --> P5["Phase 5: v1.0.0 GA<br/>Benchmarks, Docs &<br/>Ecosystem Launch<br/>(Weeks 13–14)"]
```

---

### Phase 1 (`v0.2.0`) — Core Hardening, Pytest-Native Ergonomics, Chunking & Local NLI
**Goal:** Eliminate every technical debt item and semantic blind spot in `v0.1.8` while introducing the first-class `semantic` fixture and reporting foundation.

| Workstream | Deliverables | Key Details |
|------------|--------------|-------------|
| **1.1 Packaging & Hygiene** | Sync `__version__` via `importlib.metadata`; lift `numpy<2.0.0` cap; fix `pyproject.toml` repository/doc URLs & optional dependency groups (`[nli]`, `[jev]`, `[llm]`, `[onnx]`, `[all]`). | Maintain full compatibility with Python 3.9–3.13 and `pytest>=7.0`. |
| **1.2 Safe Multi-Tier Cache** | Replace `pickle` files with safe SQLite/binary cache (`.npy`/raw `float32` bytes + JSON verdict table, WAL mode + lock-safe atomic writes). | Eliminates arbitrary-code-execution risk of `pickle.load`; supports caching embeddings, NLI scores, Jev verdicts, and LLM verdicts. |
| **1.3 Pytest Fixture, CLI & Telemetry** | Add `semantic` fixture bound directly to live `request.config` (remove `pytest.Config.fromdictargs` hack); add CLI flags (`--semantic-mode`, `--semantic-threshold`, `--semantic-model`, `--no-semantic-cache`, `--semantic-report`, `--semantic-json-report`). | Implement `pytest_terminal_summary` score/cache/latency table and structured JSON report for CI & coding agents. |
| **1.4 Chunking & Containment** | Build `chunking.py` to detect & chunk long texts exceeding model token limits; add `assert_semantically_contains(actual, expected, threshold)` + async variant; batch-encode uncached texts in `assert_semantically_similar_to_any`. | Fixes silent 256-token truncation bug; exposes best-matching passage/chunk in failure messages. |
| **1.5 Local NLI & Anti-Reward-Hacking Diagnostics** | Add local NLI backend protocol + cross-encoder adapter (`assert_entails`, `assert_not_contradicts`, `assert_semantically_different`, optional `check_contradiction=True` on similarity); rewrite `_suggest_action` to remove `"Consider lowering threshold"`. | Solves negation/antonym blindness locally; provides objective diagnostic evidence (chunk delta, contradiction score, truncation notice) safe for coding-agent loops. |

**Validation & Exit Criteria (Phase 1 Gate):**
- All existing `v0.1.x` contract, unit, and integration tests pass without regression.
- New unit/integration tests verify: negation contradiction detection, >256-token chunked matching, safe non-pickle cache round-trips + concurrency, `semantic` fixture CLI overrides, terminal summary, and JSON report schema.
- `ruff check`, `mypy`, and `pytest` pass cleanly with ≥90% coverage.

---

### Phase 2 (`v0.3.0`) — Jev-Style ("System One") + LLM ("System Two") Tiered Engine
**Goal:** Deliver the signature 4-tier evaluation engine combining fast, calibrated, batched Jev / System One decisions with System Two LLM rubrics, confidence-gated escalation, and explain-on-failure rationales.

| Workstream | Deliverables | Key Details |
|------------|--------------|-------------|
| **2.1 System One Protocol & Backends (`backends/system_one.py`)** | Define `SystemOneBackend` protocol (`Noul`, `Choice`, `Score` typed requests & calibrated responses). Implement a zero-bloat HTTP client speaking `/v1/systemone` (compatible with TypeSafe AI, OpenRouter Decisions API, and local open servers like Ollaya/Laya) + optional `typesafe-sdk` adapter. | All claims for one state evaluated in **one batched parallel request**. Pin & record `model_version` on every answer. |
| **2.2 Jev-Style Assertion Primitives** | Expose `semantic.expect(actual, holds=[...], lacks=[...], context=..., pass_threshold=0.8, fail_threshold=0.2)`, `semantic.holds(...)`, `semantic.lacks(...)`, `semantic.assert_choice(...)`, `semantic.assert_score(...)` (+ async variants). | Clear structured failure messages showing every claim's probability $p$, option/level distributions, and confidence. |
| **2.3 System Two LLM Judge (`backends/llm_judge.py`)** | Define `LLMJudgeBackend` protocol returning structured `JudgeVerdict(passed, score, rationale, model, cost_usd, tokens)`. Implement adapters for: custom Python callable, OpenAI-compatible HTTP (OpenAI, Ollama, vLLM), Anthropic HTTP, and optional `litellm`. | Add `semantic.assert_rubric(actual, criterion, steps=None, min_score=0.8, context=None)` (G-Eval style chain-of-thought rubric grading). |
| **2.4 Tiered Orchestrator (`engine.py`)** | Implement `mode="local" | "jev" | "llm" | "tiered"`:<br>• **Confidence-Gated Escalation**: Auto-escalate borderline local similarity or uncertain Jev probabilities (`[0.25, 0.75]` / low `confidence`) to System Two.<br>• **Explain-on-Failure (`--semantic-explain-failures`)**: Call System Two *only* when a Tier 2/3 assertion fails to attach a concise root-cause rationale.<br>• **Hybrid Groundedness (`assert_grounded`)**: LLM claim extraction + single-request Jev `Noul` batch verification. | Hard per-session budget circuit breaker (`--semantic-max-cost` → raises `BudgetExceededError`), content-addressed verdict caching, and `--semantic-missing-key=skip|fallback_local|fail`. |

**Validation & Exit Criteria (Phase 2 Gate):**
- In-process mock/fake `/v1/systemone` and LLM HTTP servers exercise full `Noul`, `Choice`, `Score`, `assert_rubric`, confidence-gated escalation, explain-on-failure, cache hits, cost-cap enforcement, and missing-key policies.
- End-to-end verification that a single `semantic.expect(...)` with 5 `holds`/`lacks` claims issues exactly **1** System One request and **0** requests on cached replay.
- `ruff`, `mypy`, and full `pytest` suite pass.

---

### Phase 3 (`v0.4.0`) — Agentic & Structured Evaluation Primitives
**Goal:** Equip AI agent teams with first-class pytest primitives for structured outputs, native `assert` matchers, tool-call trajectories, and stochastic reliability (`pass@k` / `pass^k`).

| Workstream | Deliverables | Key Details |
|------------|--------------|-------------|
| **3.1 `pytest.approx`-Style Matchers & `assert_semantic_json`** | Composable matcher objects (`semantic.like(...)`, `semantic.entailing(...)`, `semantic.containing(...)`, `semantic.holding(...)`, `semantic.any_of(...)`) implementing `__eq__` + `pytest_assertrepr_compare` hook; recursive `semantic.assert_json(actual, expected)` for mixed exact + semantic dicts/lists. | Supports native Python `assert payload == {"status": "ok", "reason": semantic.like("Within policy")}` with rich failure diffs. |
| **3.2 Agent Trajectory Assertions (`agent.py`)** | Framework-agnostic `Trajectory` / `ToolCall` schema + adapters (plain dicts, OpenAI/Anthropic message lists) and `semantic.assert_trajectory(...)`:<br>• Deterministic: `required_tools`, `forbidden_tools`, `order="strict"|"in_order"|"unordered"`, `max_steps`, `max_repeated_tool_calls` (loop detection).<br>• Semantic/Jev: argument matchers + optional `grounded_in_tool_outputs=True`. | Evaluates both **how** the agent got there and **whether** the final answer is faithful to observed tool outputs. |
| **3.3 Stochastic Trials & Suite Gates (`trials.py`)** | `@pytest.mark.semantic_trials(k=5, min_pass_rate=0.8, mode="pass_rate"|"pass_at_k"|"pass_pow_k")` supporting sync and async tests; suite-level `--semantic-min-pass-rate` CLI quality gate. | Records `pass@k`, `pass^k`, trial pass rate, score mean/min/std, and surfaces failing trial diagnostics in terminal & JSON reports. |

**Validation & Exit Criteria (Phase 3 Gate):**
- Comprehensive unit & pytester/integration tests covering nested JSON matchers, `pytest_assertrepr_compare` output formatting, tool ordering/loop-detection/groundedness trajectories, and deterministic mock stochastic trials verifying `pass@k`, `pass^k`, and `min_pass_rate` math.
- `ruff`, `mypy`, and full `pytest` suite pass.

---

### Phase 4 (`v0.5.0`) — Snapshots, Calibration & Lightweight Pluggable Backends
**Goal:** Deliver operational CI maturity (regression snapshots, threshold calibration) and decouple heavy PyTorch dependencies for fast CI containers.

| Workstream | Deliverables | Key Details |
|------------|--------------|-------------|
| **4.1 Semantic Snapshots & Drift Detection (`snapshots.py`)** | `semantic_snapshot` fixture storing golden reference texts + baseline metadata in `__semantic_snapshots__/`; CLI flags `--semantic-update-snapshots` and `--semantic-max-drift`. | Flags both individual snapshot regressions and suite-wide mean similarity drift across prompt/model changes. |
| **4.2 Calibration Helper (`calibration.py`)** | `calibrate_thresholds(positive_pairs, negative_pairs)` utility + `--semantic-calibrate` dry-run mode computing score distributions, separation margin, and recommended threshold / uncertain band for the active model. | Eliminates guesswork when switching embedding models or Jev versions. |
| **4.3 Pluggable Embedding Backends (`backends/embeddings.py`)** | Formal `EmbeddingBackend` protocol with built-in adapters: `SentenceTransformerBackend` (default when installed), `CallableEmbeddingBackend` (bring-your-own / hash / API embeddings), and optional lightweight `ONNXEmbeddingBackend` (`fastembed` / `onnxruntime` extra). | Enables **zero-PyTorch** CI installs for teams using `[jev]`, `[llm]`, or `[onnx]`, shrinking CI image size by 5–10×. |

**Validation & Exit Criteria (Phase 4 Gate):**
- Snapshot creation, matching, drift failure, and `--semantic-update-snapshots` update lifecycle verified in isolated `tmp_path` tests.
- Calibration utility verified on separable & overlapping synthetic distributions.
- Custom callable and mock ONNX backend verified end-to-end without importing `sentence_transformers`.
- `ruff`, `mypy`, and full `pytest` suite pass.

---

### Phase 5 (`v1.0.0` GA) — Benchmarks, Documentation & Ecosystem Launch
**Goal:** Harden public contracts, publish reproducible cost/latency/accuracy benchmarks, and drive community adoption.

| Workstream | Deliverables |
|------------|--------------|
| **5.1 Public API Freeze & SemVer Contract** | Stabilize public signatures, contract test suite across all tiers, migration guide from `v0.1.x` → `v1.0.0`. |
| **5.2 Reproducible Benchmark Suite** | Open benchmark comparing Tier 2 (Local+NLI) vs. Tier 3 (Jev) vs. Tier 4 (LLM) vs. Tiered Cascade on latency, cost, repeatability, and negation accuracy. |
| **5.3 Agent Framework Cookbooks** | Ready-to-run examples for OpenAI Agents SDK, Anthropic Tool Use, LangGraph, Pydantic AI, Google ADK, and local Ollama + Ollaya offline stacks. |
| **5.4 Launch & Distribution** | PyPI `v1.0.0` release, pytest plugin index listing update, Show HN / r/Python / Awesome-Jev / Awesome-Pytest submissions. |

---

## 5. Risk Register & Mitigation Plan

| ID | Risk | Likelihood | Impact | Mitigation Strategy |
|----|------|------------|--------|---------------------|
| **R1** | Pre-1.0 `typesafe-sdk` / Jev API breaking changes | High | Medium | Implement against the stable HTTP `/v1/systemone` wire schema directly with a thin `httpx`/stdlib adapter and version-pinning; isolate SDK specifics behind `SystemOneBackend`. |
| **R2** | Dependency bloat (PyTorch + NLI + LiteLLM + TypeSafe) undermining "lightweight pytest" brand | Medium | High | Strict optional extras (`[local]`, `[nli]`, `[jev]`, `[llm]`, `[onnx]`, `[all]`); lazy imports everywhere; core install remains minimal. |
| **R3** | Runaway CI spend from LLM / Jev calls in retry loops or coding agents | Medium | High | Content-addressed verdict caching enabled by default; hard `--semantic-max-cost` circuit breaker; System 1 screening + explain-on-failure minimizes System 2 calls by ~90%. |
| **R4** | Flaky CI builds caused by stochastic judges or agent non-determinism | High | High | Default to deterministic local + low-variance Jev tiers; cache verdicts by pinned model version; expose `@pytest.mark.semantic_trials` for explicit statistical thresholds. |
| **R5** | Coding agents reward-hacking tests (weakening thresholds or editing expectations) | Medium | Medium | Remove `"Consider lowering threshold"` hints; emit objective diagnostic evidence; support strict CI threshold floors via `--semantic-min-threshold`. |
| **R6** | Breaking `v0.1.x` users during refactor | Low | High | Preserve `assert_semantically_similar*` signatures and contract tests (`tests/contract/test_public_api.py`); deprecate smoothly with warnings only when needed. |

---

## 6. Success Metrics & KPIs

| Category | Metric | `v0.2.0` Target | `v0.5.0` Target | `v1.0.0` Target |
|----------|--------|-----------------|-----------------|-----------------|
| **Engineering Quality** | Test coverage & strict type check | ≥92% coverage, 0 mypy/ruff errors | ≥92% coverage, 0 mypy/ruff errors | ≥95% coverage, Py 3.9–3.13 CI matrix |
| **Performance** | Cached local / verdict check latency | <15 ms | <10 ms | <10 ms |
| **Economics** | Judge cost reduction (Tiered vs. LLM-only) | N/A | ≥80% savings on benchmark suite | ≥90% savings published & reproducible |
| **Reliability** | Negation/contradiction catch rate | ≥90% on NLI eval set | ≥95% (NLI + Jev) | ≥95% verified in CI benchmark |
| **Adoption** | PyPI monthly downloads / GitHub stars | 1k / 100 | 10k / 500 | 50k+ / 2,000+ |

---

## 7. Governance & Execution Cadence

- **Incremental Delivery**: Every phase ships as a working, tested, backward-compatible minor release (`v0.2.0` → `v0.3.0` → `v0.4.0` → `v0.5.0` → `v1.0.0`).
- **Definition of Done per Phase**:
  1. All planned modules implemented with full type annotations (`mypy --strict`) and clean docstrings.
  2. Unit, integration, and contract tests added and passing (`pytest`), plus `ruff` and `black` compliance.
  3. Documentation (`README.md`, `CHANGELOG.md`, examples) updated to reflect new capabilities.
  4. Verified via automated local validation gate before tagging/committing.
