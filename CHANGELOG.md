# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-28

### Added
- **GA API Contract Freeze (`tests/contract/test_public_api.py`)**: Locked down all top-level exports and `SemanticFixture` methods for SemVer stability.
- **Migration Guide (`docs/MIGRATION.md`)**: Complete `v0.1.x` → `v1.0.0` upgrade guide.
- **Reproducible 4-Tier Benchmark (`benchmarks/benchmark_4tier.py`)**: Demonstrates 100% negation-trap catch rate with Local NLI and **82.5% cost savings** using the Tiered Jev + LLM Cascade vs. LLM-only judging.
- **Agentic & Tiered Cookbooks**: `examples/cookbook_jev_and_llm.py` and `examples/cookbook_agent_trajectory.py`.

## [0.5.0] - 2026-12-27

### Added
- **Semantic Snapshots & Drift Detection (`snapshots.py`)**: `semantic_snapshot` fixture storing golden baselines in `__semantic_snapshots__/`, `--semantic-update-snapshots`, and `--semantic-max-drift` drift enforcement.
- **Threshold Calibration (`calibration.py`)**: `calibrate_thresholds()` and `CalibrationReport` computing score distributions, separation margin, recommended cutoff, and tiered escalation uncertain band.
- **Pluggable Embedding Backends (`backends/embeddings.py`)**: `CallableEmbeddingBackend` (zero-PyTorch custom embeddings), `FastEmbedONNXBackend` (`[onnx]` optional extra), and `--semantic-embedding-backend`.

## [0.4.0] - 2026-12-27

### Added
- **Composable `pytest.approx`-Style Matchers & Semantic JSON (`matchers.py`)**: `semantic.like()`, `semantic.containing()`, `semantic.entailing()`, `semantic.holding()`, `semantic.any_of()`, native `pytest_assertrepr_compare` diffs, and recursive `assert_semantic_json()` / `semantic.assert_json()`.
- **Agent Trajectory Assertions (`agent.py`)**: Framework-agnostic `ToolCall`, `Trajectory` (with raw dict & OpenAI message adapters), and `assert_trajectory()` checking required/forbidden tools, strict/in-order/unordered sequences, `max_steps`, loop detection, semantic argument matchers, and tool-output groundedness.
- **Stochastic Reliability Trials (`trials.py`)**: `@pytest.mark.semantic_trials(k=..., min_pass_rate=..., mode=...)` supporting sync & async tests, `run_trials()`, `pass@k` / `pass^k` metrics, and suite-wide `--semantic-min-pass-rate` gating.

## [0.3.0] - 2026-12-27

### Added
- **Jev / System One Integration (`backends/system_one.py`)**: Zero-dependency `/v1/systemone` HTTP client (supporting TypeSafe AI, OpenRouter Decisions API, and local open servers like Ollaya/Laya), batched parallel `semantic.expect(holds=[...], lacks=[...])`, `semantic.holds()`, `semantic.lacks()`, `semantic.assert_choice()`, and `semantic.assert_score()`.
- **System Two LLM Judge (`backends/llm_judge.py`)**: Pluggable OpenAI, Anthropic, Ollama, LiteLLM, and callable judge adapters powering `semantic.assert_rubric()` (G-Eval style), failure rationales, and claim extraction.
- **4-Tier Orchestrator (`engine.py`)**: Confidence-gated System 1 → System 2 escalation (`--semantic-mode=tiered`), `--semantic-explain-failures`, hybrid `semantic.assert_grounded()`, hard `--semantic-max-cost` budget circuit breaker, and `--semantic-missing-key=skip|fallback_local|fail`.

## [0.2.0] - 2026-12-27

### Added
- **First-Class `semantic` Fixture, CLI Flags & Telemetry (`reporting.py`, `plugin.py`)**: `--semantic-threshold`, `--semantic-min-threshold`, `--semantic-report`, `--semantic-json-report`, `--no-semantic-cache`, and `--semantic-refresh-cache`.
- **Safe Multi-Tier Cache (`cache.py`)**: Replaced `pickle` with safe NumPy `.npy` (`allow_pickle=False`) and added SQLite WAL `VerdictCache`.
- **Chunking & Containment (`chunking.py`)**: Token-aware sentence chunking fixing silent 256-token truncation, batch candidate encoding, and `assert_semantically_contains` (+ async).
- **Local NLI & Negation Safety (`backends/nli.py`)**: `assert_entails`, `assert_not_contradicts`, `assert_semantically_different` (+ async), optional `check_contradiction=True`, and anti-reward-hacking diagnostics.
- **Packaging**: Lifted `numpy<2.0.0` cap, synced `__version__` via `importlib.metadata`, fixed repo URLs, and added modular extras (`[nli]`, `[jev]`, `[llm]`, `[onnx]`, `[all]`).

## [Unreleased]

### Added
- Initial MVP implementation of pytest-semantic-assert
- Core assertion functions:
  - `assert_semantically_similar(actual, expected, threshold)` - Synchronous version
  - `assert_semantically_similar_to_any(actual, expected_list, threshold)` - Multi-value version
  - `assert_semantically_similar_async(actual, expected, threshold)` - Async version (NEW!)
  - `assert_semantically_similar_to_any_async(actual, expected_list, threshold)` - Async multi-value (NEW!)
- Async/await support for agentic LLM testing workflows
  - Runs assertions in thread pool to avoid blocking event loop
  - Compatible with pytest-asyncio
  - Supports parallel async assertions with asyncio.gather()
- Configuration via pytest.ini/pyproject.toml:
  - `semantic_assert_threshold` (default: 0.85)
  - `semantic_assert_model` (default: "all-MiniLM-L6-v2")
  - `semantic_assert_cache` (default: true)
  - `semantic_assert_cache_dir` (default: ".pytest-semantic-cache/")
  - `semantic_assert_max_length` (default: 10000)
- Disk-based embedding cache with file locking for parallel execution safety
- Session-scoped embedding model lifecycle management
- Detailed error messages with contextual suggestions
- Support for pytest 7.0+ and Python 3.9-3.12
- Comprehensive test suite: 256 tests (unit, integration, contract, E2E, async)

### Changed
- N/A

### Deprecated
- N/A

### Removed
- N/A

### Fixed
- N/A

### Security
- N/A

## [0.1.0] - TBD

Initial MVP release - semantic assertions for LLM testing

### Features
- Embedding-based semantic similarity comparison using all-MiniLM-L6-v2
- Configurable similarity thresholds (0.0-1.0)
- Persistent disk cache for embeddings
- Parallel test execution support (pytest-xdist compatible)
- Zero-config defaults for instant productivity

---

**Legend**:
- **Added**: New features
- **Changed**: Changes in existing functionality
- **Deprecated**: Soon-to-be removed features
- **Removed**: Removed features
- **Fixed**: Bug fixes
- **Security**: Security vulnerability fixes

