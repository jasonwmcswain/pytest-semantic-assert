"""Pytest plugin hooks for semantic assertions."""

from __future__ import annotations

from typing import Any

import pytest

from pytest_semantic_assert.backends.base import (
    JudgeVerdict,
    LLMJudgeBackend,
    NLIBackend,
    SystemOneBackend,
)
from pytest_semantic_assert.backends.llm_judge import HTTPLLMJudgeBackend
from pytest_semantic_assert.backends.nli import CrossEncoderNLIBackend
from pytest_semantic_assert.backends.system_one import HTTPSystemOneBackend
from pytest_semantic_assert.cache import VerdictCache
from pytest_semantic_assert.config import Configuration
from pytest_semantic_assert.embeddings import EmbeddingManager
from pytest_semantic_assert.engine import SemanticEngine
from pytest_semantic_assert.reporting import SemanticReporter

# Global session-scoped managers
_embedding_manager: EmbeddingManager | None = None
_config: Configuration | None = None
_nli_backend: NLIBackend | None = None
_system_one_backend: SystemOneBackend | None = None
_llm_judge_backend: LLMJudgeBackend | None = None
_verdict_cache: VerdictCache | None = None
_reporter: SemanticReporter | None = None


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register ini and CLI configuration options for semantic assertions.

    Args:
        parser: Pytest argument parser.
    """
    parser.addini(
        "semantic_assert_threshold",
        type="string",
        default="0.85",
        help="Default similarity threshold (0.0-1.0)",
    )
    parser.addini(
        "semantic_assert_model",
        type="string",
        default="all-MiniLM-L6-v2",
        help="Embedding model identifier (sentence-transformers model name)",
    )
    parser.addini(
        "semantic_assert_cache",
        type="string",
        default="true",
        help="Enable embedding and verdict caching (true/false)",
    )
    parser.addini(
        "semantic_assert_cache_dir",
        type="string",
        default=".pytest-semantic-cache/",
        help="Cache storage location (directory path or 'memory')",
    )
    parser.addini(
        "semantic_assert_max_length",
        type="string",
        default="10000",
        help="Maximum text length in characters",
    )
    parser.addini(
        "semantic_assert_mode",
        type="string",
        default="local",
        help="Evaluation execution mode: local | jev | llm | tiered",
    )
    parser.addini(
        "semantic_assert_nli_model",
        type="string",
        default="cross-encoder/nli-deberta-v3-xsmall",
        help="Local NLI cross-encoder model for entailment/contradiction checks",
    )
    parser.addini(
        "semantic_assert_min_threshold",
        type="string",
        default="",
        help="Optional minimum threshold floor enforced across tests",
    )
    parser.addini(
        "semantic_assert_json_report",
        type="string",
        default="",
        help="Optional file path to export structured JSON assertion report",
    )
    parser.addini(
        "semantic_assert_jev_provider",
        type="string",
        default="typesafe",
        help="System One provider: typesafe | openrouter | http",
    )
    parser.addini(
        "semantic_assert_jev_model",
        type="string",
        default="jev-1.13",
        help="Pinned Jev / System One model identifier",
    )
    parser.addini(
        "semantic_assert_jev_base_url",
        type="string",
        default="",
        help="Custom /v1/systemone endpoint URL (e.g. local Ollaya/Laya server)",
    )
    parser.addini(
        "semantic_assert_jev_api_key_env",
        type="string",
        default="TYPESAFE_API_KEY",
        help="Environment variable storing the System One API key",
    )
    parser.addini(
        "semantic_assert_llm_provider",
        type="string",
        default="openai",
        help="System Two LLM judge provider: openai | anthropic | ollama | litellm",
    )
    parser.addini(
        "semantic_assert_llm_model",
        type="string",
        default="gpt-4o-mini",
        help="System Two LLM judge model identifier",
    )
    parser.addini(
        "semantic_assert_llm_base_url",
        type="string",
        default="",
        help="Optional custom base URL for OpenAI-compatible or Ollama LLM judges",
    )
    parser.addini(
        "semantic_assert_llm_api_key_env",
        type="string",
        default="OPENAI_API_KEY",
        help="Environment variable storing the LLM judge API key",
    )
    parser.addini(
        "semantic_assert_explain_failures",
        type="string",
        default="false",
        help="Invoke System Two LLM to attach written rationales on Tier 2/3 failures",
    )
    parser.addini(
        "semantic_assert_max_cost",
        type="string",
        default="",
        help="Optional per-session USD spend cap for Jev/LLM assertions",
    )
    parser.addini(
        "semantic_assert_missing_key_policy",
        type="string",
        default="skip",
        help="Behavior when API key is missing: skip | fallback_local | fail",
    )
    parser.addini(
        "semantic_assert_embedding_backend",
        type="string",
        default="sentence-transformers",
        help="Embedding backend: sentence-transformers | onnx",
    )

    # Guard getgroup so lightweight mock parsers in unit tests remain compatible
    if hasattr(parser, "getgroup"):
        group = parser.getgroup("semantic-assert", "Semantic and agentic LLM assertions")
        group.addoption(
            "--semantic-mode",
            action="store",
            dest="semantic_mode",
            default=None,
            help="Override evaluation mode: local | jev | llm | tiered",
        )
        group.addoption(
            "--semantic-threshold",
            action="store",
            dest="semantic_threshold",
            default=None,
            help="Override default semantic similarity threshold (0.0-1.0)",
        )
        group.addoption(
            "--semantic-min-threshold",
            action="store",
            dest="semantic_min_threshold",
            default=None,
            help="Enforce a minimum threshold floor (anti-reward-hacking CI gate)",
        )
        group.addoption(
            "--semantic-model",
            action="store",
            dest="semantic_model",
            default=None,
            help="Override local embedding model identifier",
        )
        group.addoption(
            "--semantic-nli-model",
            action="store",
            dest="semantic_nli_model",
            default=None,
            help="Override local NLI cross-encoder model identifier",
        )
        group.addoption(
            "--no-semantic-cache",
            action="store_true",
            dest="no_semantic_cache",
            default=False,
            help="Disable embedding and verdict caching for this run",
        )
        group.addoption(
            "--semantic-refresh-cache",
            action="store_true",
            dest="semantic_refresh_cache",
            default=False,
            help="Bypass cached reads and overwrite cache entries with fresh results",
        )
        group.addoption(
            "--semantic-report",
            action="store_true",
            dest="semantic_report",
            default=False,
            help="Print a semantic evaluation summary table at the end of the session",
        )
        group.addoption(
            "--semantic-json-report",
            action="store",
            dest="semantic_json_report",
            default=None,
            help="Write structured JSON telemetry report to the given path",
        )
        group.addoption(
            "--semantic-explain-failures",
            action="store_true",
            dest="semantic_explain_failures",
            default=False,
            help="Invoke System Two LLM judge only on failing checks to attach a written rationale",
        )
        group.addoption(
            "--semantic-max-cost",
            action="store",
            dest="semantic_max_cost",
            default=None,
            help="Hard USD spend cap for Jev/LLM assertions in this session",
        )
        group.addoption(
            "--semantic-missing-key",
            action="store",
            dest="semantic_missing_key",
            default=None,
            help="Policy when API key is absent: skip | fallback_local | fail",
        )
        group.addoption(
            "--semantic-min-pass-rate",
            action="store",
            dest="semantic_min_pass_rate",
            default=None,
            help="Minimum suite-wide semantic assertion pass rate (0.0-1.0)",
        )
        group.addoption(
            "--semantic-update-snapshots",
            action="store_true",
            dest="semantic_update_snapshots",
            default=False,
            help="Update stored semantic snapshots with current outputs",
        )
        group.addoption(
            "--semantic-max-drift",
            action="store",
            dest="semantic_max_drift",
            default=None,
            help="Maximum allowed similarity drift for semantic snapshots",
        )
        group.addoption(
            "--semantic-embedding-backend",
            action="store",
            dest="semantic_embedding_backend",
            default=None,
            help="Embedding backend: sentence-transformers | onnx",
        )


def pytest_configure(config: pytest.Config) -> None:
    """Configure plugin, register markers, and validate settings."""
    global _config, _embedding_manager, _nli_backend, _system_one_backend
    global _llm_judge_backend, _verdict_cache, _reporter

    _config = Configuration.from_pytest_config(config)
    _config.validate()

    # Reset session-scoped caches/reporters when reconfiguring a new session
    _embedding_manager = None
    _nli_backend = None
    _system_one_backend = None
    _llm_judge_backend = None
    _verdict_cache = VerdictCache(
        cache_dir=_config.cache_dir,
        enabled=_config.cache_enabled,
        refresh=_config.refresh_cache,
    )
    _reporter = SemanticReporter(max_cost_usd=_config.max_cost_usd)

    config._semantic_assert_config = _config
    config._semantic_assert_reporter = _reporter

    if hasattr(config, "addinivalue_line"):
        config.addinivalue_line(
            "markers",
            "semantic_trials(k=3, min_pass_rate=None, mode='pass_rate'): "
            "run stochastic agent test across k trials and gate on pass@k, pass^k, or pass rate",
        )


def get_embedding_manager(config: pytest.Config) -> EmbeddingManager:
    """Get or create session-scoped embedding manager."""
    global _embedding_manager, _config

    if _embedding_manager is None:
        if _config is None:
            _config = Configuration.from_pytest_config(config)
        from pytest_semantic_assert.backends.embeddings import resolve_embedding_backend

        backend = resolve_embedding_backend(_config.embedding_backend, _config.model_name)
        _embedding_manager = EmbeddingManager(_config, backend=backend)

    return _embedding_manager


def get_config(config: pytest.Config) -> Configuration:
    """Get configuration for semantic assertions."""
    global _config

    if _config is None:
        _config = Configuration.from_pytest_config(config)

    return _config


def get_verdict_cache(config: pytest.Config) -> VerdictCache:
    """Get or create session-scoped multi-tier VerdictCache."""
    global _verdict_cache, _config

    if _verdict_cache is None:
        if _config is None:
            _config = Configuration.from_pytest_config(config)
        _verdict_cache = VerdictCache(
            cache_dir=_config.cache_dir,
            enabled=_config.cache_enabled,
            refresh=_config.refresh_cache,
        )

    return _verdict_cache


def get_nli_backend(config: pytest.Config) -> NLIBackend:
    """Get or create session-scoped local NLI backend."""
    global _nli_backend, _config

    if _nli_backend is None:
        if _config is None:
            _config = Configuration.from_pytest_config(config)
        _nli_backend = CrossEncoderNLIBackend(
            model_name=_config.nli_model,
            cache=get_verdict_cache(config),
        )

    return _nli_backend


def get_system_one_backend(config: pytest.Config) -> SystemOneBackend:
    """Get or create session-scoped Jev / System One backend."""
    global _system_one_backend, _config

    if _system_one_backend is None:
        if _config is None:
            _config = Configuration.from_pytest_config(config)
        _system_one_backend = HTTPSystemOneBackend(
            provider=_config.jev_provider,
            model=_config.jev_model,
            base_url=_config.jev_base_url,
            api_key_env=_config.jev_api_key_env,
            cache=get_verdict_cache(config),
        )

    return _system_one_backend


def get_llm_judge_backend(config: pytest.Config) -> LLMJudgeBackend:
    """Get or create session-scoped System Two LLM judge backend."""
    global _llm_judge_backend, _config

    if _llm_judge_backend is None:
        if _config is None:
            _config = Configuration.from_pytest_config(config)
        _llm_judge_backend = HTTPLLMJudgeBackend(
            provider=_config.llm_provider,
            model=_config.llm_model,
            base_url=_config.llm_base_url,
            api_key_env=_config.llm_api_key_env,
            cache=get_verdict_cache(config),
        )

    return _llm_judge_backend


def get_reporter(config: pytest.Config) -> SemanticReporter:
    """Get or create session-scoped SemanticReporter."""
    global _reporter, _config

    existing = getattr(config, "_semantic_assert_reporter", None)
    if isinstance(existing, SemanticReporter):
        return existing

    if _reporter is None:
        if _config is None:
            _config = Configuration.from_pytest_config(config)
        _reporter = SemanticReporter(max_cost_usd=_config.max_cost_usd)

    return _reporter


class SemanticFixture:
    """Pytest fixture facade providing 4-tier semantic & agentic assertions."""

    def __init__(
        self,
        config: Configuration,
        embedding_manager: EmbeddingManager,
        nli_backend: NLIBackend,
        reporter: SemanticReporter,
        test_id: str,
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
        self.engine = SemanticEngine(
            config=config,
            embedding_manager=embedding_manager,
            nli_backend=nli_backend,
            reporter=reporter,
            test_id=test_id,
            system_one=system_one,
            llm_judge=llm_judge,
        )

    def with_backends(
        self,
        *,
        embedding_manager: EmbeddingManager | None = None,
        nli_backend: NLIBackend | None = None,
        system_one: SystemOneBackend | None = None,
        llm_judge: LLMJudgeBackend | None = None,
        config: Configuration | None = None,
    ) -> SemanticFixture:
        """Return a derived fixture instance using overridden backends or config."""
        return SemanticFixture(
            config=config or self.config,
            embedding_manager=embedding_manager or self.embedding_manager,
            nli_backend=nli_backend or self.nli_backend,
            reporter=self.reporter,
            test_id=self.test_id,
            system_one=system_one if system_one is not None else self.system_one,
            llm_judge=llm_judge if llm_judge is not None else self.llm_judge,
        )

    def assert_similar(
        self,
        actual: str,
        expected: str,
        threshold: float | None = None,
        *,
        check_contradiction: bool = False,
        max_contradiction: float = 0.50,
    ) -> float:
        """Assert semantic similarity (with optional local NLI contradiction guard)."""
        from pytest_semantic_assert.assertions import _run_assert_similar

        return _run_assert_similar(
            actual=actual,
            expected=expected,
            threshold=threshold,
            config=self.config,
            manager=self.embedding_manager,
            reporter=self.reporter,
            test_id=self.test_id,
            check_contradiction=check_contradiction,
            nli_backend=self.nli_backend if check_contradiction else None,
            max_contradiction=max_contradiction,
        )

    def assert_similar_to_any(
        self,
        actual: str,
        expected_list: list[str],
        threshold: float | None = None,
    ) -> float:
        """Assert semantic similarity against any option in `expected_list`."""
        from pytest_semantic_assert.assertions import _run_assert_similar_to_any

        return _run_assert_similar_to_any(
            actual=actual,
            expected_list=expected_list,
            threshold=threshold,
            config=self.config,
            manager=self.embedding_manager,
            reporter=self.reporter,
            test_id=self.test_id,
        )

    def assert_contains(
        self,
        actual: str,
        expected: str,
        threshold: float | None = None,
    ) -> float:
        """Assert that a (potentially long) text semantically contains `expected`."""
        from pytest_semantic_assert.assertions import _run_assert_contains

        return _run_assert_contains(
            actual=actual,
            expected=expected,
            threshold=threshold,
            config=self.config,
            manager=self.embedding_manager,
            reporter=self.reporter,
            test_id=self.test_id,
        )

    def assert_different(
        self,
        actual: str,
        forbidden: str,
        max_similarity: float = 0.70,
    ) -> float:
        """Assert that `actual` is semantically distinct from `forbidden`."""
        from pytest_semantic_assert.assertions import _run_assert_different

        return _run_assert_different(
            actual=actual,
            forbidden=forbidden,
            max_similarity=max_similarity,
            config=self.config,
            manager=self.embedding_manager,
            reporter=self.reporter,
            test_id=self.test_id,
        )

    def assert_entails(
        self,
        premise: str,
        hypothesis: str,
        threshold: float = 0.70,
    ) -> float:
        """Assert via local NLI that `premise` logically entails `hypothesis`."""
        from pytest_semantic_assert.assertions import _run_assert_entails

        return _run_assert_entails(
            premise=premise,
            hypothesis=hypothesis,
            threshold=threshold,
            config=self.config,
            nli_backend=self.nli_backend,
            reporter=self.reporter,
            test_id=self.test_id,
        )

    def assert_not_contradicts(
        self,
        actual: str,
        reference: str,
        max_contradiction: float = 0.50,
    ) -> float:
        """Assert via local NLI that `actual` does not contradict `reference`."""
        from pytest_semantic_assert.assertions import _run_assert_not_contradicts

        return _run_assert_not_contradicts(
            actual=actual,
            reference=reference,
            max_contradiction=max_contradiction,
            config=self.config,
            nli_backend=self.nli_backend,
            reporter=self.reporter,
            test_id=self.test_id,
        )

    # --- Tier 3 (Jev / System One) & Tier 4 (LLM / System Two) methods ---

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
        """Evaluate batched `holds`/`lacks` claims in ONE System One request."""
        return self.engine.expect(
            actual,
            holds=holds,
            lacks=lacks,
            context=context,
            pass_threshold=pass_threshold,
            fail_threshold=fail_threshold,
        )

    def holds(
        self,
        actual: str,
        claim: str,
        *,
        context: Any = None,
        threshold: float = 0.80,
    ) -> float:
        """Assert a single claim holds for `actual` via System One."""
        return self.engine.holds(actual, claim, context=context, threshold=threshold)

    def lacks(
        self,
        actual: str,
        claim: str,
        *,
        context: Any = None,
        threshold: float = 0.20,
    ) -> float:
        """Assert `actual` does NOT satisfy `claim` via System One."""
        return self.engine.lacks(actual, claim, context=context, threshold=threshold)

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
        """Assert System One discrete classification matches `expected`."""
        return self.engine.assert_choice(
            actual,
            question,
            options,
            expected,
            context=context,
            min_confidence=min_confidence,
        )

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
        """Assert System One ordered rubric score meets `min_score`."""
        return self.engine.assert_score(
            actual,
            question,
            levels,
            min_score,
            context=context,
            min_confidence=min_confidence,
        )

    def assert_rubric(
        self,
        actual: str,
        criterion: str,
        *,
        steps: list[str] | None = None,
        min_score: float = 0.80,
        context: Any = None,
    ) -> JudgeVerdict:
        """Evaluate `actual` against an open-ended rubric using System Two LLM judge."""
        return self.engine.assert_rubric(
            actual,
            criterion,
            steps=steps,
            min_score=min_score,
            context=context,
        )

    def assert_grounded(
        self,
        actual: str,
        evidence: str | list[str],
        *,
        mode: str = "hybrid",
        pass_threshold: float = 0.75,
    ) -> dict[str, float]:
        """Verify claims in `actual` are grounded in `evidence` (hybrid LLM+Jev or local)."""
        return self.engine.assert_grounded(
            actual,
            evidence,
            mode=mode,
            pass_threshold=pass_threshold,
        )

    # --- Phase 3: Composable matchers, semantic JSON & agent trajectory ---

    def like(
        self,
        expected: str,
        threshold: float | None = None,
        *,
        check_contradiction: bool = False,
    ) -> Any:
        """Create a pytest.approx-style similarity matcher (`assert out == semantic.like(...)`)."""
        from pytest_semantic_assert.matchers import SimilarMatcher

        return SimilarMatcher(
            expected,
            threshold=threshold,
            check_contradiction=check_contradiction,
            fixture=self,
        )

    def containing(self, expected: str, threshold: float | None = None) -> Any:
        """Create a matcher verifying passage-level semantic containment."""
        from pytest_semantic_assert.matchers import ContainsMatcher

        return ContainsMatcher(expected, threshold=threshold, fixture=self)

    def entailing(self, hypothesis: str, threshold: float = 0.70) -> Any:
        """Create a matcher verifying local NLI entailment."""
        from pytest_semantic_assert.matchers import EntailsMatcher

        return EntailsMatcher(hypothesis, threshold=threshold, fixture=self)

    def holding(
        self,
        claim: str,
        *,
        context: Any = None,
        threshold: float = 0.80,
    ) -> Any:
        """Create a matcher verifying a System One (Jev) boolean claim."""
        from pytest_semantic_assert.matchers import HoldsMatcher

        return HoldsMatcher(claim, context=context, threshold=threshold, fixture=self)

    def any_of(self, expected_list: list[str], threshold: float | None = None) -> Any:
        """Create a matcher verifying similarity to at least one candidate string."""
        from pytest_semantic_assert.matchers import AnyOfMatcher

        return AnyOfMatcher(expected_list, threshold=threshold, fixture=self)

    def assert_json(
        self,
        actual: Any,
        expected: Any,
        *,
        threshold: float | None = None,
        semantic_keys: set[str] | list[str] | None = None,
    ) -> None:
        """Recursively assert structured JSON/dict payloads with mixed exact & semantic fields."""
        from pytest_semantic_assert.matchers import assert_semantic_json

        assert_semantic_json(
            actual,
            expected,
            threshold=threshold,
            semantic_keys=semantic_keys,
            fixture=self,
        )

    def assert_trajectory(
        self,
        trajectory: Any,
        *,
        required_tools: list[str] | None = None,
        forbidden_tools: list[str] | None = None,
        expected_order: list[str] | None = None,
        order_mode: str = "in_order",
        max_steps: int | None = None,
        max_repeated_tool_calls: int | None = None,
        arg_matchers: dict[str, dict[str, Any]] | None = None,
        final_output: str | None = None,
        grounded_in_tool_outputs: bool = False,
        grounding_mode: str = "local",
        grounding_threshold: float = 0.70,
    ) -> Any:
        """Assert deterministic and semantic behavioral invariants on an AI agent trajectory."""
        from pytest_semantic_assert.agent import assert_trajectory as _assert_trajectory

        return _assert_trajectory(
            trajectory,
            required_tools=required_tools,
            forbidden_tools=forbidden_tools,
            expected_order=expected_order,
            order_mode=order_mode,
            max_steps=max_steps,
            max_repeated_tool_calls=max_repeated_tool_calls,
            arg_matchers=arg_matchers,
            final_output=final_output,
            grounded_in_tool_outputs=grounded_in_tool_outputs,
            grounding_mode=grounding_mode,
            grounding_threshold=grounding_threshold,
            semantic_fixture=self,
        )


@pytest.fixture
def semantic(request: pytest.FixtureRequest) -> SemanticFixture:
    """Provide a session-configured SemanticFixture bound to the current test."""
    cfg = get_config(request.config)
    manager = get_embedding_manager(request.config)
    nli = get_nli_backend(request.config)
    system_one = get_system_one_backend(request.config)
    llm_judge = get_llm_judge_backend(request.config)
    reporter = get_reporter(request.config)
    return SemanticFixture(
        config=cfg,
        embedding_manager=manager,
        nli_backend=nli,
        reporter=reporter,
        test_id=request.node.nodeid,
        system_one=system_one,
        llm_judge=llm_judge,
    )


@pytest.fixture
def semantic_snapshot(
    request: pytest.FixtureRequest,
    semantic: SemanticFixture,
) -> Any:
    """Provide a SemanticSnapshot fixture storing golden baselines in __semantic_snapshots__/."""
    from pathlib import Path

    from pytest_semantic_assert.snapshots import SemanticSnapshot

    test_path = Path(str(getattr(request, "path", Path.cwd())))
    snap_dir = (test_path.parent if test_path.is_file() else test_path) / "__semantic_snapshots__"
    return SemanticSnapshot(
        snapshot_dir=snap_dir,
        test_name=request.node.name,
        semantic_fixture=semantic,
        update=semantic.config.update_snapshots,
        default_max_drift=semantic.config.max_drift,
    )


def pytest_assertrepr_compare(
    config: pytest.Config,
    op: str,
    left: object,
    right: object,
) -> list[str] | None:
    """Provide rich pytest assertion diffs for SemanticMatcher comparisons."""
    from pytest_semantic_assert.matchers import SemanticMatcher

    if op in ("==", "!="):
        if isinstance(right, SemanticMatcher):
            return right.explain_mismatch()
        if isinstance(left, SemanticMatcher):
            return left.explain_mismatch()
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> bool | None:
    """Execute tests decorated with @pytest.mark.semantic_trials across k stochastic trials."""
    marker = pyfuncitem.get_closest_marker("semantic_trials")
    if marker is None:
        return None

    import inspect

    from pytest_semantic_assert.reporting import AssertionRecord
    from pytest_semantic_assert.trials import run_trials

    k = int(marker.kwargs.get("k", marker.args[0] if marker.args else 3))
    min_pass_rate = marker.kwargs.get("min_pass_rate", None)
    mode = str(marker.kwargs.get("mode", "pass_rate"))

    testfunction = pyfuncitem.obj
    funcargs = pyfuncitem.funcargs
    testargs = {arg: funcargs[arg] for arg in pyfuncitem._fixtureinfo.argnames if arg in funcargs}

    # Invoke via run_trials (handles both sync and async test functions)
    if inspect.iscoroutinefunction(testfunction):
        summary = run_trials(
            testfunction,
            k=k,
            min_pass_rate=min_pass_rate,
            mode=mode,
            kwargs=testargs,
        )
    else:
        summary = run_trials(
            testfunction,
            k=k,
            min_pass_rate=min_pass_rate,
            mode=mode,
            kwargs=testargs,
        )

    reporter = get_reporter(pyfuncitem.config)
    reporter.record(
        AssertionRecord(
            test_id=pyfuncitem.nodeid,
            assertion_type="semantic_trials",
            tier="deterministic",
            passed=summary.passed,
            score=summary.pass_rate,
            threshold=summary.min_pass_rate if summary.min_pass_rate is not None else 1.0,
            model=f"trials:{summary.mode}",
            latency_ms=summary.latency_ms,
            details={
                "k": summary.k,
                "passes": summary.passes,
                "failures": summary.failures,
                "pass_at_k": summary.pass_at_k,
                "pass_pow_k": summary.pass_pow_k,
            },
        )
    )
    return True


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Export JSON telemetry report and enforce suite-wide --semantic-min-pass-rate gate."""
    cfg = Configuration.from_pytest_config(session.config)
    reporter = get_reporter(session.config)
    if cfg.json_report_path:
        reporter.write_json_report(cfg.json_report_path)

    if cfg.min_pass_rate is not None:
        stats = reporter.summary()
        if stats["total_assertions"] > 0 and stats["pass_rate"] < cfg.min_pass_rate:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(
    terminalreporter: Any,
    exitstatus: int,
    config: pytest.Config,
) -> None:
    """Print semantic assertion telemetry summary when --semantic-report is enabled."""
    cfg = Configuration.from_pytest_config(config)
    reporter = get_reporter(config)
    if not cfg.report_enabled and not cfg.json_report_path:
        return

    if cfg.report_enabled:
        terminalreporter.write_sep("=", "semantic-assert summary")
        for line in reporter.format_terminal_summary().splitlines():
            terminalreporter.write_line(line)
    if cfg.json_report_path:
        terminalreporter.write_line(f"Semantic JSON report written to: {cfg.json_report_path}")
