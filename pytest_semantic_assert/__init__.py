"""pytest-semantic-assert: Semantic and agentic assertions for LLM testing.

A pytest plugin for semantic, NLI, System One (Jev), and LLM-assisted
assertions of LLM and AI agent outputs.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

try:
    __version__ = _pkg_version("pytest-semantic-assert")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "1.0.0"

from pytest_semantic_assert.agent import ToolCall, Trajectory, assert_trajectory
from pytest_semantic_assert.assertions import (
    assert_entails,
    assert_not_contradicts,
    assert_semantically_contains,
    assert_semantically_different,
    assert_semantically_similar,
    assert_semantically_similar_to_any,
)
from pytest_semantic_assert.async_assertions import (
    assert_entails_async,
    assert_not_contradicts_async,
    assert_semantically_contains_async,
    assert_semantically_different_async,
    assert_semantically_similar_async,
    assert_semantically_similar_to_any_async,
)
from pytest_semantic_assert.backends.embeddings import CallableEmbeddingBackend
from pytest_semantic_assert.calibration import CalibrationReport, calibrate_thresholds
from pytest_semantic_assert.matchers import assert_semantic_json
from pytest_semantic_assert.snapshots import SemanticSnapshot
from pytest_semantic_assert.trials import run_trials

__all__ = [
    "__version__",
    "assert_semantically_similar",
    "assert_semantically_similar_to_any",
    "assert_semantically_contains",
    "assert_semantically_different",
    "assert_entails",
    "assert_not_contradicts",
    "assert_semantic_json",
    "assert_trajectory",
    "ToolCall",
    "Trajectory",
    "run_trials",
    "SemanticSnapshot",
    "CalibrationReport",
    "calibrate_thresholds",
    "CallableEmbeddingBackend",
    "assert_semantically_similar_async",
    "assert_semantically_similar_to_any_async",
    "assert_semantically_contains_async",
    "assert_semantically_different_async",
    "assert_entails_async",
    "assert_not_contradicts_async",
]
