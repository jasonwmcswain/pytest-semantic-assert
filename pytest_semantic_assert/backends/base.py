"""Base protocols and data models for pluggable evaluation backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class NLIScores:
    """Normalized Natural Language Inference probabilities for (premise, hypothesis)."""

    entailment: float
    neutral: float
    contradiction: float
    model: str = ""
    cache_hit: bool = False


@dataclass(frozen=True)
class NoulQuestion:
    """System One yes/no proposition evaluated to a calibrated probability in [0, 1]."""

    id: str
    instructions: str
    true_criteria: str | None = None
    false_criteria: str | None = None


@dataclass(frozen=True)
class ChoiceQuestion:
    """System One discrete classification question over up to 255 options."""

    id: str
    instructions: str
    options: dict[str, str | None]


@dataclass(frozen=True)
class ScoreQuestion:
    """System One ordered rubric rating question over 2–10 descriptive levels."""

    id: str
    instructions: str
    levels: list[str]


@dataclass(frozen=True)
class NoulAnswer:
    """System One answer for a Noul question."""

    noul: float


@dataclass(frozen=True)
class ChoiceAnswer:
    """System One answer for a Choice question."""

    choice: str
    probabilities: dict[str, float]
    confidence: float


@dataclass(frozen=True)
class ScoreAnswer:
    """System One answer for a Score question."""

    score: float
    probabilities: dict[int, float]
    confidence: float


@dataclass(frozen=True)
class SystemOneRequest:
    """Batched System One evaluation request (all questions evaluated in parallel)."""

    state: Any
    nouls: list[NoulQuestion] = field(default_factory=list)
    choices: list[ChoiceQuestion] = field(default_factory=list)
    scores: list[ScoreQuestion] = field(default_factory=list)


@dataclass(frozen=True)
class SystemOneResponse:
    """Structured response from a System One decision model (e.g. TypeSafe Jev)."""

    nouls: dict[str, NoulAnswer] = field(default_factory=dict)
    choices: dict[str, ChoiceAnswer] = field(default_factory=dict)
    scores: dict[str, ScoreAnswer] = field(default_factory=dict)
    model: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    cache_hit: bool = False


@dataclass(frozen=True)
class JudgeVerdict:
    """Structured evaluation verdict produced by a System Two LLM judge."""

    passed: bool
    score: float
    rationale: str
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cache_hit: bool = False


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Protocol for pluggable text embedding backends."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying embedding model."""
        ...

    def encode(self, texts: list[str]) -> list[npt.NDArray[np.float32]]:
        """Encode a batch of texts into float32 embedding vectors."""
        ...


@runtime_checkable
class NLIBackend(Protocol):
    """Protocol for Natural Language Inference (entailment / contradiction) backends."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying NLI model."""
        ...

    def predict(self, premise: str, hypothesis: str) -> NLIScores:
        """Score entailment, neutral, and contradiction probabilities."""
        ...


@runtime_checkable
class SystemOneBackend(Protocol):
    """Protocol for Jev / System One typed decision model backends."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying System One model."""
        ...

    def evaluate(self, request: SystemOneRequest) -> SystemOneResponse:
        """Evaluate all typed questions in a single batched decision pass."""
        ...


@runtime_checkable
class LLMJudgeBackend(Protocol):
    """Protocol for System Two generative LLM judge backends."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying LLM judge model."""
        ...

    def grade_rubric(
        self,
        actual: str,
        criterion: str,
        steps: list[str] | None = None,
        context: Any = None,
        min_score: float = 0.80,
    ) -> JudgeVerdict:
        """Grade `actual` against a natural-language rubric (G-Eval style)."""
        ...

    def explain_failure(
        self,
        actual: str,
        expectation_summary: str,
        failure_details: str,
        context: Any = None,
    ) -> JudgeVerdict:
        """Generate a concise written rationale explaining why an assertion failed."""
        ...

    def extract_claims(self, text: str) -> list[str]:
        """Decompose `text` into atomic verifiable claims."""
        ...
