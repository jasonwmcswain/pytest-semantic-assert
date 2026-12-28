"""Pluggable evaluation backends (Embeddings, Local NLI, System One / Jev, LLM Judge)."""

from pytest_semantic_assert.backends.base import (
    ChoiceAnswer,
    ChoiceQuestion,
    EmbeddingBackend,
    JudgeVerdict,
    LLMJudgeBackend,
    NLIBackend,
    NLIScores,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneBackend,
    SystemOneRequest,
    SystemOneResponse,
)
from pytest_semantic_assert.backends.embeddings import (
    CallableEmbeddingBackend,
    FastEmbedONNXBackend,
    SentenceTransformerBackend,
    resolve_embedding_backend,
)
from pytest_semantic_assert.backends.llm_judge import (
    CallableLLMJudgeBackend,
    HTTPLLMJudgeBackend,
)
from pytest_semantic_assert.backends.nli import (
    CallableNLIBackend,
    CrossEncoderNLIBackend,
)
from pytest_semantic_assert.backends.system_one import (
    CallableSystemOneBackend,
    HTTPSystemOneBackend,
)

__all__ = [
    "EmbeddingBackend",
    "NLIBackend",
    "NLIScores",
    "NoulQuestion",
    "ChoiceQuestion",
    "ScoreQuestion",
    "NoulAnswer",
    "ChoiceAnswer",
    "ScoreAnswer",
    "SystemOneRequest",
    "SystemOneResponse",
    "SystemOneBackend",
    "JudgeVerdict",
    "LLMJudgeBackend",
    "CallableEmbeddingBackend",
    "FastEmbedONNXBackend",
    "SentenceTransformerBackend",
    "resolve_embedding_backend",
    "CallableNLIBackend",
    "CrossEncoderNLIBackend",
    "CallableSystemOneBackend",
    "HTTPSystemOneBackend",
    "CallableLLMJudgeBackend",
    "HTTPLLMJudgeBackend",
]
