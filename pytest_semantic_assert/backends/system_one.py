"""Jev / System One typed decision model backends speaking /v1/systemone."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from pytest_semantic_assert.backends.base import (
    ChoiceAnswer,
    NoulAnswer,
    ScoreAnswer,
    SystemOneRequest,
    SystemOneResponse,
)
from pytest_semantic_assert.cache import VerdictCache
from pytest_semantic_assert.exceptions import BackendUnavailableError

# Published TypeSafe AI Jev pricing: $0.042 per 1M input tokens, $0 output tokens.
_JEV_USD_PER_INPUT_TOKEN = 0.042 / 1_000_000.0

_PROVIDER_DEFAULT_URLS: dict[str, str] = {
    "typesafe": "https://api.typesafe.ai/v1/systemone",
    "openrouter": "https://openrouter.ai/api/v1/decisions",
}


def _estimate_input_tokens(payload: dict[str, Any]) -> int:
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return max(1, len(raw) // 4)


def _serialize_request(request: SystemOneRequest, model: str) -> dict[str, Any]:
    """Serialize a SystemOneRequest into the standard /v1/systemone JSON wire format."""
    questions: dict[str, dict[str, Any]] = {}

    for q in request.nouls:
        q_body: dict[str, Any] = {
            "type": "noul",
            "instructions": q.instructions,
        }
        if q.true_criteria is not None or q.false_criteria is not None:
            q_body["criteria"] = {
                "true": q.true_criteria,
                "false": q.false_criteria,
            }
        questions[q.id] = q_body

    for c in request.choices:
        if not 2 <= len(c.options) <= 255:
            raise ValueError(f"Choice question '{c.id}' must define between 2 and 255 options")
        questions[c.id] = {
            "type": "choice",
            "instructions": c.instructions,
            "criteria": dict(c.options),
        }

    for s in request.scores:
        if not 2 <= len(s.levels) <= 10:
            raise ValueError(f"Score question '{s.id}' must define between 2 and 10 levels")
        questions[s.id] = {
            "type": "score",
            "instructions": s.instructions,
            "criteria": list(s.levels),
        }

    return {
        "model": model,
        "state": request.state,
        "questions": questions,
    }


def _parse_response(
    raw: dict[str, Any],
    request: SystemOneRequest,
    default_model: str,
    latency_ms: float,
    cost_usd: float,
    cache_hit: bool,
) -> SystemOneResponse:
    """Parse /v1/systemone JSON response into typed Noul/Choice/Score answers."""
    model = str(raw.get("model") or default_model)
    nouls: dict[str, NoulAnswer] = {}
    choices: dict[str, ChoiceAnswer] = {}
    scores: dict[str, ScoreAnswer] = {}

    # Support both grouped (`nouls`/`choices`/`scores`) and flat (`answers`) response envelopes
    answers_map = raw.get("answers", {})
    if not isinstance(answers_map, dict):
        answers_map = {}

    raw_nouls = raw.get("nouls", {})
    if isinstance(raw_nouls, dict):
        for q_id, item in raw_nouls.items():
            val = item["noul"] if isinstance(item, dict) and "noul" in item else item
            nouls[str(q_id)] = NoulAnswer(noul=float(val))

    raw_choices = raw.get("choices", {})
    if isinstance(raw_choices, dict):
        for q_id, item in raw_choices.items():
            probs = {str(k): float(v) for k, v in item.get("probabilities", {}).items()}
            choices[str(q_id)] = ChoiceAnswer(
                choice=str(item["choice"]),
                probabilities=probs,
                confidence=float(item.get("confidence", max(probs.values(), default=0.0))),
            )

    raw_scores = raw.get("scores", {})
    if isinstance(raw_scores, dict):
        for q_id, item in raw_scores.items():
            score_probs = {int(k): float(v) for k, v in item.get("probabilities", {}).items()}
            scores[str(q_id)] = ScoreAnswer(
                score=float(item["score"]),
                probabilities=score_probs,
                confidence=float(item.get("confidence", 0.0)),
            )

    # Also inspect unified `answers` envelope if used by open /v1/systemone servers
    noul_ids = {q.id for q in request.nouls}
    choice_ids = {q.id for q in request.choices}
    score_ids = {q.id for q in request.scores}

    for q_id, item in answers_map.items():
        if not isinstance(item, dict):
            continue
        if q_id in noul_ids and q_id not in nouls and "noul" in item:
            nouls[q_id] = NoulAnswer(noul=float(item["noul"]))
        elif q_id in choice_ids and q_id not in choices and "choice" in item:
            probs_c = {str(k): float(v) for k, v in item.get("probabilities", {}).items()}
            choices[q_id] = ChoiceAnswer(
                choice=str(item["choice"]),
                probabilities=probs_c,
                confidence=float(item.get("confidence", max(probs_c.values(), default=0.0))),
            )
        elif q_id in score_ids and q_id not in scores and "score" in item:
            probs_s = {int(k): float(v) for k, v in item.get("probabilities", {}).items()}
            scores[q_id] = ScoreAnswer(
                score=float(item["score"]),
                probabilities=probs_s,
                confidence=float(item.get("confidence", 0.0)),
            )

    return SystemOneResponse(
        nouls=nouls,
        choices=choices,
        scores=scores,
        model=model,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        cache_hit=cache_hit,
    )


class CallableSystemOneBackend:
    """In-process / custom callable System One backend (ideal for testing & custom models)."""

    def __init__(
        self,
        fn: Callable[[SystemOneRequest], SystemOneResponse],
        model_name: str = "custom-system-one",
        cache: VerdictCache | None = None,
    ) -> None:
        self._fn = fn
        self._model_name = model_name
        self._cache = cache

    @property
    def model_name(self) -> str:
        return self._model_name

    def evaluate(self, request: SystemOneRequest) -> SystemOneResponse:
        wire = _serialize_request(request, self._model_name)
        if self._cache is not None:
            cached = self._cache.get("system_one", wire)
            if cached is not None:
                return _parse_response(
                    cached,
                    request=request,
                    default_model=self._model_name,
                    latency_ms=0.0,
                    cost_usd=0.0,
                    cache_hit=True,
                )

        start = time.perf_counter()
        resp = self._fn(request)
        latency_ms = resp.latency_ms or (time.perf_counter() - start) * 1000.0
        final = SystemOneResponse(
            nouls=resp.nouls,
            choices=resp.choices,
            scores=resp.scores,
            model=resp.model or self._model_name,
            latency_ms=latency_ms,
            cost_usd=resp.cost_usd,
            cache_hit=False,
        )

        if self._cache is not None:
            self._cache.set(
                "system_one",
                wire,
                {
                    "model": final.model,
                    "nouls": {k: {"noul": v.noul} for k, v in final.nouls.items()},
                    "choices": {
                        k: {
                            "choice": v.choice,
                            "probabilities": v.probabilities,
                            "confidence": v.confidence,
                        }
                        for k, v in final.choices.items()
                    },
                    "scores": {
                        k: {
                            "score": v.score,
                            "probabilities": {str(lv): p for lv, p in v.probabilities.items()},
                            "confidence": v.confidence,
                        }
                        for k, v in final.scores.items()
                    },
                },
            )
        return final


class HTTPSystemOneBackend:
    """Zero-dependency HTTP client for /v1/systemone (TypeSafe Jev, OpenRouter, Ollaya/Laya)."""

    def __init__(
        self,
        provider: str = "typesafe",
        model: str = "jev-1.13",
        base_url: str = "",
        api_key: str | None = None,
        api_key_env: str = "TYPESAFE_API_KEY",
        timeout_seconds: float = 30.0,
        cache: VerdictCache | None = None,
    ) -> None:
        self.provider = provider.strip().lower()
        self._model = model
        self.base_url = base_url.strip() or _PROVIDER_DEFAULT_URLS.get(self.provider, "")
        self._explicit_api_key = api_key
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds
        self._cache = cache

    @property
    def model_name(self) -> str:
        return self._model

    def _resolve_api_key(self) -> str | None:
        if self._explicit_api_key:
            return self._explicit_api_key
        return os.environ.get(self.api_key_env)

    def _requires_api_key(self) -> bool:
        return self.provider in ("typesafe", "openrouter")

    def evaluate(self, request: SystemOneRequest) -> SystemOneResponse:
        """Send all questions for `request.state` in a single parallel /v1/systemone request."""
        if not self.base_url:
            raise BackendUnavailableError(
                "jev",
                f"No endpoint URL configured for System One provider '{self.provider}'. "
                "Set semantic_assert_jev_base_url or use provider 'typesafe' / 'openrouter'.",
            )

        wire_payload = _serialize_request(request, self._model)

        # Check cache before requiring network/key so offline cached replays work seamlessly!
        if self._cache is not None:
            cached = self._cache.get("system_one", wire_payload)
            if cached is not None:
                return _parse_response(
                    cached,
                    request=request,
                    default_model=self._model,
                    latency_ms=0.0,
                    cost_usd=0.0,
                    cache_hit=True,
                )

        api_key = self._resolve_api_key()
        if self._requires_api_key() and not api_key:
            raise BackendUnavailableError(
                "jev",
                f"Missing API key in environment variable '{self.api_key_env}' "
                f"for System One provider '{self.provider}'.",
            )

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body_bytes = json.dumps(wire_payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url,
            data=body_bytes,
            headers=headers,
            method="POST",
        )

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_text = resp.read().decode("utf-8")
                parsed_json = json.loads(raw_text)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(
                f"System One HTTP request failed ({exc.code}) at {self.base_url}: {err_body}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"System One request failed at {self.base_url}: {exc}") from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        usage = parsed_json.get("usage", {}) if isinstance(parsed_json, dict) else {}
        input_tokens = (
            int(usage["input_tokens"])
            if isinstance(usage, dict) and "input_tokens" in usage
            else _estimate_input_tokens(wire_payload)
        )
        cost_usd = (
            float(usage["cost_usd"])
            if isinstance(usage, dict) and "cost_usd" in usage
            else (
                0.0
                if self.provider == "http"
                else input_tokens * _JEV_USD_PER_INPUT_TOKEN
            )
        )

        response = _parse_response(
            parsed_json,
            request=request,
            default_model=self._model,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            cache_hit=False,
        )

        if self._cache is not None and isinstance(parsed_json, dict):
            self._cache.set("system_one", wire_payload, parsed_json)

        return response
