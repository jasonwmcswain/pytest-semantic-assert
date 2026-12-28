"""System Two generative LLM judge backends (G-Eval rubrics, rationales, claim extraction)."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Callable

from pytest_semantic_assert.backends.base import JudgeVerdict
from pytest_semantic_assert.cache import VerdictCache
from pytest_semantic_assert.exceptions import BackendUnavailableError

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Conservative default per-token estimates when provider omits cost metadata.
_DEFAULT_INPUT_USD_PER_TOKEN = 0.50 / 1_000_000.0
_DEFAULT_OUTPUT_USD_PER_TOKEN = 1.50 / 1_000_000.0

_PROVIDER_DEFAULT_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "ollama": "http://localhost:11434/v1/chat/completions",
}


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM completion (tolerating markdown fences)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"LLM judge response did not contain a valid JSON object: {text[:300]}")


def _split_claims_deterministic(text: str) -> list[str]:
    """Deterministic fallback splitting text into atomic sentence-level claims."""
    return [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text.strip()) if len(seg.strip()) >= 3]


def _build_rubric_prompt(
    actual: str,
    criterion: str,
    steps: list[str] | None,
    context: Any,
    min_score: float,
) -> tuple[str, str]:
    system_prompt = (
        "You are an impartial, strict software-test evaluation judge using G-Eval methodology. "
        "Reason step by step BEFORE deciding the score, then return ONLY valid JSON with keys: "
        '{"rationale": "<concise root-cause reasoning>", "score": <float 0.0 to 1.0>, "passed": <bool>}.'
    )
    parts = [f"CRITERION:\n{criterion}"]
    if steps:
        formatted_steps = "\n".join(f"{i + 1}. {step}" for i, step in enumerate(steps))
        parts.append(f"EVALUATION STEPS:\n{formatted_steps}")
    if context is not None:
        ctx_str = context if isinstance(context, str) else json.dumps(context, sort_keys=True)
        parts.append(f"CONTEXT:\n{ctx_str}")
    parts.append(f"ACTUAL OUTPUT TO EVALUATE:\n{actual}")
    parts.append(
        f"Score from 0.0 (complete failure) to 1.0 (fully satisfies criterion). "
        f"Set passed=true only if score >= {min_score:.2f}."
    )
    return system_prompt, "\n\n".join(parts)


def _build_explain_prompt(
    actual: str,
    expectation_summary: str,
    failure_details: str,
    context: Any,
) -> tuple[str, str]:
    system_prompt = (
        "You are a concise debugging assistant for failed automated semantic tests. "
        "Explain the exact factual or semantic gap in 2-3 sentences without suggesting "
        "weakening test thresholds. Return ONLY valid JSON: "
        '{"rationale": "<concise explanation>", "score": 0.0, "passed": false}.'
    )
    parts = [
        f"EXPECTATION:\n{expectation_summary}",
        f"FAILURE DETAILS:\n{failure_details}",
        f"ACTUAL OUTPUT:\n{actual}",
    ]
    if context is not None:
        ctx_str = context if isinstance(context, str) else json.dumps(context, sort_keys=True)
        parts.append(f"CONTEXT:\n{ctx_str}")
    return system_prompt, "\n\n".join(parts)


class CallableLLMJudgeBackend:
    """Adapter turning any custom Python callable into a System Two LLM judge."""

    def __init__(
        self,
        grade_fn: Callable[[str, str, list[str] | None, Any], JudgeVerdict],
        explain_fn: Callable[[str, str, str, Any], JudgeVerdict] | None = None,
        extract_claims_fn: Callable[[str], list[str]] | None = None,
        model_name: str = "custom-llm-judge",
        cache: VerdictCache | None = None,
    ) -> None:
        self._grade_fn = grade_fn
        self._explain_fn = explain_fn
        self._extract_claims_fn = extract_claims_fn
        self._model_name = model_name
        self._cache = cache

    @property
    def model_name(self) -> str:
        return self._model_name

    def grade_rubric(
        self,
        actual: str,
        criterion: str,
        steps: list[str] | None = None,
        context: Any = None,
        min_score: float = 0.80,
    ) -> JudgeVerdict:
        cache_key = {
            "op": "grade_rubric",
            "model": self._model_name,
            "actual": actual,
            "criterion": criterion,
            "steps": steps,
            "context": context,
            "min_score": min_score,
        }
        if self._cache is not None:
            cached = self._cache.get("llm_judge", cache_key)
            if cached is not None:
                return JudgeVerdict(
                    passed=bool(cached["passed"]),
                    score=float(cached["score"]),
                    rationale=str(cached["rationale"]),
                    model=str(cached.get("model", self._model_name)),
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    cache_hit=True,
                )

        verdict = self._grade_fn(actual, criterion, steps, context)
        resolved_passed = verdict.passed and verdict.score >= min_score
        final = JudgeVerdict(
            passed=resolved_passed,
            score=verdict.score,
            rationale=verdict.rationale,
            model=verdict.model or self._model_name,
            input_tokens=verdict.input_tokens,
            output_tokens=verdict.output_tokens,
            cost_usd=verdict.cost_usd,
            cache_hit=False,
        )
        if self._cache is not None:
            self._cache.set(
                "llm_judge",
                cache_key,
                {
                    "passed": final.passed,
                    "score": final.score,
                    "rationale": final.rationale,
                    "model": final.model,
                },
            )
        return final

    def explain_failure(
        self,
        actual: str,
        expectation_summary: str,
        failure_details: str,
        context: Any = None,
    ) -> JudgeVerdict:
        if self._explain_fn is not None:
            return self._explain_fn(actual, expectation_summary, failure_details, context)
        return self.grade_rubric(
            actual=actual,
            criterion=f"Explain why actual output failed: {expectation_summary} ({failure_details})",
            context=context,
            min_score=1.0,
        )

    def extract_claims(self, text: str) -> list[str]:
        if self._extract_claims_fn is not None:
            return self._extract_claims_fn(text)
        return _split_claims_deterministic(text)


class HTTPLLMJudgeBackend:
    """Zero-dependency HTTP LLM judge supporting OpenAI, Anthropic, Ollama, and optional LiteLLM."""

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        base_url: str = "",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: float = 45.0,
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
        return self.provider in ("openai", "anthropic")

    def _complete(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int, float]:
        """Execute one chat completion request and return (text, in_tokens, out_tokens, cost_usd)."""
        if self.provider == "litellm":
            try:
                import litellm  # type: ignore[import-not-found]
            except ImportError as exc:
                raise BackendUnavailableError(
                    "llm",
                    "litellm is not installed. Install with: pip install pytest-semantic-assert[llm]",
                ) from exc
            resp = litellm.completion(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
            )
            text = str(resp.choices[0].message.content)
            usage = getattr(resp, "usage", None)
            in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            cost = float(litellm.completion_cost(completion_response=resp) or 0.0)
            return text, in_tok, out_tok, cost

        api_key = self._resolve_api_key()
        if self._requires_api_key() and not api_key:
            raise BackendUnavailableError(
                "llm",
                f"Missing API key in environment variable '{self.api_key_env}' "
                f"for LLM judge provider '{self.provider}'.",
            )

        if not self.base_url:
            raise BackendUnavailableError(
                "llm",
                f"No endpoint URL configured for LLM provider '{self.provider}'.",
            )

        if self.provider == "anthropic":
            headers = {
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            }
            if api_key:
                headers["x-api-key"] = api_key
            payload: dict[str, Any] = {
                "model": self._model,
                "max_tokens": 512,
                "temperature": 0.0,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
        else:
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload = {
                "model": self._model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }

        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(
                f"LLM judge HTTP request failed ({exc.code}) at {self.base_url}: {err_body}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"LLM judge request failed at {self.base_url}: {exc}") from exc

        if self.provider == "anthropic":
            content_blocks = data.get("content", [])
            text = "".join(
                str(block.get("text", "")) for block in content_blocks if isinstance(block, dict)
            )
            usage = data.get("usage", {})
            in_tok = int(usage.get("input_tokens", 0))
            out_tok = int(usage.get("output_tokens", 0))
        else:
            choices = data.get("choices", [])
            text = str(choices[0]["message"]["content"]) if choices else ""
            usage = data.get("usage", {})
            in_tok = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)))
            out_tok = int(usage.get("completion_tokens", usage.get("output_tokens", 0)))

        if self.provider == "ollama":
            cost_usd = 0.0
        elif isinstance(usage, dict) and "cost_usd" in usage:
            cost_usd = float(usage["cost_usd"])
        else:
            cost_usd = (
                in_tok * _DEFAULT_INPUT_USD_PER_TOKEN + out_tok * _DEFAULT_OUTPUT_USD_PER_TOKEN
            )

        return text, in_tok, out_tok, cost_usd

    def grade_rubric(
        self,
        actual: str,
        criterion: str,
        steps: list[str] | None = None,
        context: Any = None,
        min_score: float = 0.80,
    ) -> JudgeVerdict:
        cache_key = {
            "op": "grade_rubric",
            "provider": self.provider,
            "model": self._model,
            "actual": actual,
            "criterion": criterion,
            "steps": steps,
            "context": context,
            "min_score": min_score,
        }
        if self._cache is not None:
            cached = self._cache.get("llm_judge", cache_key)
            if cached is not None:
                return JudgeVerdict(
                    passed=bool(cached["passed"]),
                    score=float(cached["score"]),
                    rationale=str(cached["rationale"]),
                    model=str(cached.get("model", self._model)),
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    cache_hit=True,
                )

        sys_p, user_p = _build_rubric_prompt(actual, criterion, steps, context, min_score)
        raw_text, in_tok, out_tok, cost_usd = self._complete(sys_p, user_p)
        parsed = _extract_json_object(raw_text)

        score = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
        rationale = str(parsed.get("rationale", "")).strip()
        passed = bool(parsed.get("passed", score >= min_score)) and score >= min_score

        if self._cache is not None:
            self._cache.set(
                "llm_judge",
                cache_key,
                {
                    "passed": passed,
                    "score": score,
                    "rationale": rationale,
                    "model": self._model,
                },
            )

        return JudgeVerdict(
            passed=passed,
            score=score,
            rationale=rationale,
            model=self._model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost_usd,
            cache_hit=False,
        )

    def explain_failure(
        self,
        actual: str,
        expectation_summary: str,
        failure_details: str,
        context: Any = None,
    ) -> JudgeVerdict:
        cache_key = {
            "op": "explain_failure",
            "provider": self.provider,
            "model": self._model,
            "actual": actual,
            "expectation_summary": expectation_summary,
            "failure_details": failure_details,
            "context": context,
        }
        if self._cache is not None:
            cached = self._cache.get("llm_judge", cache_key)
            if cached is not None:
                return JudgeVerdict(
                    passed=False,
                    score=0.0,
                    rationale=str(cached["rationale"]),
                    model=str(cached.get("model", self._model)),
                    cache_hit=True,
                )

        sys_p, user_p = _build_explain_prompt(actual, expectation_summary, failure_details, context)
        raw_text, in_tok, out_tok, cost_usd = self._complete(sys_p, user_p)
        parsed = _extract_json_object(raw_text)
        rationale = str(parsed.get("rationale", raw_text)).strip()

        if self._cache is not None:
            self._cache.set(
                "llm_judge",
                cache_key,
                {"rationale": rationale, "model": self._model},
            )

        return JudgeVerdict(
            passed=False,
            score=0.0,
            rationale=rationale,
            model=self._model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost_usd,
            cache_hit=False,
        )

    def extract_claims(self, text: str) -> list[str]:
        cache_key = {
            "op": "extract_claims",
            "provider": self.provider,
            "model": self._model,
            "text": text,
        }
        if self._cache is not None:
            cached = self._cache.get("llm_judge", cache_key)
            if cached is not None and isinstance(cached.get("claims"), list):
                return [str(c) for c in cached["claims"]]

        sys_p = (
            "Extract atomic, standalone factual claims from the text. "
            'Return ONLY valid JSON: {"claims": ["claim 1", "claim 2", ...]}.'
        )
        raw_text, _, _, _ = self._complete(sys_p, text)
        parsed = _extract_json_object(raw_text)
        raw_claims = parsed.get("claims", [])
        claims = (
            [str(c).strip() for c in raw_claims if str(c).strip()]
            if isinstance(raw_claims, list)
            else []
        )
        if not claims:
            claims = _split_claims_deterministic(text)

        if self._cache is not None:
            self._cache.set("llm_judge", cache_key, {"claims": claims})
        return claims
