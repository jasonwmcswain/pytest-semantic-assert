"""Configuration management for pytest-semantic-assert."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

VALID_MODES = ("local", "jev", "llm", "tiered")
VALID_MISSING_KEY_POLICIES = ("skip", "fallback_local", "fail")


def _safe_getini(config: pytest.Config, name: str, default: Any = "") -> Any:
    """Read an ini option while tolerating partial mock configs in unit tests."""
    try:
        return config.getini(name)
    except Exception:
        return default


def _safe_getoption(config: pytest.Config, name: str, default: Any = None) -> Any:
    """Read a CLI option while tolerating partial mock configs in unit tests."""
    getter = getattr(config, "getoption", None)
    if not callable(getter):
        return default
    try:
        val = getter(name, default=default)
        return default if val is None else val
    except Exception:
        return default


def _parse_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip():
        return value.strip().lower() in ("true", "1", "yes", "on")
    return default


@dataclass
class Configuration:
    """Plugin configuration loaded from pytest.ini, pyproject.toml, and CLI flags."""

    threshold: float = 0.85
    model_name: str = "all-MiniLM-L6-v2"
    cache_enabled: bool = True
    cache_dir: str = ".pytest-semantic-cache/"
    max_length: int = 10000

    # Phase 1: Execution mode, chunking, NLI, reporting, and guardrails
    mode: str = "local"
    nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    chunk_size: int = 180
    chunk_overlap: int = 35
    min_threshold: float | None = None
    report_enabled: bool = False
    json_report_path: str | None = None
    refresh_cache: bool = False

    # Phase 2: Jev ("System One") + LLM ("System Two") configuration
    jev_provider: str = "typesafe"
    jev_model: str = "jev-1.13"
    jev_base_url: str = ""
    jev_api_key_env: str = "TYPESAFE_API_KEY"
    jev_uncertain_low: float = 0.25
    jev_uncertain_high: float = 0.75
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = ""
    llm_api_key_env: str = "OPENAI_API_KEY"
    explain_failures: bool = False
    max_cost_usd: float | None = None
    missing_key_policy: str = "skip"

    # Phase 3/4: Suite pass-rate gate & snapshot drift
    min_pass_rate: float | None = None
    update_snapshots: bool = False
    max_drift: float | None = None
    embedding_backend: str = "sentence-transformers"

    @classmethod
    def from_pytest_config(cls, config: pytest.Config) -> Configuration:
        """Load configuration from pytest Config object (CLI flags override ini options)."""
        threshold_raw = _safe_getoption(config, "semantic_threshold", None)
        if threshold_raw is None:
            threshold_raw = _safe_getini(config, "semantic_assert_threshold", "0.85")

        try:
            threshold = float(threshold_raw) if threshold_raw not in ("", None) else 0.85
        except ValueError as e:
            raise pytest.UsageError(
                f"semantic_assert_threshold must be a float, got: {threshold_raw}"
            ) from e

        if not 0.0 <= threshold <= 1.0:
            raise pytest.UsageError(
                f"semantic_assert_threshold must be between 0.0 and 1.0, got: {threshold}"
            )

        model_raw = _safe_getoption(config, "semantic_model", None)
        if model_raw is None:
            model_raw = _safe_getini(config, "semantic_assert_model", "all-MiniLM-L6-v2")
        if not model_raw:
            model_name = "all-MiniLM-L6-v2"
        elif not isinstance(model_raw, str) or not model_raw.strip():
            raise pytest.UsageError(
                f"semantic_assert_model must be a non-empty string, got: {model_raw}"
            )
        else:
            model_name = model_raw.strip()

        no_cache_flag = bool(_safe_getoption(config, "no_semantic_cache", False))
        cache_ini = _safe_getini(config, "semantic_assert_cache", "true")
        cache_enabled = False if no_cache_flag else _parse_bool(cache_ini, default=True)

        cache_dir_raw = _safe_getini(config, "semantic_assert_cache_dir", ".pytest-semantic-cache/")
        cache_dir = (
            cache_dir_raw.strip()
            if isinstance(cache_dir_raw, str) and cache_dir_raw.strip()
            else ".pytest-semantic-cache/"
        )

        max_length_str = _safe_getini(config, "semantic_assert_max_length", "10000")
        try:
            max_length = int(max_length_str) if max_length_str not in ("", None) else 10000
        except ValueError as e:
            raise pytest.UsageError(
                f"semantic_assert_max_length must be an integer, got: {max_length_str}"
            ) from e

        if max_length <= 0:
            raise pytest.UsageError(
                f"semantic_assert_max_length must be positive, got: {max_length}"
            )

        mode_raw = _safe_getoption(config, "semantic_mode", None) or _safe_getini(
            config, "semantic_assert_mode", "local"
        )
        mode = str(mode_raw).strip().lower() if mode_raw else "local"
        if mode not in VALID_MODES:
            raise pytest.UsageError(
                f"semantic_assert_mode must be one of {VALID_MODES}, got: {mode}"
            )

        nli_model_raw = _safe_getoption(config, "semantic_nli_model", None) or _safe_getini(
            config, "semantic_assert_nli_model", "cross-encoder/nli-deberta-v3-xsmall"
        )
        nli_model = (
            str(nli_model_raw).strip() if nli_model_raw else "cross-encoder/nli-deberta-v3-xsmall"
        )

        min_thresh_raw = _safe_getoption(config, "semantic_min_threshold", None)
        if min_thresh_raw in ("", None):
            min_thresh_raw = _safe_getini(config, "semantic_assert_min_threshold", "")
        min_threshold: float | None = None
        if min_thresh_raw not in ("", None):
            try:
                min_threshold = float(min_thresh_raw)
            except ValueError as e:
                raise pytest.UsageError(
                    f"semantic_assert_min_threshold must be a float, got: {min_thresh_raw}"
                ) from e
            if not 0.0 <= min_threshold <= 1.0:
                raise pytest.UsageError(
                    f"semantic_assert_min_threshold must be between 0.0 and 1.0, got: {min_threshold}"
                )

        max_cost_raw = _safe_getoption(config, "semantic_max_cost", None)
        if max_cost_raw in ("", None):
            max_cost_raw = _safe_getini(config, "semantic_assert_max_cost", "")
        max_cost_usd: float | None = None
        if max_cost_raw not in ("", None):
            try:
                max_cost_usd = float(max_cost_raw)
            except ValueError as e:
                raise pytest.UsageError(
                    f"semantic_assert_max_cost must be a float, got: {max_cost_raw}"
                ) from e
            if max_cost_usd < 0.0:
                raise pytest.UsageError(
                    f"semantic_assert_max_cost must be non-negative, got: {max_cost_usd}"
                )

        missing_policy_raw = _safe_getoption(config, "semantic_missing_key", None) or _safe_getini(
            config, "semantic_assert_missing_key_policy", "skip"
        )
        missing_key_policy = (
            str(missing_policy_raw).strip().lower() if missing_policy_raw else "skip"
        )
        if missing_key_policy not in VALID_MISSING_KEY_POLICIES:
            raise pytest.UsageError(
                f"semantic_assert_missing_key_policy must be one of {VALID_MISSING_KEY_POLICIES}, "
                f"got: {missing_key_policy}"
            )

        report_enabled = bool(_safe_getoption(config, "semantic_report", False))
        json_report_raw = _safe_getoption(config, "semantic_json_report", None) or _safe_getini(
            config, "semantic_assert_json_report", ""
        )
        json_report_path = str(json_report_raw).strip() if json_report_raw else None

        refresh_cache = bool(_safe_getoption(config, "semantic_refresh_cache", False))
        explain_failures = bool(
            _safe_getoption(config, "semantic_explain_failures", False)
        ) or _parse_bool(
            _safe_getini(config, "semantic_assert_explain_failures", "false"), default=False
        )

        jev_provider = str(
            _safe_getini(config, "semantic_assert_jev_provider", "typesafe") or "typesafe"
        ).strip()
        jev_model = str(
            _safe_getini(config, "semantic_assert_jev_model", "jev-1.13") or "jev-1.13"
        ).strip()
        jev_base_url = str(_safe_getini(config, "semantic_assert_jev_base_url", "") or "").strip()
        jev_api_key_env = str(
            _safe_getini(config, "semantic_assert_jev_api_key_env", "TYPESAFE_API_KEY")
            or "TYPESAFE_API_KEY"
        ).strip()

        llm_provider = str(
            _safe_getini(config, "semantic_assert_llm_provider", "openai") or "openai"
        ).strip()
        llm_model = str(
            _safe_getini(config, "semantic_assert_llm_model", "gpt-4o-mini") or "gpt-4o-mini"
        ).strip()
        llm_base_url = str(_safe_getini(config, "semantic_assert_llm_base_url", "") or "").strip()
        llm_api_key_env = str(
            _safe_getini(config, "semantic_assert_llm_api_key_env", "OPENAI_API_KEY")
            or "OPENAI_API_KEY"
        ).strip()

        min_pass_rate_raw = _safe_getoption(config, "semantic_min_pass_rate", None)
        min_pass_rate: float | None = None
        if min_pass_rate_raw not in ("", None):
            try:
                min_pass_rate = float(min_pass_rate_raw)
            except ValueError as e:
                raise pytest.UsageError(
                    f"--semantic-min-pass-rate must be a float, got: {min_pass_rate_raw}"
                ) from e
            if not 0.0 <= min_pass_rate <= 1.0:
                raise pytest.UsageError(
                    f"--semantic-min-pass-rate must be between 0.0 and 1.0, got: {min_pass_rate}"
                )

        update_snapshots = bool(_safe_getoption(config, "semantic_update_snapshots", False))
        max_drift_raw = _safe_getoption(config, "semantic_max_drift", None)
        max_drift: float | None = None
        if max_drift_raw not in ("", None):
            try:
                max_drift = float(max_drift_raw)
            except ValueError as e:
                raise pytest.UsageError(
                    f"--semantic-max-drift must be a float, got: {max_drift_raw}"
                ) from e

        embedding_backend = str(
            _safe_getoption(config, "semantic_embedding_backend", None)
            or _safe_getini(config, "semantic_assert_embedding_backend", "sentence-transformers")
            or "sentence-transformers"
        ).strip()

        return cls(
            threshold=threshold,
            model_name=model_name,
            cache_enabled=cache_enabled,
            cache_dir=cache_dir,
            max_length=max_length,
            mode=mode,
            nli_model=nli_model,
            min_threshold=min_threshold,
            report_enabled=report_enabled,
            json_report_path=json_report_path,
            refresh_cache=refresh_cache,
            jev_provider=jev_provider,
            jev_model=jev_model,
            jev_base_url=jev_base_url,
            jev_api_key_env=jev_api_key_env,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            llm_api_key_env=llm_api_key_env,
            explain_failures=explain_failures,
            max_cost_usd=max_cost_usd,
            missing_key_policy=missing_key_policy,
            min_pass_rate=min_pass_rate,
            update_snapshots=update_snapshots,
            max_drift=max_drift,
            embedding_backend=embedding_backend,
        )

    def validate(self) -> None:
        """Validate configuration values.

        Raises:
            ValueError: If any configuration value is invalid.
        """
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be between 0.0 and 1.0, got: {self.threshold}")

        if not self.model_name or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string")

        if self.max_length <= 0:
            raise ValueError(f"max_length must be positive, got: {self.max_length}")

        if self.mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got: {self.mode}")

        if self.min_threshold is not None and not 0.0 <= self.min_threshold <= 1.0:
            raise ValueError(
                f"min_threshold must be between 0.0 and 1.0, got: {self.min_threshold}"
            )

        if self.chunk_size <= 0 or self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"Invalid chunk configuration: chunk_size={self.chunk_size}, "
                f"chunk_overlap={self.chunk_overlap}"
            )

        if self.max_cost_usd is not None and self.max_cost_usd < 0.0:
            raise ValueError(f"max_cost_usd must be non-negative, got: {self.max_cost_usd}")

        if self.missing_key_policy not in VALID_MISSING_KEY_POLICIES:
            raise ValueError(
                f"missing_key_policy must be one of {VALID_MISSING_KEY_POLICIES}, "
                f"got: {self.missing_key_policy}"
            )
