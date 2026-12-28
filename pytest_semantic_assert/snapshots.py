"""Semantic snapshots and drift detection for golden baseline regression testing."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pytest_semantic_assert.reporting import AssertionRecord

if TYPE_CHECKING:
    from pytest_semantic_assert.plugin import SemanticFixture


def _sanitize_name(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("_") or "snapshot"


class SemanticSnapshot:
    """Golden semantic snapshot manager with drift detection and update support."""

    def __init__(
        self,
        snapshot_dir: Path,
        test_name: str,
        semantic_fixture: SemanticFixture,
        *,
        update: bool = False,
        default_max_drift: float | None = None,
    ) -> None:
        self.snapshot_dir = snapshot_dir
        self.test_name = test_name
        self.semantic = semantic_fixture
        self.update = update
        self.default_max_drift = default_max_drift
        self.snapshot_file = self.snapshot_dir / f"{_sanitize_name(test_name)}.json"

    def _load_store(self) -> dict[str, Any]:
        if not self.snapshot_file.exists():
            return {"snapshots": {}}
        try:
            data = json.loads(self.snapshot_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("snapshots"), dict):
                return data
        except Exception:
            pass
        return {"snapshots": {}}

    def _save_store(self, store: dict[str, Any]) -> None:
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_file.write_text(
            json.dumps(store, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def assert_match(
        self,
        actual: str,
        *,
        name: str = "default",
        threshold: float | None = None,
        max_drift: float | None = None,
        check_contradiction: bool = False,
    ) -> float:
        """Compare `actual` semantically against a committed golden snapshot.

        On first run (or when `--semantic-update-snapshots` is passed), saves
        `actual` as the golden reference and records a baseline score of 1.0.
        On subsequent runs, verifies similarity >= `threshold` and (when
        `max_drift` is configured) verifies score drop from baseline <= `max_drift`.

        Returns:
            Cosine similarity score against the stored snapshot (1.0 when created/updated).
        """
        start = time.perf_counter()
        store = self._load_store()
        snapshots: dict[str, Any] = store["snapshots"]
        resolved_threshold = self.semantic.config.threshold if threshold is None else threshold
        resolved_max_drift = self.default_max_drift if max_drift is None else max_drift

        if self.update or name not in snapshots:
            snapshots[name] = {
                "text": actual,
                "model": self.semantic.embedding_manager.active_model_name,
                "baseline_score": 1.0,
                "threshold": resolved_threshold,
            }
            self._save_store(store)
            self.semantic.reporter.record(
                AssertionRecord(
                    test_id=self.semantic.test_id,
                    assertion_type="semantic_snapshot",
                    tier="local_embedding",
                    passed=True,
                    score=1.0,
                    threshold=resolved_threshold,
                    model=self.semantic.embedding_manager.active_model_name,
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    details={"action": "updated" if self.update else "created", "snapshot": name},
                )
            )
            return 1.0

        entry = snapshots[name]
        expected_text = str(entry["text"])
        baseline_score = float(entry.get("baseline_score", 1.0))

        score = self.semantic.assert_similar(
            actual,
            expected_text,
            threshold=resolved_threshold,
            check_contradiction=check_contradiction,
        )

        drift = max(0.0, baseline_score - score)
        if resolved_max_drift is not None and drift > resolved_max_drift:
            self.semantic.reporter.record(
                AssertionRecord(
                    test_id=self.semantic.test_id,
                    assertion_type="semantic_snapshot_drift",
                    tier="local_embedding",
                    passed=False,
                    score=score,
                    threshold=baseline_score - resolved_max_drift,
                    model=self.semantic.embedding_manager.active_model_name,
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    details={
                        "snapshot": name,
                        "baseline_score": baseline_score,
                        "drift": round(drift, 4),
                        "max_drift": resolved_max_drift,
                    },
                )
            )
            raise AssertionError(
                f"Semantic snapshot drift exceeded for '{name}'\n\n"
                f"Snapshot file: {self.snapshot_file}\n"
                f"Baseline Score: {baseline_score:.3f} | Current Score: {score:.3f}\n"
                f"Observed Drift: {drift:.3f} (max allowed: {resolved_max_drift:.3f})\n\n"
                f"Run with --semantic-update-snapshots if this behavioral change is intentional."
            )

        return score
