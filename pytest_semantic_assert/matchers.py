"""pytest.approx-style semantic matchers and recursive semantic JSON assertions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pytest_semantic_assert.plugin import SemanticFixture


class SemanticMatcher:
    """Base class for composable semantic matchers usable with native `==` and `assert_json`."""

    def __init__(self, description: str) -> None:
        self.description = description
        self.last_actual: Any = None
        self.last_passed: bool | None = None
        self.last_error: str | None = None
        self.last_score: float | None = None

    def match(self, actual: Any) -> bool:
        """Evaluate whether `actual` satisfies this matcher."""
        raise NotImplementedError

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SemanticMatcher):
            return self is other
        return self.match(other)

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self.description}>"

    def explain_mismatch(self) -> list[str]:
        """Return lines formatted for pytest_assertrepr_compare."""
        lines = [f"Semantic matcher failed: {self.description}"]
        if self.last_actual is not None:
            lines.append(f"  Actual: {self.last_actual!r}")
        if self.last_score is not None:
            lines.append(f"  Score: {self.last_score:.3f}")
        if self.last_error:
            for err_line in self.last_error.splitlines():
                lines.append(f"  {err_line}")
        return lines


class SimilarMatcher(SemanticMatcher):
    """Matcher verifying semantic similarity via embeddings (optional NLI contradiction guard)."""

    def __init__(
        self,
        expected: str,
        threshold: float | None = None,
        *,
        check_contradiction: bool = False,
        fixture: SemanticFixture | None = None,
    ) -> None:
        super().__init__(f"similar to {expected!r} (threshold={threshold})")
        self.expected = expected
        self.threshold = threshold
        self.check_contradiction = check_contradiction
        self._fixture = fixture

    def match(self, actual: Any) -> bool:
        self.last_actual = actual
        if not isinstance(actual, str):
            self.last_passed = False
            self.last_error = f"Expected str, got {type(actual).__name__}"
            return False
        try:
            if self._fixture is not None:
                self.last_score = self._fixture.assert_similar(
                    actual,
                    self.expected,
                    threshold=self.threshold,
                    check_contradiction=self.check_contradiction,
                )
            else:
                from pytest_semantic_assert.assertions import assert_semantically_similar

                assert_semantically_similar(actual, self.expected, threshold=self.threshold)
            self.last_passed = True
            self.last_error = None
            return True
        except AssertionError as exc:
            self.last_passed = False
            self.last_error = str(exc)
            return False


class ContainsMatcher(SemanticMatcher):
    """Matcher verifying passage-level semantic containment in long text."""

    def __init__(
        self,
        expected: str,
        threshold: float | None = None,
        *,
        fixture: SemanticFixture | None = None,
    ) -> None:
        super().__init__(f"semantically contains {expected!r} (threshold={threshold})")
        self.expected = expected
        self.threshold = threshold
        self._fixture = fixture

    def match(self, actual: Any) -> bool:
        self.last_actual = actual
        if not isinstance(actual, str):
            self.last_passed = False
            self.last_error = f"Expected str, got {type(actual).__name__}"
            return False
        try:
            if self._fixture is not None:
                self.last_score = self._fixture.assert_contains(
                    actual, self.expected, threshold=self.threshold
                )
            else:
                from pytest_semantic_assert.assertions import assert_semantically_contains

                assert_semantically_contains(actual, self.expected, threshold=self.threshold)
            self.last_passed = True
            self.last_error = None
            return True
        except AssertionError as exc:
            self.last_passed = False
            self.last_error = str(exc)
            return False


class EntailsMatcher(SemanticMatcher):
    """Matcher verifying local NLI entailment."""

    def __init__(
        self,
        hypothesis: str,
        threshold: float = 0.70,
        *,
        fixture: SemanticFixture | None = None,
    ) -> None:
        super().__init__(f"entails {hypothesis!r} (threshold={threshold})")
        self.hypothesis = hypothesis
        self.threshold = threshold
        self._fixture = fixture

    def match(self, actual: Any) -> bool:
        self.last_actual = actual
        if not isinstance(actual, str):
            self.last_passed = False
            self.last_error = f"Expected str, got {type(actual).__name__}"
            return False
        try:
            if self._fixture is not None:
                self.last_score = self._fixture.assert_entails(
                    actual, self.hypothesis, threshold=self.threshold
                )
            else:
                from pytest_semantic_assert.assertions import assert_entails

                assert_entails(actual, self.hypothesis, threshold=self.threshold)
            self.last_passed = True
            self.last_error = None
            return True
        except AssertionError as exc:
            self.last_passed = False
            self.last_error = str(exc)
            return False


class HoldsMatcher(SemanticMatcher):
    """Matcher verifying a System One (Jev) boolean claim."""

    def __init__(
        self,
        claim: str,
        *,
        context: Any = None,
        threshold: float = 0.80,
        fixture: SemanticFixture,
    ) -> None:
        super().__init__(f"holds claim {claim!r} (threshold={threshold})")
        self.claim = claim
        self.context = context
        self.threshold = threshold
        self._fixture = fixture

    def match(self, actual: Any) -> bool:
        self.last_actual = actual
        if not isinstance(actual, str):
            self.last_passed = False
            self.last_error = f"Expected str, got {type(actual).__name__}"
            return False
        try:
            self.last_score = self._fixture.holds(
                actual, self.claim, context=self.context, threshold=self.threshold
            )
            self.last_passed = True
            self.last_error = None
            return True
        except AssertionError as exc:
            self.last_passed = False
            self.last_error = str(exc)
            return False


class AnyOfMatcher(SemanticMatcher):
    """Matcher verifying semantic similarity to at least one candidate string."""

    def __init__(
        self,
        expected_list: list[str],
        threshold: float | None = None,
        *,
        fixture: SemanticFixture | None = None,
    ) -> None:
        super().__init__(f"similar to any of {len(expected_list)} options (threshold={threshold})")
        self.expected_list = expected_list
        self.threshold = threshold
        self._fixture = fixture

    def match(self, actual: Any) -> bool:
        self.last_actual = actual
        if not isinstance(actual, str):
            self.last_passed = False
            self.last_error = f"Expected str, got {type(actual).__name__}"
            return False
        try:
            if self._fixture is not None:
                self.last_score = self._fixture.assert_similar_to_any(
                    actual, self.expected_list, threshold=self.threshold
                )
            else:
                from pytest_semantic_assert.assertions import assert_semantically_similar_to_any

                assert_semantically_similar_to_any(
                    actual, self.expected_list, threshold=self.threshold
                )
            self.last_passed = True
            self.last_error = None
            return True
        except AssertionError as exc:
            self.last_passed = False
            self.last_error = str(exc)
            return False


def assert_semantic_json(
    actual: Any,
    expected: Any,
    *,
    threshold: float | None = None,
    semantic_keys: set[str] | list[str] | None = None,
    fixture: SemanticFixture | None = None,
) -> None:
    """Recursively validate structured JSON/dict/list payloads with mixed exact & semantic fields.

    Supports:
      - Embedded `SemanticMatcher` instances anywhere inside `expected`.
      - Optional `semantic_keys` where plain string values under matching dict keys
        are compared semantically (using `threshold`), while all other keys use exact equality.

    Raises:
        AssertionError: With JSONPath-annotated mismatch details for every failed field.
    """
    sem_key_set = set(semantic_keys) if semantic_keys is not None else set()
    mismatches: list[str] = []

    def _walk(act: Any, exp: Any, path: str, key_name: str | None = None) -> None:
        if isinstance(exp, SemanticMatcher):
            if not exp.match(act):
                detail = exp.last_error or f"did not match {exp.description}"
                first_line = detail.splitlines()[0] if detail else detail
                mismatches.append(f"  - {path}: {first_line}")
            return

        if isinstance(exp, dict):
            if not isinstance(act, dict):
                mismatches.append(
                    f"  - {path}: expected dict, got {type(act).__name__} ({act!r})"
                )
                return
            for k, exp_v in exp.items():
                child_path = f"{path}.{k}"
                if k not in act:
                    mismatches.append(f"  - {child_path}: missing expected key {k!r}")
                    continue
                _walk(act[k], exp_v, child_path, key_name=str(k))
            return

        if isinstance(exp, list):
            if not isinstance(act, list):
                mismatches.append(
                    f"  - {path}: expected list, got {type(act).__name__} ({act!r})"
                )
                return
            if len(act) != len(exp):
                mismatches.append(
                    f"  - {path}: expected list length {len(exp)}, got {len(act)}"
                )
                return
            for idx, (act_item, exp_item) in enumerate(zip(act, exp)):
                _walk(act_item, exp_item, f"{path}[{idx}]", key_name=None)
            return

        if isinstance(exp, str) and isinstance(act, str) and key_name in sem_key_set:
            matcher = SimilarMatcher(exp, threshold=threshold, fixture=fixture)
            if not matcher.match(act):
                detail = matcher.last_error or "semantic similarity too low"
                first_line = detail.splitlines()[0] if detail else detail
                mismatches.append(f"  - {path}: {first_line}")
            return

        if act != exp:
            mismatches.append(f"  - {path}: expected {exp!r}, got {act!r}")

    _walk(actual, expected, "$")

    if mismatches:
        raise AssertionError(
            f"Semantic JSON assertion failed ({len(mismatches)} mismatch(es)):\n"
            + "\n".join(mismatches)
        )
