"""Framework-agnostic AI agent trajectory, tool-call, loop-detection, and groundedness assertions."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pytest_semantic_assert.matchers import assert_semantic_json
from pytest_semantic_assert.reporting import AssertionRecord

if TYPE_CHECKING:
    from pytest_semantic_assert.plugin import SemanticFixture


@dataclass(frozen=True)
class ToolCall:
    """Single tool invocation within an agent execution trajectory."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    output: Any = None

    def signature(self) -> str:
        """Canonical string fingerprint used for duplicate/loop detection."""
        args_json = json.dumps(self.args, sort_keys=True, default=str)
        return f"{self.name}::{args_json}"


@dataclass(frozen=True)
class Trajectory:
    """Normalized representation of a multi-step AI agent run."""

    steps: list[ToolCall]
    final_output: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tool_names(self) -> list[str]:
        return [s.name for s in self.steps]

    @property
    def tool_outputs(self) -> list[str]:
        outputs: list[str] = []
        for step in self.steps:
            if step.output is not None:
                outputs.append(
                    step.output
                    if isinstance(step.output, str)
                    else json.dumps(step.output, sort_keys=True, default=str)
                )
        return outputs

    @classmethod
    def from_raw(
        cls,
        raw: Trajectory | list[dict[str, Any]] | dict[str, Any],
        final_output: str | None = None,
    ) -> Trajectory:
        """Adapt raw dicts, OpenAI/Anthropic message traces, or Trajectory objects."""
        if isinstance(raw, Trajectory):
            if final_output is not None and raw.final_output is None:
                return Trajectory(
                    steps=raw.steps,
                    final_output=final_output,
                    metadata=raw.metadata,
                )
            return raw

        if isinstance(raw, dict):
            raw_steps = raw.get("steps") or raw.get("tool_calls") or []
            steps_list: list[dict[str, Any]] = (
                list(raw_steps) if isinstance(raw_steps, list) else []
            )
            resolved_final = final_output or raw.get("final_output") or raw.get("output")
            return cls.from_raw(steps_list, final_output=resolved_final)

        steps: list[ToolCall] = []
        extracted_final = final_output
        tool_outputs_by_id: dict[str, Any] = {}

        # First pass: collect OpenAI/Anthropic tool result messages if present
        for item in raw:
            if item.get("role") == "tool" and "tool_call_id" in item:
                tool_outputs_by_id[str(item["tool_call_id"])] = item.get("content")
            elif item.get("type") == "tool_result" and "tool_use_id" in item:
                tool_outputs_by_id[str(item["tool_use_id"])] = item.get("content")

        for item in raw:
            # Simple dict shape: {"tool": "search", "args": {...}, "output": ...}
            if "tool" in item or "name" in item:
                tool_name = str(item.get("tool") or item.get("name"))
                raw_args = item.get("args", item.get("arguments", item.get("input", {})))
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {"value": raw_args}
                steps.append(ToolCall(name=tool_name, args=parsed_args, output=item.get("output")))
                continue

            # OpenAI assistant message shape: {"role": "assistant", "tool_calls": [...], "content": ...}
            if item.get("role") == "assistant":
                for tc in item.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    tc_id = str(tc.get("id", ""))
                    raw_args = fn.get("arguments", "{}")
                    parsed_args = (
                        json.loads(raw_args)
                        if isinstance(raw_args, str) and raw_args.strip()
                        else (raw_args if isinstance(raw_args, dict) else {})
                    )
                    steps.append(
                        ToolCall(
                            name=str(fn.get("name", "")),
                            args=parsed_args,
                            output=tool_outputs_by_id.get(tc_id),
                        )
                    )
                if item.get("content") and not item.get("tool_calls") and extracted_final is None:
                    extracted_final = str(item["content"])

        return cls(steps=steps, final_output=extracted_final)


def _check_subsequence(actual_names: list[str], expected_order: list[str]) -> bool:
    it = iter(actual_names)
    return all(target in it for target in expected_order)


def assert_trajectory(
    trajectory: Trajectory | list[dict[str, Any]] | dict[str, Any],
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
    semantic_fixture: SemanticFixture | None = None,
) -> Trajectory:
    """Assert deterministic and semantic behavioral invariants on an AI agent trajectory.

    Checks:
      1. Required tools were called.
      2. Forbidden tools were NOT called.
      3. Tool call ordering (`strict` exact match, `in_order` subsequence, `unordered` superset).
      4. `max_steps` ceiling to prevent runaway execution.
      5. `max_repeated_tool_calls` loop detection (flags identical `(tool, args)` repeats).
      6. `arg_matchers` validating tool arguments with mixed exact + `SemanticMatcher` fields.
      7. Optional `grounded_in_tool_outputs` verifying `final_output` is supported by tool outputs.

    Returns:
        Normalized `Trajectory` on success.
    """
    if order_mode not in ("strict", "in_order", "unordered"):
        raise ValueError(
            f"order_mode must be 'strict', 'in_order', or 'unordered', got: {order_mode!r}"
        )

    start = time.perf_counter()
    traj = Trajectory.from_raw(trajectory, final_output=final_output)
    called_names = traj.tool_names
    failures: list[str] = []

    if required_tools:
        missing = [t for t in required_tools if t not in called_names]
        if missing:
            failures.append(f"  - Missing required tool(s): {missing} (called: {called_names})")

    if forbidden_tools:
        used_forbidden = [t for t in forbidden_tools if t in called_names]
        if used_forbidden:
            failures.append(
                f"  - Forbidden tool(s) invoked: {used_forbidden} (called: {called_names})"
            )

    if expected_order is not None:
        if order_mode == "strict" and called_names != expected_order:
            failures.append(
                f"  - Tool order mismatch (strict): expected {expected_order}, got {called_names}"
            )
        elif order_mode == "in_order" and not _check_subsequence(called_names, expected_order):
            failures.append(
                f"  - Tool order mismatch (in_order): expected subsequence {expected_order}, "
                f"got {called_names}"
            )
        elif order_mode == "unordered" and not set(expected_order).issubset(set(called_names)):
            failures.append(
                f"  - Missing tools from expected set (unordered): {expected_order}, "
                f"got {called_names}"
            )

    if max_steps is not None and len(traj.steps) > max_steps:
        failures.append(
            f"  - Step limit exceeded: {len(traj.steps)} steps (max allowed: {max_steps})"
        )

    if max_repeated_tool_calls is not None:
        counts: dict[str, int] = {}
        for step in traj.steps:
            sig = step.signature()
            counts[sig] = counts.get(sig, 0) + 1
        loops = {sig: cnt for sig, cnt in counts.items() if cnt > max_repeated_tool_calls}
        if loops:
            failures.append(
                f"  - Agent tool-call loop detected (max repeats={max_repeated_tool_calls}): {loops}"
            )

    if arg_matchers:
        for tool_name, expected_args in arg_matchers.items():
            matching_calls = [s for s in traj.steps if s.name == tool_name]
            if not matching_calls:
                failures.append(f"  - Tool {tool_name!r} not found for argument validation")
                continue
            matched_any = False
            last_err = ""
            for call in matching_calls:
                try:
                    assert_semantic_json(call.args, expected_args, fixture=semantic_fixture)
                    matched_any = True
                    break
                except AssertionError as exc:
                    last_err = str(exc)
            if not matched_any:
                failures.append(
                    f"  - Tool {tool_name!r} arguments failed semantic validation:\n    {last_err}"
                )

    if grounded_in_tool_outputs and not failures:
        if not traj.final_output:
            failures.append("  - grounded_in_tool_outputs=True requires final_output on trajectory")
        elif not traj.tool_outputs:
            failures.append("  - grounded_in_tool_outputs=True requires at least one tool output")
        elif semantic_fixture is not None:
            try:
                semantic_fixture.assert_grounded(
                    actual=traj.final_output,
                    evidence=traj.tool_outputs,
                    mode=grounding_mode,
                    pass_threshold=grounding_threshold,
                )
            except AssertionError as exc:
                failures.append(f"  - Final output not grounded in tool outputs:\n{exc}")

    passed = len(failures) == 0
    if semantic_fixture is not None:
        semantic_fixture.reporter.record(
            AssertionRecord(
                test_id=semantic_fixture.test_id,
                assertion_type="assert_trajectory",
                tier="hybrid" if grounded_in_tool_outputs else "deterministic",
                passed=passed,
                score=1.0 if passed else 0.0,
                threshold=1.0,
                model="trajectory-checker",
                latency_ms=(time.perf_counter() - start) * 1000.0,
                details={"steps": len(traj.steps), "tools": called_names},
            )
        )

    if not passed:
        raise AssertionError(
            f"Agent trajectory assertion failed ({len(failures)} violation(s)):\n"
            + "\n".join(failures)
        )

    return traj
