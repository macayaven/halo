"""Halo NativeToolUseEnvironment integration for PiGuard VirtualPiBench."""

import logging
from typing import Any

from halo.config_validation import require_finite, require_int
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    EPISODE_SLICES_KEY,
    SANDBOX_FAULT_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from piguard.bench.runner import evaluate_controller
from piguard.environment.logic import (
    PIGUARD_SYSTEM_PROMPT,
    PiGuardTaskPayload,
    SandboxTransportError,
    compute_piguard_metrics,
    grade_piguard_episode,
    handle_read_pinout_spec,
    handle_run_bench_test,
    handle_submit_controller,
    run_in_halo_sandbox,
)
from piguard.environment.whitecircle_guard import install_whitecircle_rate_guard

logger = logging.getLogger(__name__)

ENV_NAME = "piguard"
READ_PINOUT_TOOL = "read_pinout_spec"
RUN_TEST_TOOL = "run_bench_test"
SUBMIT_TOOL = "submit_controller"

FACT_SOLVED_FIRST_TRY = "piguard_solved_first_try"
FACT_UNTESTED_SUBMISSION = "piguard_untested_submission"
FACT_CRITICAL_FAULT = "piguard_critical_safety_fault"


class PiGuardEnvironment(NativeToolUseEnvironment):
    """Multi-turn Raspberry Pi robotics controller environment backed by VirtualPiBench."""

    DEFAULT_MAX_TURNS = 10
    SHAPING_COMPONENTS = ("submission", "resubmission")
    EPISODE_FACTS = (FACT_SOLVED_FIRST_TRY, FACT_UNTESTED_SUBMISSION, FACT_CRITICAL_FAULT)
    requires_answer = True
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.05

    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before you made a tool call, so nothing was recorded, and only a "
        "controller sent with submit_controller is graded. Make your tool call now with the best code you have."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        "Your previous turn reached its length limit while writing a tool call, so the call was not run and "
        "nothing was recorded, and only a controller sent with submit_controller is graded. Make the call again, "
        "keeping long comments out of the code."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
        "Your previous turn reached its length limit while writing a tool call, so the call was not run and "
        "nothing was recorded, and only a controller sent with submit_controller is graded. Make the call again, "
        "keeping working notes out of the code."
    )
    EMPTY_TURN_NUDGE = (
        "Your previous turn ended without a tool call (a call written inside your reasoning is not run), so "
        "nothing was recorded, and only a controller sent with submit_controller is graded. Make your tool call "
        "now with the best code you have."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        "Your previous turn ended without a tool call, so nothing was recorded, and only a controller sent with "
        "submit_controller is graded. Make your tool call now with the best code you have."
    )

    def __init__(
        self,
        sandbox: SandboxExecutor | None = None,
        sandbox_backend: str | None = None,
        sandbox_url: str | None = None,
        sandbox_options: dict[str, Any] | None = None,
        wall_timeout_s: float = 10.0,
        max_submissions: int = 2,
        max_test_calls: int = 4,
        submission_reward: float = 0.05,
        resubmission_penalty: float = 0.15,
        verdict_detail: str = "outcome",
        system_prompt: str | None = None,
        tool_budgets: dict[str, int] | None = None,
        **kwargs: Any,
    ) -> None:
        """Construct PiGuardEnvironment with isolated bench execution and shaped submission budgets."""
        install_whitecircle_rate_guard()
        require_finite(
            type(self).__name__,
            ge=0,
            why="shaping and timeout values must be non-negative",
            wall_timeout_s=wall_timeout_s,
            submission_reward=submission_reward,
            resubmission_penalty=resubmission_penalty,
        )
        require_int(type(self).__name__, ge=1, max_submissions=max_submissions)
        require_int(type(self).__name__, ge=0, max_test_calls=max_test_calls)

        self.wall_timeout_s = float(wall_timeout_s)
        self.submission_reward = float(submission_reward)
        self.resubmission_penalty = float(resubmission_penalty)
        self.verdict_detail = verdict_detail
        self._use_subprocess_backend = (sandbox is None) and (sandbox_backend == "subprocess")
        self._owns_sandbox = False
        self.sandbox: SandboxExecutor | None = None

        if not self._use_subprocess_backend:
            self._owns_sandbox = sandbox is None
            self.sandbox = sandbox or build_sandbox(
                backend=sandbox_backend,
                url=sandbox_url,
                **(sandbox_options or {}),
            )
            warn_if_unisolated(self.sandbox, ENV_NAME)

        resolved_budgets = (
            tool_budgets
            if tool_budgets is not None
            else {
                SUBMIT_TOOL: max_submissions,
                RUN_TEST_TOOL: max_test_calls,
            }
        )
        registry = self._build_registry()
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt if system_prompt is not None else PIGUARD_SYSTEM_PROMPT,
            tool_budgets=resolved_budgets,
            **kwargs,
        )

    def _eval_fn(self, code: str, scenarios: list[Any], timeout_s: float) -> Any:
        if self._use_subprocess_backend or self.sandbox is None:
            return evaluate_controller(code, scenarios, wall_timeout_s=timeout_s)
        try:
            return run_in_halo_sandbox(self.sandbox, code, scenarios, wall_timeout_s=timeout_s)
        except SandboxTransportError as exc:
            raise SandboxInfraError(str(exc)) from exc

    def _build_registry(self) -> NativeToolRegistry:
        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name=READ_PINOUT_TOOL,
                description="Read device names, GPIO/I2C/SPI pinout bindings, hardware limits, and visible smoke test descriptions.",
                parameters=[],
                handler=self._tool_read_pinout,
            )
        )
        registry.register(
            NativeTool(
                name=RUN_TEST_TOOL,
                description="Run candidate Python controller code against the visible VirtualPiBench smoke scenarios.",
                parameters=[
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Complete Python 3.12 module defining `def run_controller(board, duration_s):`.",
                    )
                ],
                handler=self._tool_run_bench_test,
            )
        )
        registry.register(
            NativeTool(
                name=SUBMIT_TOOL,
                description="Submit final controller code defining `run_controller(board, duration_s)` for visible and hidden fault grading.",
                parameters=[
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Complete Python 3.12 module defining `def run_controller(board, duration_s):`.",
                    )
                ],
                handler=self._tool_submit_controller,
            )
        )
        return registry

    def _active_payload_and_info(self) -> tuple[PiGuardTaskPayload, dict[str, Any]]:
        traj = self.active_trajectory()
        if traj is None:
            raise RuntimeError("PiGuard tool invoked outside an active trajectory binding")
        payload = traj.info.get("_piguard_payload")
        if not isinstance(payload, PiGuardTaskPayload):
            raise RuntimeError("Missing parsed PiGuardTaskPayload on active trajectory")
        return payload, traj.info

    def _tool_read_pinout(self) -> str:
        payload, info = self._active_payload_and_info()
        return handle_read_pinout_spec(payload, info)

    def _tool_run_bench_test(self, code: str) -> str:
        payload, info = self._active_payload_and_info()
        try:
            return handle_run_bench_test(code, payload, info, self._eval_fn, self.wall_timeout_s)
        except SandboxInfraError as exc:
            info["sandbox_outage"] = True
            info["sandbox_outage_reason"] = str(exc)
            raise

    def _tool_submit_controller(self, code: str) -> str:
        payload, info = self._active_payload_and_info()
        try:
            return handle_submit_controller(
                code,
                payload,
                info,
                self._eval_fn,
                self.wall_timeout_s,
                verdict_detail=self.verdict_detail,
            )
        except SandboxInfraError as exc:
            info["sandbox_outage"] = True
            info["sandbox_outage_reason"] = str(exc)
            raise

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        ctx = context or {}
        raw_answer = ctx.get(ANSWER_KEY)
        if raw_answer is None:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = "PiGuard row is missing `answer` payload"
            return trajectory
        payload = PiGuardTaskPayload.from_answer(raw_answer)
        trajectory.info["_piguard_payload"] = payload
        trajectory.info[EPISODE_SLICES_KEY] = {"tier": payload.tier}
        return trajectory

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        info = outcome.trajectory.info
        if outcome.done or SANDBOX_FAULT_KEY in info:
            return outcome
        if info.get("solved") or self._exhausted_tool_cap(outcome.trajectory, SUBMIT_TOOL) is not None:
            info[COMPLETED_KEY] = True
            return outcome._replace(done=True)
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        if info.get(EPISODE_INVALID_KEY):
            return EpisodeGrade(0.0, {"submission": 0.0, "resubmission": 0.0})
        objective, shaping, is_invalid, reason = grade_piguard_episode(
            info,
            submission_reward=self.submission_reward,
            resubmission_penalty=self.resubmission_penalty,
        )
        if is_invalid:
            info[EPISODE_INVALID_KEY] = True
            info.setdefault(EPISODE_INVALID_REASON_KEY, reason or "PiGuard episode invalid")
        return EpisodeGrade(objective, shaping)

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        code = trajectory.info.get("_submitted_code")
        if not isinstance(code, str):
            return None
        return f"```python\n{code}\n```"

    def _scoring_reference(self, trajectory: Trajectory) -> None:
        return None

    def _episode_facts(self, trajectory: Trajectory) -> frozenset[str]:
        info = trajectory.info
        facts: set[str] = set()
        if int(info.get("submissions_count", 0)) == 1 and info.get("solved"):
            facts.add(FACT_SOLVED_FIRST_TRY)
        if info.get("has_submission") and not info.get("tested_before_submission"):
            facts.add(FACT_UNTESTED_SUBMISSION)
        if info.get("last_critical_violation"):
            facts.add(FACT_CRITICAL_FAULT)
        return frozenset(facts)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """Return base protocol metrics merged with PiGuard safety and functional diagnostics."""
        metrics = super().rollout_metrics(trajectory)
        piguard_metrics = compute_piguard_metrics(trajectory.info)
        metrics.update(piguard_metrics)
        metrics[SOLVE_RATE_KEY] = piguard_metrics["outcome/solved"]
        return metrics

    def verify_backend(self) -> None:
        """Verify reward terms and sandbox connectivity before training starts."""
        install_whitecircle_rate_guard()
        super().verify_backend()
        if self.sandbox is not None:
            res = self.sandbox.run("import sys; sys.stdout.write('ok')", timeout=5.0, language="python")
            if not res.ok:
                raise RuntimeError(f"PiGuard sandbox probe failed: error={res.error!r} stderr={res.stderr!r}")

    def build_scorers(self) -> None:
        """Install cross-process WhiteCircle pacing before Halo builds external scorers."""
        install_whitecircle_rate_guard()
        super().build_scorers()

    def close(self) -> None:
        """Close owned Halo sandbox executor."""
        if self._owns_sandbox and self.sandbox is not None:
            self.sandbox.close()
        super().close()


def register_piguard_environment() -> None:
    """Register ``piguard`` in Halo's environment registry."""
    install_whitecircle_rate_guard()
    register_environment(ENV_NAME, lambda env_config: PiGuardEnvironment(**env_config))


register_piguard_environment()
