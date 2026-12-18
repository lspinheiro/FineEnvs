"""Episode state machine, reward math, and 6-tool controller for QORL."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .pg_engine import CachedQueryInfo, TimingEvaluationResult
from .schema import (
    ColumnStatsResponse,
    EvalStatus,
    EvaluateCandidateResponse,
    HintStatus,
    InspectRelationResponse,
    PlanAction,
    PlanResponse,
    TerminalActionResponse,
)

TIE_BAND = 0.05
SPEEDUP_MIN = 0.1
SPEEDUP_MAX = 10.0
TRUNCATION_PENALTY = -0.50
TIMED_OUT_REWARD = math.log(SPEEDUP_MIN)
DEFAULT_MAX_TURNS = 15
DEFAULT_MAX_CANDIDATES = 5


class TimingBackend(Protocol):
    """Protocol implemented by PostgresTimingEngine (and test fakes)."""

    def inspect_relation(
        self, relation: str, allowed_relations: Sequence[str]
    ) -> InspectRelationResponse: ...

    def get_column_stats(
        self,
        relation: str,
        columns: Sequence[str] | None,
        *,
        allowed_relations: Sequence[str],
        default_columns: Sequence[str] = (),
    ) -> ColumnStatsResponse: ...

    def get_default_plan(self, query_info: CachedQueryInfo) -> PlanResponse: ...

    async def evaluate_candidate(
        self,
        *,
        query_info: CachedQueryInfo,
        plan_action: PlanAction | dict[str, Any],
        session_id: str,
        episode_id: str,
        run_id: str,
        can_run_timed: Any = None,
    ) -> TimingEvaluationResult: ...


def compute_candidate_reward(
    eval_status: EvalStatus,
    clipped_speedup: float | None,
) -> tuple[float, bool]:
    """Compute (terminal_reward, tie_band_hit) for a finish(candidate_id) selection."""
    if eval_status == "TIMED_OUT":
        return TIMED_OUT_REWARD, False
    if eval_status != "MEASURED" or clipped_speedup is None:
        raise ValueError(
            f"Cannot compute terminal reward for eval_status={eval_status!r}"
        )
    s = max(SPEEDUP_MIN, min(SPEEDUP_MAX, float(clipped_speedup)))
    if abs(s - 1.0) <= TIE_BAND:
        return 0.0, True
    return math.log(s), False


@dataclass
class EvaluatedCandidateRecord:
    """In-episode record for one evaluated candidate plan."""

    candidate_id: str
    hint_status: HintStatus
    eval_status: EvalStatus
    plan_hash: str | None
    plan_summary: dict[str, Any] | None
    plan_truncated: bool
    default_median_ms: float | None
    candidate_median_ms: float | None
    speedup: float | None
    tie_band_hit: bool
    default_disp_ratio: float | None
    default_adj_gt5pct: bool
    diagnostics: list[str] = field(default_factory=list)


class QorlEpisodeController:
    """Per-episode state machine enforcing budgets, single-emission rewards, and telemetry."""

    def __init__(
        self,
        backend: TimingBackend,
        *,
        session_id: str,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_candidates: int = DEFAULT_MAX_CANDIDATES,
    ) -> None:
        self._backend = backend
        self.session_id = session_id
        self.max_turns = max_turns
        self.max_candidates = max_candidates

        self.query_info: CachedQueryInfo | None = None
        self.episode_id: str = ""
        self.run_id: str = "default"
        self.turns_used: int = 0
        self.timed_candidates_used: int = 0
        self._candidate_seq: int = 0
        self.candidates: dict[str, EvaluatedCandidateRecord] = {}

        self.done: bool = False
        self.terminal_reward: float | None = None
        self.terminal_reason: str | None = None
        self.selected_candidate_id: str | None = None
        self._reward_emitted: bool = False
        self.infra_error: str | None = None

        # Episode telemetry counters
        self.hint_applied_count: int = 0
        self.hint_ignored_count: int = 0
        self.default_equiv_count: int = 0
        self.timeout_count: int = 0
        self.tie_band_count: int = 0
        self.keep_default_used: bool = False
        self.selected_speedup: float | None = None
        self.default_disp_ratios: list[float] = []
        self.default_adj_gt5pct_flags: list[bool] = []
        self.default_median_ms_samples: list[float] = []

    def reset(
        self,
        query_info: CachedQueryInfo,
        *,
        episode_id: str,
        run_id: str = "default",
    ) -> dict[str, Any]:
        """Start a fresh episode for one benchmark query and return the reset observation payload."""
        self.query_info = query_info
        self.episode_id = episode_id
        self.run_id = run_id
        self.turns_used = 0
        self.timed_candidates_used = 0
        self._candidate_seq = 0
        self.candidates.clear()

        self.done = False
        self.terminal_reward = None
        self.terminal_reason = None
        self.selected_candidate_id = None
        self._reward_emitted = False
        self.infra_error = None

        self.hint_applied_count = 0
        self.hint_ignored_count = 0
        self.default_equiv_count = 0
        self.timeout_count = 0
        self.tie_band_count = 0
        self.keep_default_used = False
        self.selected_speedup = None
        self.default_disp_ratios.clear()
        self.default_adj_gt5pct_flags.clear()
        self.default_median_ms_samples.clear()

        return {
            "query_id": query_info.query.query_id,
            "split": query_info.query.split,
            "sql": query_info.query.sql,
            "legal_aliases": list(query_info.query.legal_aliases),
            "relations": list(query_info.query.relations),
            "alias_to_relation": dict(query_info.alias_to_relation),
            "max_turns": self.max_turns,
            "max_candidates": self.max_candidates,
            "episode_id": episode_id,
            "run_id": run_id,
        }

    def consume_step_reward(self) -> float | None:
        """Emit the terminal reward exactly once; subsequent calls return None."""
        if self.done and not self._reward_emitted:
            self._reward_emitted = True
            return self.terminal_reward
        return None

    def telemetry_snapshot(self) -> dict[str, Any]:
        """Return episode telemetry dictionary for OpenEnv metadata and Miles logging."""
        return {
            "query_id": self.query_info.query.query_id if self.query_info else None,
            "episode_id": self.episode_id,
            "run_id": self.run_id,
            "turns_used": self.turns_used,
            "timed_candidates_used": self.timed_candidates_used,
            "hint_applied_count": self.hint_applied_count,
            "hint_ignored_count": self.hint_ignored_count,
            "default_equiv_count": self.default_equiv_count,
            "timeout_count": self.timeout_count,
            "tie_band_count": self.tie_band_count,
            "keep_default_used": self.keep_default_used,
            "terminal_reason": self.terminal_reason,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_speedup": self.selected_speedup,
            "default_disp_ratios": list(self.default_disp_ratios),
            "default_adj_gt5pct_flags": list(self.default_adj_gt5pct_flags),
            "default_median_ms_samples": list(self.default_median_ms_samples),
            "infra_error": self.infra_error,
        }

    def _check_ready(self) -> str | None:
        if self.query_info is None:
            return "Episode not initialized. Call reset() first."
        if self.done:
            return "Episode already finished"
        return None

    def _consume_turn_and_check_truncation(self) -> None:
        self.turns_used += 1
        if not self.done and self.turns_used >= self.max_turns:
            self.done = True
            self.terminal_reason = "max_turns_exceeded"
            self.terminal_reward = TRUNCATION_PENALTY

    def inspect_relation(self, relation: str) -> InspectRelationResponse:
        err = self._check_ready()
        if err is not None:
            return InspectRelationResponse(ok=False, error=err, relation=relation)
        assert self.query_info is not None
        resp = self._backend.inspect_relation(relation, self.query_info.query.relations)
        self._consume_turn_and_check_truncation()
        return resp

    def get_column_stats(
        self,
        relation: str,
        columns: Sequence[str] | None = None,
    ) -> ColumnStatsResponse:
        err = self._check_ready()
        if err is not None:
            return ColumnStatsResponse(ok=False, error=err, relation=relation)
        assert self.query_info is not None
        default_cols = sorted(
            self.query_info.referenced_columns.get(relation.strip().lower(), set())
        )
        resp = self._backend.get_column_stats(
            relation,
            columns,
            allowed_relations=self.query_info.query.relations,
            default_columns=default_cols,
        )
        self._consume_turn_and_check_truncation()
        return resp

    def get_plan(self, candidate_id: str | None = None) -> PlanResponse:
        err = self._check_ready()
        if err is not None:
            return PlanResponse(ok=False, error=err, candidate_id=candidate_id)
        assert self.query_info is not None

        if candidate_id is None:
            resp = self._backend.get_default_plan(self.query_info)
        else:
            rec = self.candidates.get(candidate_id)
            if rec is None or rec.plan_summary is None:
                resp = PlanResponse(
                    ok=False,
                    error=f"Unknown or unparsed candidate_id '{candidate_id}'",
                    candidate_id=candidate_id,
                )
            else:
                resp = PlanResponse(
                    ok=True,
                    candidate_id=candidate_id,
                    plan_hash=rec.plan_hash or "",
                    plan_summary=rec.plan_summary,
                    truncated=rec.plan_truncated,
                )

        self._consume_turn_and_check_truncation()
        return resp

    async def evaluate_candidate(
        self,
        plan_action: PlanAction | dict[str, Any],
    ) -> EvaluateCandidateResponse:
        err = self._check_ready()
        if err is not None:
            return EvaluateCandidateResponse(
                ok=False,
                error=err,
                hint_status="SYNTAX_ERROR",
                eval_status="SKIPPED",
            )
        assert self.query_info is not None

        budget_exhausted = self.timed_candidates_used >= self.max_candidates
        result = await self._backend.evaluate_candidate(
            query_info=self.query_info,
            plan_action=plan_action,
            session_id=self.session_id,
            episode_id=self.episode_id,
            run_id=self.run_id,
            can_run_timed=lambda: self.timed_candidates_used < self.max_candidates,
        )

        # If a valid non-default candidate arrived after max_candidates timed evaluations were used
        if (
            budget_exhausted
            and result.hint_status == "APPLIED_ALL"
            and result.eval_status == "SKIPPED"
        ):
            self._consume_turn_and_check_truncation()
            return EvaluateCandidateResponse(
                ok=False,
                error=(
                    f"Candidate evaluation budget exhausted (max {self.max_candidates} timed "
                    "candidates). Call finish(candidate_id) or keep_default()."
                ),
                hint_status="APPLIED_ALL",
                eval_status="SKIPPED",
                plan_summary=result.plan_summary,
                diagnostics=list(result.diagnostics),
            )

        self._candidate_seq += 1
        candidate_id = f"cand_{self._candidate_seq}"

        if result.hint_status == "APPLIED_ALL":
            self.hint_applied_count += 1
        elif result.hint_status in {"PARTIAL_IGNORED", "ERROR_HINT"}:
            self.hint_ignored_count += 1

        if result.eval_status == "DEFAULT_EQUIVALENT":
            self.default_equiv_count += 1
        elif result.eval_status in {"MEASURED", "TIMED_OUT"}:
            self.timed_candidates_used += 1
            if result.eval_status == "TIMED_OUT":
                self.timeout_count += 1
            if result.tie_band_hit:
                self.tie_band_count += 1
            if result.default_disp_ratio is not None:
                self.default_disp_ratios.append(result.default_disp_ratio)
            if result.default_median_ms is not None:
                self.default_median_ms_samples.append(result.default_median_ms)
                self.default_adj_gt5pct_flags.append(result.default_adj_gt5pct)

        rec = EvaluatedCandidateRecord(
            candidate_id=candidate_id,
            hint_status=result.hint_status,
            eval_status=result.eval_status,
            plan_hash=result.plan_hash,
            plan_summary=result.plan_summary,
            plan_truncated=result.plan_truncated,
            default_median_ms=result.default_median_ms,
            candidate_median_ms=result.candidate_median_ms,
            speedup=result.speedup,
            tie_band_hit=result.tie_band_hit,
            default_disp_ratio=result.default_disp_ratio,
            default_adj_gt5pct=result.default_adj_gt5pct,
            diagnostics=list(result.diagnostics),
        )
        self.candidates[candidate_id] = rec

        ok = result.hint_status != "SYNTAX_ERROR" and result.hint_status != "ERROR_HINT"
        error_msg: str | None = None
        if not ok:
            error_msg = (
                "; ".join(result.diagnostics) or f"Hint failed ({result.hint_status})"
            )

        self._consume_turn_and_check_truncation()
        return EvaluateCandidateResponse(
            ok=ok,
            error=error_msg,
            candidate_id=candidate_id,
            hint_status=result.hint_status,
            eval_status=result.eval_status,
            plan_summary=result.plan_summary,
            default_median_ms=result.default_median_ms,
            candidate_median_ms=result.candidate_median_ms,
            speedup=result.speedup,
            tie_band_hit=result.tie_band_hit,
            default_disp_ratio=result.default_disp_ratio,
            default_adj_gt5pct=result.default_adj_gt5pct,
            diagnostics=list(result.diagnostics),
        )

    def keep_default(self) -> TerminalActionResponse:
        err = self._check_ready()
        if err is not None:
            return TerminalActionResponse(
                ok=False,
                error=err,
                selected_candidate_id=None,
                terminal_reason="already_finished" if self.done else "not_initialized",
                reward=None,
                done=self.done,
            )

        self.turns_used += 1
        self.done = True
        self.keep_default_used = True
        self.selected_candidate_id = None
        self.selected_speedup = 1.0
        self.terminal_reason = "keep_default"
        self.terminal_reward = 0.0
        return TerminalActionResponse(
            ok=True,
            selected_candidate_id=None,
            terminal_reason="keep_default",
            reward=0.0,
            done=True,
        )

    def finish(self, candidate_id: str) -> TerminalActionResponse:
        err = self._check_ready()
        if err is not None:
            return TerminalActionResponse(
                ok=False,
                error=err,
                selected_candidate_id=None,
                terminal_reason="already_finished" if self.done else "not_initialized",
                reward=None,
                done=self.done,
            )

        rec = self.candidates.get(candidate_id)
        if rec is None or rec.eval_status not in {"MEASURED", "TIMED_OUT"}:
            self._consume_turn_and_check_truncation()
            reason = (
                f"Unknown candidate_id '{candidate_id}'"
                if rec is None
                else f"Candidate '{candidate_id}' has eval_status='{rec.eval_status}'; "
                "only MEASURED or TIMED_OUT candidates can be submitted to finish()."
            )
            return TerminalActionResponse(
                ok=False,
                error=reason,
                selected_candidate_id=None,
                terminal_reason="max_turns_exceeded"
                if self.done
                else "invalid_candidate",
                reward=self.terminal_reward if self.done else None,
                done=self.done,
            )

        reward, tie_hit = compute_candidate_reward(rec.eval_status, rec.speedup)
        self.turns_used += 1
        self.done = True
        self.selected_candidate_id = candidate_id
        self.selected_speedup = (
            1.0 if tie_hit else (rec.speedup if rec.speedup else SPEEDUP_MIN)
        )
        self.terminal_reward = reward
        if rec.eval_status == "TIMED_OUT":
            self.terminal_reason = "finish_timed_out"
        elif tie_hit:
            self.terminal_reason = "finish_tie_band"
        else:
            self.terminal_reason = "finish_measured"

        return TerminalActionResponse(
            ok=True,
            selected_candidate_id=candidate_id,
            terminal_reason=self.terminal_reason,
            reward=reward,
            done=True,
        )
