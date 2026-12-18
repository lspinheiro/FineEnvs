"""QORL OpenEnv MCPEnvironment exposing the 6 qo-agent FastMCP tools."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastmcp import FastMCP

from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import (
    CallToolAction,
    CallToolObservation,
    ToolError,
    ToolErrorType,
)
from openenv.core.env_server.types import (
    Action,
    EnvironmentMetadata,
    Observation,
    State,
)

_QORL_ROOT = str(Path(__file__).resolve().parents[2])
if _QORL_ROOT not in sys.path:
    sys.path.append(_QORL_ROOT)

from core.controller import QorlEpisodeController  # noqa: E402
from core.pg_engine import (  # noqa: E402
    DefaultQueryTimeoutError,
    LeaseTimeoutError,
    PostgresTimingEngine,
)
from core.schema import EvaluateCandidateResponse  # noqa: E402

LOGGER = logging.getLogger(__name__)

EVALUATE_CANDIDATE_TIMEOUT_S = 180.0
DEFAULT_TOOL_TIMEOUT_S = 30.0


class _SessionRegistry:
    """Thread-safe registry of live QorlEnvironment instances for /sessions/cancel_all."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._envs: dict[str, QorlEnvironment] = {}

    def register(self, env: QorlEnvironment) -> None:
        with self._lock:
            self._envs[env.session_id] = env

    def unregister(self, session_id: str) -> None:
        with self._lock:
            self._envs.pop(session_id, None)

    def mark_cancelled(
        self,
        *,
        run_id: str | None = None,
        episode_id: str | None = None,
    ) -> list[QorlEnvironment]:
        matched: list[QorlEnvironment] = []
        with self._lock:
            for env in self._envs.values():
                match_run = run_id is None or env.run_id == run_id
                match_ep = episode_id is None or env.episode_id == episode_id
                if match_run and match_ep:
                    env.mark_cancelled()
                    matched.append(env)
        return matched


SESSION_REGISTRY = _SessionRegistry()

_RUNTIME_STATE: dict[str, Any] = {
    "engine": None,
    "default_split": "small",
}


def configure_runtime(
    engine: PostgresTimingEngine, *, default_split: str = "small"
) -> None:
    """Bind the shared PostgresTimingEngine instance used by all QorlEnvironment sessions."""
    _RUNTIME_STATE["engine"] = engine
    _RUNTIME_STATE["default_split"] = default_split


def get_shared_engine() -> PostgresTimingEngine:
    engine = _RUNTIME_STATE["engine"]
    if engine is None:
        raise RuntimeError("QORL runtime engine has not been configured yet")
    return engine


class QorlEnvironment(MCPEnvironment):
    """Stateful PostgreSQL 16 query-plan search environment over FastMCP + OpenEnv."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self, engine: PostgresTimingEngine | None = None) -> None:
        self._engine = engine or get_shared_engine()
        self._session_id = str(uuid4())
        self._episode_id = str(uuid4())
        self._run_id = "default"
        self._step_count = 0
        self._cancelled = False
        self._controller = QorlEpisodeController(
            self._engine,
            session_id=self._session_id,
            max_turns=self._engine.profile.max_turns,
            max_candidates=self._engine.profile.max_candidates,
        )

        mcp = FastMCP("qorl_env")

        @mcp.tool()
        def inspect_relation(relation: str) -> dict[str, Any]:
            """Inspect columns, indexes, and row/page estimates for one relation in the query schema.

            Args:
                relation: Base table name referenced by the active query.
            """
            return self._controller.inspect_relation(relation).model_dump()

        @mcp.tool()
        def get_column_stats(
            relation: str,
            columns: list[str] | None = None,
        ) -> dict[str, Any]:
            """Inspect bounded pg_stats (null_frac, n_distinct, MCVs, histograms) for a relation.

            Args:
                relation: Base table name referenced by the active query.
                columns: Optional list of column names (defaults to columns referenced by the query).
            """
            return self._controller.get_column_stats(relation, columns).model_dump()

        @mcp.tool()
        def get_plan(candidate_id: str | None = None) -> dict[str, Any]:
            """Return a bounded physical plan tree for PostgreSQL's default plan or a candidate.

            Args:
                candidate_id: Candidate ID from a previous evaluate_candidate call, or None for default.
            """
            return self._controller.get_plan(candidate_id).model_dump()

        @mcp.tool()
        async def evaluate_candidate(plan_action: dict[str, Any]) -> dict[str, Any]:
            """Validate, compile, and time a pg_hint_plan candidate against PostgreSQL's default plan.

            Args:
                plan_action: Dict with optional keys `leading` (flat list of >=2 aliases or strictly
                    binary nested [outer, inner] list), `join_methods` (`[{tables, method}]`), and
                    `scan_methods` (`[{table, method, index?}]`). At least one directive is required.
            """
            try:
                resp = await self._controller.evaluate_candidate(plan_action)
                return resp.model_dump()
            except (DefaultQueryTimeoutError, LeaseTimeoutError) as exc:
                self._controller.infra_error = str(exc)
                self._controller.done = True
                self._controller.terminal_reason = "infra_error"
                self._controller.terminal_reward = None
                return EvaluateCandidateResponse(
                    ok=False,
                    error=str(exc),
                    hint_status="APPLIED_ALL",
                    eval_status="SKIPPED",
                    diagnostics=[str(exc)],
                ).model_dump()

        @mcp.tool()
        def keep_default() -> dict[str, Any]:
            """Terminate the episode and keep PostgreSQL's default plan (terminal reward = 0.0)."""
            return self._controller.keep_default().model_dump()

        @mcp.tool()
        def finish(candidate_id: str) -> dict[str, Any]:
            """Terminate the episode and submit a MEASURED or TIMED_OUT candidate_id.

            Args:
                candidate_id: Candidate ID returned by evaluate_candidate.
            """
            return self._controller.finish(candidate_id).model_dump()

        super().__init__(mcp)
        SESSION_REGISTRY.register(self)

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def episode_id(self) -> str:
        return self._episode_id

    @property
    def run_id(self) -> str:
        return self._run_id

    def mark_cancelled(self) -> None:
        self._cancelled = True

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        **kwargs: Any,
    ) -> Observation:
        """Reset episode state, clearing any SESSION_CANCELLED flag."""
        self._cancelled = False
        self._step_count = 0
        self._episode_id = episode_id or str(uuid4())
        self._run_id = str(kwargs.get("run_id") or "default")

        split = str(kwargs.get("split") or _RUNTIME_STATE["default_split"])
        query_id = kwargs.get("query_id")

        if query_id is None:
            query_ids = self._engine.list_query_ids(split)
            if not query_ids:
                raise ValueError(f"No queries loaded for split '{split}'")
            idx = (int(seed) % len(query_ids)) if seed is not None else 0
            query_id = query_ids[idx]

        query_info = self._engine.get_cached_query(str(query_id), split=split)
        if query_info is None:
            query_info = self._engine.get_cached_query(str(query_id))
        if query_info is None:
            raise ValueError(f"Unknown query_id='{query_id}' (split='{split}')")

        payload = self._controller.reset(
            query_info,
            episode_id=self._episode_id,
            run_id=self._run_id,
        )
        return Observation(done=False, reward=None, metadata=payload)

    def _step_impl(
        self,
        action: Action,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> Observation:
        return Observation(
            done=self._controller.done,
            reward=None,
            metadata={
                "error": (
                    f"Unsupported action type: {type(action).__name__}. "
                    "Use ListToolsAction or CallToolAction."
                ),
            },
        )

    def _cancelled_observation(self, action: CallToolAction) -> CallToolObservation:
        return CallToolObservation(
            tool_name=action.tool_name,
            result=None,
            done=True,
            reward=None,
            error=ToolError(
                error_type=ToolErrorType.EXECUTION_ERROR,
                message="SESSION_CANCELLED",
            ),
            metadata=self._controller.telemetry_snapshot(),
        )

    def _effective_timeout(
        self, action: Action, timeout_s: float | None
    ) -> float | None:
        if timeout_s is not None:
            return timeout_s
        if isinstance(action, CallToolAction):
            if action.tool_name == "evaluate_candidate":
                return EVALUATE_CANDIDATE_TIMEOUT_S
            return DEFAULT_TOOL_TIMEOUT_S
        return None

    def _attach_outcome(self, obs: Observation) -> Observation:
        obs.metadata = {
            **obs.metadata,
            "telemetry": self._controller.telemetry_snapshot(),
        }
        if self._controller.done:
            obs.done = True
            obs.reward = self._controller.consume_step_reward()
        return obs

    def step(
        self,
        action: Action,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> Observation:
        if self._cancelled and isinstance(action, CallToolAction):
            return self._cancelled_observation(action)
        self._step_count += 1
        effective_timeout = self._effective_timeout(action, timeout_s)
        obs = super().step(action, timeout_s=effective_timeout, **kwargs)
        if self._cancelled and isinstance(action, CallToolAction):
            return self._cancelled_observation(action)
        return self._attach_outcome(obs)

    async def step_async(
        self,
        action: Action,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> Observation:
        if self._cancelled and isinstance(action, CallToolAction):
            return self._cancelled_observation(action)
        self._step_count += 1
        effective_timeout = self._effective_timeout(action, timeout_s)
        obs = await super().step_async(action, timeout_s=effective_timeout, **kwargs)
        if self._cancelled and isinstance(action, CallToolAction):
            return self._cancelled_observation(action)
        return self._attach_outcome(obs)

    def close(self) -> None:
        self._cancelled = True
        SESSION_REGISTRY.unregister(self._session_id)
        try:
            self._engine.cancel_session_sync(self._session_id)
        except Exception as exc:  # pragma: no cover - defensive teardown
            LOGGER.warning("Error cancelling active PG backend on close(): %s", exc)
        super().close()

    def get_metadata(self) -> EnvironmentMetadata:
        """Return strictly OpenEnv-compliant 6-field EnvironmentMetadata (extra='forbid')."""
        return EnvironmentMetadata(
            name="qorl_env",
            description=(
                "PostgreSQL 16 + pg_hint_plan measured query-plan search environment "
                "exposing 6 qo-agent MCP tools with 3-pair timing and clipped log-speedup rewards."
            ),
            readme_content=None,
            version="0.1.0",
            author="FineEnvs QORL Contributors",
            documentation_url="https://github.com/adithya-s-k/FineEnvs",
        )

    @property
    def state(self) -> State:
        return State(
            episode_id=self._episode_id,
            step_count=self._step_count,
            done=self._controller.done,
            turns_used=self._controller.turns_used,
            timed_candidates_used=self._controller.timed_candidates_used,
            terminal_reason=self._controller.terminal_reason,
            reward=self._controller.terminal_reward if self._controller.done else None,
        )
