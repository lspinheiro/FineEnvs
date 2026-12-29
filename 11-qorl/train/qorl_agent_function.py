"""Miles agentic RL hook module for QORL (`run`, `fallback_rm`, `preflight`, `abort`)."""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from openai import AsyncOpenAI

_QORL_ROOT = str(Path(__file__).resolve().parents[1] / "envs" / "qorl")
_OPENENV_ROOT = str(Path(__file__).resolve().parents[1] / "envs" / "qorl" / "openenv")
for _p in (_QORL_ROOT, _OPENENV_ROOT):
    if _p not in sys.path:
        sys.path.append(_p)

LOGGER = logging.getLogger(__name__)

_SESSION_ID_RE = re.compile(r"/sessions/([^/]+)")

DEFAULT_ENV_URL = "http://127.0.0.1:8003"
DEFAULT_MAX_TURNS = 15
DEFAULT_MAX_ROLLOUT_TIME_S = 1200.0
DEFAULT_AGENT_MODEL = "default"


def parse_session_id(base_url: str) -> str | None:
    """Extract `<id>` from a Miles Session Server v2 URL (`.../sessions/<id>`)."""
    parsed = urlsplit(base_url)
    match = _SESSION_ID_RE.search(parsed.path)
    if match:
        return match.group(1)
    return None


def resolve_openai_session_url(base_url: str) -> str:
    """Wrap `base_url` via Miles' `openai_session_url` helper when available."""
    try:
        from miles.rollout.agentic.session import openai_session_url

        return openai_session_url(base_url)
    except ImportError:
        return f"{base_url.rstrip('/')}/v1"


def _auth_headers(api_token: str | None) -> dict[str, str]:
    if not api_token:
        return {}
    return {"Authorization": f"Bearer {api_token}"}


def _extract_agent_metrics(result: Any) -> dict[str, Any]:
    """Build compact, picklable episode metrics without touching `raw_reward`."""
    telemetry = dict(getattr(result, "telemetry", None) or {})
    turns = list(getattr(result, "turns", None) or [])

    hint_applied = 0
    hint_ignored = 0
    default_equiv = 0
    timeouts = 0
    tie_band_hit = False
    timed_candidates = 0
    selected_speedup: float | None = None
    default_median_ms: float | None = None
    default_disp_ratio: float | None = None
    default_adj_gt5pct = False

    candidates_by_id: dict[str, dict[str, Any]] = {}
    for turn in turns:
        tool_name = getattr(turn, "tool_name", "")
        payload = getattr(turn, "payload", None)
        if not isinstance(payload, dict):
            payload = {}
        if tool_name == "evaluate_candidate":
            hint_status = getattr(turn, "hint_status", None) or payload.get(
                "hint_status"
            )
            eval_status = getattr(turn, "eval_status", None) or payload.get(
                "eval_status"
            )
            if hint_status == "APPLIED_ALL":
                hint_applied += 1
            elif hint_status in {"PARTIAL_IGNORED", "SYNTAX_ERROR", "ERROR_HINT"}:
                hint_ignored += 1

            if eval_status == "DEFAULT_EQUIVALENT":
                default_equiv += 1
            elif eval_status == "TIMED_OUT":
                timeouts += 1
                timed_candidates += 1
            elif eval_status == "MEASURED":
                timed_candidates += 1

            if payload.get("tie_band_hit"):
                tie_band_hit = True
            if payload.get("default_median_ms") is not None:
                default_median_ms = float(payload["default_median_ms"])
            if payload.get("default_disp_ratio") is not None:
                cur_ratio = float(payload["default_disp_ratio"])
                default_disp_ratio = (
                    cur_ratio
                    if default_disp_ratio is None
                    else max(default_disp_ratio, cur_ratio)
                )
            if payload.get("default_adj_gt5pct"):
                default_adj_gt5pct = True

            cand_id = str(payload.get("candidate_id") or "")
            if cand_id:
                candidates_by_id[cand_id] = {
                    "speedup": payload.get("speedup"),
                    "eval_status": eval_status,
                }
        elif tool_name == "finish":
            sel_id = str(payload.get("selected_candidate_id") or "")
            if sel_id and sel_id in candidates_by_id:
                sp = candidates_by_id[sel_id].get("speedup")
                if sp is not None:
                    selected_speedup = float(sp)

    if "timed_candidates_used" in telemetry:
        timed_candidates = int(telemetry["timed_candidates_used"])
    if "default_median_ms" in telemetry and telemetry["default_median_ms"] is not None:
        default_median_ms = float(telemetry["default_median_ms"])
    if (
        "default_disp_ratio" in telemetry
        and telemetry["default_disp_ratio"] is not None
    ):
        default_disp_ratio = float(telemetry["default_disp_ratio"])
    if "default_adj_gt5pct" in telemetry:
        default_adj_gt5pct = bool(telemetry["default_adj_gt5pct"])

    terminal_reason = str(getattr(result, "terminal_reason", "") or "")
    keep_default = terminal_reason == "keep_default" or (
        bool(turns) and getattr(turns[-1], "tool_name", "") == "keep_default"
    )
    if keep_default and selected_speedup is None:
        selected_speedup = 1.0

    return {
        "total_tool_time": float(getattr(result, "total_tool_time_s", 0.0) or 0.0),
        "query_id": str(getattr(result, "query_id", "") or ""),
        "split": str(getattr(result, "split", "") or ""),
        "episode_id": str(getattr(result, "episode_id", "") or ""),
        "terminal_reason": terminal_reason,
        "infra_error": getattr(result, "infra_error", None),
        "turns_used": len(turns),
        "timed_candidates_used": timed_candidates,
        "hint_applied_count": hint_applied,
        "hint_ignored_count": hint_ignored,
        "default_equiv_count": default_equiv,
        "timeout_count": timeouts,
        "tie_band_hit": tie_band_hit,
        "keep_default": keep_default,
        "selected_speedup": selected_speedup,
        "default_median_ms": default_median_ms,
        "default_disp_ratio": default_disp_ratio,
        "default_adj_gt5pct": default_adj_gt5pct,
    }


async def run(
    base_url: str,
    prompt: Any,
    request_kwargs: dict[str, Any] | None,
    metadata: dict[str, Any] | None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Miles `--custom-agent-function-path` entrypoint executing one QORL episode."""
    del kwargs
    from client import run_llm_episode

    meta = dict(metadata or {})
    env_url = os.getenv("OPENENV_ENV_URL", DEFAULT_ENV_URL)
    api_token = os.getenv("QORL_API_TOKEN") or None
    run_id = os.getenv("QORL_RUN_ID", "default")
    max_turns = int(os.getenv("OPENENV_MAX_TURNS", str(DEFAULT_MAX_TURNS)))
    max_rollout_time_s = float(
        os.getenv("OPENENV_MAX_ROLLOUT_TIME_SECONDS", str(DEFAULT_MAX_ROLLOUT_TIME_S))
    )
    model_name = os.getenv("QORL_AGENT_MODEL_NAME", DEFAULT_AGENT_MODEL)

    openai_url = resolve_openai_session_url(base_url)
    episode_id = (
        parse_session_id(base_url) or str(meta.get("session_id") or "") or str(uuid4())
    )
    query_id = meta.get("query_id")
    split = str(meta.get("split") or "ceb_train")

    initial_messages = (
        prompt
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], dict)
        else None
    )
    extra_body = dict(request_kwargs or {})

    llm_client = AsyncOpenAI(
        base_url=openai_url,
        api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
    )

    result = await run_llm_episode(
        env_url=env_url,
        llm_client=llm_client,
        model=model_name,
        query_id=str(query_id) if query_id is not None else None,
        split=split,
        episode_id=episode_id,
        run_id=run_id,
        api_token=api_token,
        initial_messages=initial_messages,
        extra_body=extra_body,
        max_turns=max_turns,
        max_rollout_time_s=max_rollout_time_s,
    )

    agent_metrics = _extract_agent_metrics(result)
    if result.infra_error:
        LOGGER.warning(
            "QORL episode infra_error (query=%s episode=%s turns=%d): %s",
            result.query_id,
            result.episode_id,
            len(result.turns),
            result.infra_error,
        )
    final_reward = None if result.infra_error else result.reward

    # Never write "raw_reward" into Sample.metadata (reserved by Miles internals).
    return {
        "reward": final_reward,
        "agent_metrics": agent_metrics,
    }


def _mark_sample_aborted(sample: Any) -> None:
    status_enum = getattr(sample, "Status", None)
    if status_enum is None:
        try:
            from miles.utils.types import Sample

            status_enum = Sample.Status
        except ImportError:
            status_enum = None
    if status_enum is not None and hasattr(status_enum, "ABORTED"):
        sample.status = status_enum.ABORTED
    else:
        sample.status = "aborted"


def _resolve_single_sample_reward(sample: Any) -> float:
    reward = getattr(sample, "reward", None)
    if reward is None:
        meta = getattr(sample, "metadata", None)
        if isinstance(meta, dict):
            reward = meta.get("reward")
    if isinstance(reward, dict):
        reward = reward.get("reward")

    if reward is None:
        _mark_sample_aborted(sample)
        return 0.0
    return float(reward)


async def fallback_rm(
    args: Any,
    sample_or_samples: Any,
    **kwargs: Any,
) -> float | list[float]:
    """Dual-mode `--custom-rm-path` fallback marking `reward is None` samples ABORTED."""
    del args, kwargs
    if isinstance(sample_or_samples, list):
        return [_resolve_single_sample_reward(s) for s in sample_or_samples]
    return _resolve_single_sample_reward(sample_or_samples)


async def preflight(args: Any) -> None:
    """Miles sibling `preflight(args)` hook validating OpenEnv `/health` and `/metrics`."""
    del args
    env_url = os.getenv("OPENENV_ENV_URL", DEFAULT_ENV_URL).rstrip("/")
    api_token = os.getenv("QORL_API_TOKEN") or None

    async with httpx.AsyncClient(
        base_url=env_url,
        headers=_auth_headers(api_token),
        timeout=15.0,
    ) as client:
        health_resp = await client.get("/health")
        if health_resp.status_code != 200:
            raise RuntimeError(
                f"QORL preflight failed: GET {env_url}/health returned {health_resp.status_code}"
            )

        metrics_resp = await client.get("/metrics")
        if metrics_resp.status_code != 200:
            raise RuntimeError(
                f"QORL preflight failed: GET {env_url}/metrics returned {metrics_resp.status_code}"
            )
        metrics = metrics_resp.json()

    required_keys = (
        "schema_version",
        "pg_version",
        "pg_hint_plan_version",
        "db_profile",
        "pool_size",
    )
    missing = [k for k in required_keys if not metrics.get(k)]
    if missing:
        raise RuntimeError(
            f"QORL preflight failed: /metrics missing required field(s): {missing}"
        )

    pool_size = int(metrics.get("pool_size") or 0)
    if pool_size < 1:
        raise RuntimeError(
            f"QORL preflight failed: invalid pool_size={pool_size} from {env_url}/metrics"
        )

    db_profile = str(metrics.get("db_profile"))
    if db_profile != "small" and not metrics.get("manifest_sha256"):
        raise RuntimeError(
            f"QORL preflight failed: db_profile={db_profile!r} requires non-empty manifest_sha256"
        )

    max_concurrent_envs = metrics.get("max_concurrent_envs")
    if isinstance(max_concurrent_envs, int) and max_concurrent_envs > 0 and args is not None:
        rollout_bs = int(getattr(args, "rollout_batch_size", 0) or 0)
        n_samples = int(getattr(args, "n_samples_per_prompt", 0) or 0)
        step_episodes = rollout_bs * n_samples
        sglang_conc = int(getattr(args, "sglang_server_concurrency", 0) or 0)
        num_gpus = int(getattr(args, "actor_num_gpus_per_node", 0) or 0)
        gpus_per_engine = int(getattr(args, "rollout_num_gpus_per_engine", 1) or 1)
        num_engines = max(num_gpus // max(gpus_per_engine, 1), 1)
        effective_conc = (
            min(step_episodes, sglang_conc * num_engines)
            if sglang_conc > 0 and step_episodes > 0
            else step_episodes
        )
        if effective_conc > max_concurrent_envs:
            raise RuntimeError(
                f"QORL preflight failed: effective rollout concurrency ({effective_conc}) "
                f"exceeds OpenEnv server max_concurrent_envs ({max_concurrent_envs}). "
                "Increase QORL_MAX_CONCURRENT_ENVS on the OpenEnv server or lower "
                "--sglang-server-concurrency."
            )

    LOGGER.info(
        "QORL preflight OK: url=%s profile=%s pool_size=%d max_concurrent_envs=%s pg=%s pg_hint_plan=%s",
        env_url,
        db_profile,
        pool_size,
        max_concurrent_envs,
        metrics.get("pg_version"),
        metrics.get("pg_hint_plan_version"),
    )


async def abort(args: Any) -> None:
    """Miles sibling `abort(args)` hook cancelling remote PostgreSQL sessions for this run."""
    del args
    env_url = os.getenv("OPENENV_ENV_URL", DEFAULT_ENV_URL).rstrip("/")
    api_token = os.getenv("QORL_API_TOKEN") or None
    run_id = os.getenv("QORL_RUN_ID", "default")

    async with httpx.AsyncClient(
        base_url=env_url,
        headers=_auth_headers(api_token),
        timeout=10.0,
    ) as client:
        resp = await client.post("/sessions/cancel_all", params={"run_id": run_id})
        if resp.status_code != 200:
            LOGGER.warning(
                "QORL abort hook: POST %s/sessions/cancel_all?run_id=%s returned %d",
                env_url,
                run_id,
                resp.status_code,
            )
        else:
            LOGGER.info(
                "QORL abort hook cancelled sessions for run_id=%s: %s",
                run_id,
                resp.json(),
            )
