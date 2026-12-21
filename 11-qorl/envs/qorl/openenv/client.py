"""Shared zero-ML async MCP + OpenAI episode runner for rollout, teacher, eval, and Miles RL."""

from __future__ import annotations

import asyncio
import json
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.mcp_client import MCPToolClient

_QORL_ROOT = str(Path(__file__).resolve().parents[1])
if _QORL_ROOT not in sys.path:
    sys.path.append(_QORL_ROOT)

from core import SHARED_SYSTEM_PROMPT, TRUNCATION_PENALTY  # noqa: E402

DEFAULT_MESSAGE_TIMEOUT_S = 210.0
DEFAULT_MAX_TURNS = 15
DEFAULT_MAX_ROLLOUT_TIME_S = 1200.0
DEFAULT_MAX_RATE_LIMIT_RETRIES = 8


def _parse_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw_ms = headers.get("retry-after-ms") or headers.get("x-ms-retry-after-ms")
    if raw_ms is not None:
        try:
            return max(0.5, float(raw_ms) / 1000.0)
        except ValueError:
            pass
    raw_s = headers.get("retry-after")
    if raw_s is not None:
        try:
            return max(0.5, float(raw_s))
        except ValueError:
            pass
    return None


async def _create_completion_with_retry(
    llm_client: AsyncOpenAI,
    req_kwargs: dict[str, Any],
    *,
    max_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
) -> Any:
    """Call `chat.completions.create` with 429/5xx Retry-After backoff."""
    attempt = 0
    while True:
        try:
            return await llm_client.chat.completions.create(**req_kwargs)
        except (
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            InternalServerError,
        ) as exc:
            if attempt >= max(0, max_retries):
                raise
            retry_after = _parse_retry_after_seconds(exc)
            if retry_after is not None:
                delay = min(90.0, retry_after) + random.uniform(0.5, 2.5)
            else:
                delay = min(75.0, 5.0 * (2**attempt)) + random.uniform(0.5, 3.0)
            attempt += 1
            await asyncio.sleep(delay)


@dataclass
class TurnRecord:
    """Structured record of one MCP tool invocation in an episode."""

    turn: int
    tool_name: str
    arguments: dict[str, Any]
    payload: dict[str, Any] | None = None
    hint_status: str | None = None
    eval_status: str | None = None
    speedup: float | None = None
    reward: float | None = None
    done: bool = False
    error: str | None = None
    tool_time_s: float = 0.0


@dataclass
class EpisodeResult:
    """Completed QORL episode summary, telemetry, and message transcript."""

    query_id: str
    split: str
    episode_id: str
    run_id: str
    reward: float | None
    done: bool
    terminal_reason: str
    turns: list[TurnRecord] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    telemetry: dict[str, Any] = field(default_factory=dict)
    total_tool_time_s: float = 0.0
    infra_error: str | None = None


def mcp_tools_to_openai(mcp_tools: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert OpenEnv MCP Tool objects into OpenAI function-calling tool definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema or {"type": "object", "properties": {}},
            },
        }
        for tool in mcp_tools
    ]


def build_initial_user_prompt(reset_meta: dict[str, Any]) -> str:
    """Format the initial user turn from the OpenEnv reset observation metadata."""
    query_id = reset_meta.get("query_id", "unknown")
    sql = reset_meta.get("sql", "")
    aliases = reset_meta.get("legal_aliases") or []
    relations = reset_meta.get("relations") or []
    max_turns = reset_meta.get("max_turns", DEFAULT_MAX_TURNS)
    max_candidates = reset_meta.get("max_candidates", 5)
    return (
        f"Optimize PostgreSQL query `{query_id}`.\n\n"
        f"SQL:\n```sql\n{sql}\n```\n\n"
        f"Legal table aliases: {', '.join(aliases)}\n"
        f"Base relations: {', '.join(relations)}\n"
        f"Budgets: max_turns={max_turns}, max_timed_candidates={max_candidates}.\n"
        "Inspect the default plan and table/column statistics, test candidate hints with "
        "`evaluate_candidate`, and finish by calling `finish(candidate_id)` or `keep_default()`."
    )


def extract_tool_payload(obs: CallToolObservation) -> tuple[dict[str, Any] | None, str]:
    """Extract (parsed_dict_or_None, json_text) from a CallToolObservation."""
    if obs.error is not None:
        err_dict = {
            "ok": False,
            "error": obs.error.message,
            "error_type": obs.error.error_type.value,
        }
        return err_dict, json.dumps(err_dict)

    raw = obs.result
    if hasattr(raw, "data") and raw.data is not None:
        raw = raw.data
    elif isinstance(raw, dict):
        if "data" in raw and raw["data"] is not None:
            raw = raw["data"]
        elif "structured_content" in raw and isinstance(
            raw["structured_content"], dict
        ):
            sc = raw["structured_content"]
            raw = sc.get("result", sc)
        elif "content" in raw and isinstance(raw["content"], list) and raw["content"]:
            first = raw["content"][0]
            if isinstance(first, dict) and "text" in first:
                raw = first["text"]

    if isinstance(raw, dict):
        return raw, json.dumps(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed, raw
        except json.JSONDecodeError:
            pass
        return None, raw
    return None, json.dumps(raw, default=str)


def _http_base_url(env_url: str) -> str:
    parts = urlsplit(env_url)
    scheme = {"ws": "http", "wss": "https"}.get(parts.scheme, parts.scheme)
    return urlunsplit(
        parts._replace(
            scheme=scheme, path=parts.path.rstrip("/"), query="", fragment=""
        )
    )


def _auth_headers(api_token: str | None) -> dict[str, str]:
    if not api_token:
        return {}
    return {"Authorization": f"Bearer {api_token}"}


async def cancel_remote_session(
    env_url: str,
    *,
    episode_id: str | None = None,
    run_id: str | None = None,
    api_token: str | None = None,
    timeout_s: float = 10.0,
) -> dict[str, Any] | None:
    """Best-effort POST /sessions/cancel_all for episode or run cancellation."""
    params: dict[str, str] = {}
    if episode_id is not None:
        params["episode_id"] = episode_id
    if run_id is not None:
        params["run_id"] = run_id
    url = f"{_http_base_url(env_url)}/sessions/cancel_all"
    try:
        async with httpx.AsyncClient(
            headers=_auth_headers(api_token), timeout=timeout_s
        ) as client:
            resp = await client.post(url, params=params)
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        pass
    return None


async def _dispatch_tool_step(
    env: MCPToolClient,
    *,
    turn: int,
    tool_name: str,
    arguments: dict[str, Any],
) -> tuple[TurnRecord, str, dict[str, Any]]:
    t0 = time.monotonic()
    step_res = await env.step(CallToolAction(tool_name=tool_name, arguments=arguments))
    dt = time.monotonic() - t0

    obs = step_res.observation
    telemetry: dict[str, Any] = {}
    if isinstance(step_res.metadata, dict) and isinstance(
        step_res.metadata.get("telemetry"), dict
    ):
        telemetry = step_res.metadata["telemetry"]
    elif isinstance(obs.metadata, dict) and isinstance(
        obs.metadata.get("telemetry"), dict
    ):
        telemetry = obs.metadata["telemetry"]

    error_msg: str | None = None
    if isinstance(obs, CallToolObservation):
        payload, text = extract_tool_payload(obs)
        if obs.error is not None:
            error_msg = obs.error.message
    else:
        payload = None
        text = json.dumps(obs.model_dump(), default=str)

    record = TurnRecord(
        turn=turn,
        tool_name=tool_name,
        arguments=arguments,
        payload=payload,
        hint_status=payload.get("hint_status") if isinstance(payload, dict) else None,
        eval_status=payload.get("eval_status") if isinstance(payload, dict) else None,
        speedup=payload.get("speedup") if isinstance(payload, dict) else None,
        reward=float(step_res.reward) if step_res.reward is not None else None,
        done=bool(step_res.done),
        error=error_msg
        or (payload.get("error") if isinstance(payload, dict) else None),
        tool_time_s=dt,
    )
    return record, text, telemetry


async def run_llm_episode(
    *,
    env_url: str,
    llm_client: AsyncOpenAI,
    model: str,
    query_id: str | None = None,
    split: str = "small",
    episode_id: str | None = None,
    run_id: str = "default",
    api_token: str | None = None,
    initial_messages: Sequence[dict[str, Any]] | None = None,
    extra_body: dict[str, Any] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    message_timeout_s: float = DEFAULT_MESSAGE_TIMEOUT_S,
    max_rollout_time_s: float = DEFAULT_MAX_ROLLOUT_TIME_S,
    max_rate_limit_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
) -> EpisodeResult:
    """Run one multi-turn QORL episode driven by an OpenAI-compatible AsyncOpenAI client."""
    ep_id = episode_id or str(uuid4())
    turns: list[TurnRecord] = []
    messages: list[dict[str, Any]] = []
    latest_telemetry: dict[str, Any] = {}
    total_tool_time_s = 0.0
    final_reward: float | None = None
    terminal_reason = "incomplete"
    resolved_query_id = query_id or ""
    resolved_split = split

    async def _run() -> EpisodeResult:
        nonlocal final_reward, terminal_reason, latest_telemetry, total_tool_time_s
        nonlocal resolved_query_id, resolved_split, messages

        async with MCPToolClient(
            base_url=env_url,
            message_timeout_s=message_timeout_s,
            headers=_auth_headers(api_token) or None,
        ) as env:
            reset_kwargs: dict[str, Any] = {
                "split": split,
                "episode_id": ep_id,
                "run_id": run_id,
            }
            if query_id is not None:
                reset_kwargs["query_id"] = query_id
            reset_res = await env.reset(**reset_kwargs)
            reset_meta = (
                reset_res.observation.metadata
                if isinstance(reset_res.observation.metadata, dict)
                else {}
            )
            resolved_query_id = str(reset_meta.get("query_id") or query_id or "")
            resolved_split = str(reset_meta.get("split") or split)

            tools = mcp_tools_to_openai(await env.list_tools())

            if initial_messages is not None:
                messages = [dict(m) for m in initial_messages]
            else:
                messages = [
                    {"role": "system", "content": SHARED_SYSTEM_PROMPT},
                    {"role": "user", "content": build_initial_user_prompt(reset_meta)},
                ]

            tool_turns_used = 0
            done = False

            while not done and tool_turns_used < max_turns:
                req_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "tools": tools,
                }
                if temperature is not None:
                    req_kwargs["temperature"] = temperature
                if max_tokens is not None:
                    req_kwargs["max_tokens"] = max_tokens
                if extra_body:
                    req_kwargs["extra_body"] = dict(extra_body)

                try:
                    completion = await _create_completion_with_retry(
                        llm_client,
                        req_kwargs,
                        max_retries=max_rate_limit_retries,
                    )
                except BadRequestError as exc:
                    # e.g., --session-fit-max-seq-len HTTP 400 -> policy truncation penalty
                    final_reward = TRUNCATION_PENALTY
                    terminal_reason = f"http_400_context_limit: {exc}"
                    done = True
                    break

                choice = completion.choices[0]
                msg_dict = choice.message.model_dump(exclude_none=True)
                messages.append(msg_dict)

                if choice.finish_reason == "length":
                    final_reward = TRUNCATION_PENALTY
                    terminal_reason = "finish_reason_length"
                    done = True
                    break

                tool_calls = choice.message.tool_calls or []
                if not tool_calls:
                    final_reward = TRUNCATION_PENALTY
                    terminal_reason = "no_tool_stop"
                    done = True
                    break

                for tc in tool_calls:
                    tool_turns_used += 1
                    name = tc.function.name
                    raw_args = tc.function.arguments or "{}"
                    try:
                        parsed_args = (
                            json.loads(raw_args)
                            if isinstance(raw_args, str)
                            else raw_args
                        )
                        if not isinstance(parsed_args, dict):
                            parsed_args = {}
                    except json.JSONDecodeError:
                        parsed_args = {}

                    rec, tool_text, telemetry = await _dispatch_tool_step(
                        env,
                        turn=tool_turns_used,
                        tool_name=name,
                        arguments=parsed_args,
                    )
                    turns.append(rec)
                    total_tool_time_s += rec.tool_time_s
                    if telemetry:
                        latest_telemetry = telemetry

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": name,
                            "content": tool_text,
                        }
                    )

                    if rec.error == "SESSION_CANCELLED":
                        return EpisodeResult(
                            query_id=resolved_query_id,
                            split=resolved_split,
                            episode_id=ep_id,
                            run_id=run_id,
                            reward=None,
                            done=True,
                            terminal_reason="session_cancelled",
                            turns=turns,
                            messages=messages,
                            telemetry=latest_telemetry,
                            total_tool_time_s=total_tool_time_s,
                            infra_error="SESSION_CANCELLED",
                        )

                    if rec.done:
                        done = True
                        if latest_telemetry.get("infra_error"):
                            return EpisodeResult(
                                query_id=resolved_query_id,
                                split=resolved_split,
                                episode_id=ep_id,
                                run_id=run_id,
                                reward=None,
                                done=True,
                                terminal_reason="infra_error",
                                turns=turns,
                                messages=messages,
                                telemetry=latest_telemetry,
                                total_tool_time_s=total_tool_time_s,
                                infra_error=str(latest_telemetry["infra_error"]),
                            )
                        final_reward = rec.reward
                        terminal_reason = str(
                            latest_telemetry.get("terminal_reason") or "episode_done"
                        )
                        # Stop dispatching remaining parallel tool calls once done=True
                        break

                    if tool_turns_used >= max_turns:
                        done = True
                        if final_reward is None:
                            final_reward = TRUNCATION_PENALTY
                            terminal_reason = "max_turns_exceeded"
                        break

            if not done:
                final_reward = TRUNCATION_PENALTY
                terminal_reason = "max_turns_exceeded"

            return EpisodeResult(
                query_id=resolved_query_id,
                split=resolved_split,
                episode_id=ep_id,
                run_id=run_id,
                reward=final_reward,
                done=True,
                terminal_reason=terminal_reason,
                turns=turns,
                messages=messages,
                telemetry=latest_telemetry,
                total_tool_time_s=total_tool_time_s,
            )

    try:
        return await asyncio.wait_for(_run(), timeout=max_rollout_time_s)
    except TimeoutError:
        await cancel_remote_session(env_url, episode_id=ep_id, api_token=api_token)
        return EpisodeResult(
            query_id=resolved_query_id,
            split=resolved_split,
            episode_id=ep_id,
            run_id=run_id,
            reward=None,
            done=True,
            terminal_reason="rollout_timeout",
            turns=turns,
            messages=messages,
            telemetry=latest_telemetry,
            total_tool_time_s=total_tool_time_s,
            infra_error=f"Exceeded max_rollout_time_s={max_rollout_time_s}",
        )
    except asyncio.CancelledError:
        await cancel_remote_session(env_url, episode_id=ep_id, api_token=api_token)
        raise
    except Exception as exc:
        await cancel_remote_session(env_url, episode_id=ep_id, api_token=api_token)
        return EpisodeResult(
            query_id=resolved_query_id,
            split=resolved_split,
            episode_id=ep_id,
            run_id=run_id,
            reward=None,
            done=True,
            terminal_reason="infra_exception",
            turns=turns,
            messages=messages,
            telemetry=latest_telemetry,
            total_tool_time_s=total_tool_time_s,
            infra_error=f"{type(exc).__name__}: {exc}",
        )


async def run_scripted_episode(
    *,
    env_url: str,
    query_id: str | None = None,
    split: str = "small",
    episode_id: str | None = None,
    run_id: str = "scripted",
    api_token: str | None = None,
    message_timeout_s: float = DEFAULT_MESSAGE_TIMEOUT_S,
) -> EpisodeResult:
    """Run a deterministic scripted multi-turn rollout exercising all 6 QORL tools over /ws."""
    ep_id = episode_id or str(uuid4())
    turns: list[TurnRecord] = []
    latest_telemetry: dict[str, Any] = {}
    total_tool_time_s = 0.0

    async with MCPToolClient(
        base_url=env_url,
        message_timeout_s=message_timeout_s,
        headers=_auth_headers(api_token) or None,
    ) as env:
        reset_kwargs: dict[str, Any] = {
            "split": split,
            "episode_id": ep_id,
            "run_id": run_id,
        }
        if query_id is not None:
            reset_kwargs["query_id"] = query_id
        reset_res = await env.reset(**reset_kwargs)
        reset_meta = (
            reset_res.observation.metadata
            if isinstance(reset_res.observation.metadata, dict)
            else {}
        )
        resolved_query_id = str(reset_meta.get("query_id") or query_id or "")
        resolved_split = str(reset_meta.get("split") or split)
        aliases: list[str] = list(reset_meta.get("legal_aliases") or [])
        relations: list[str] = list(reset_meta.get("relations") or [])

        # Discover tools to verify protocol contract
        await env.list_tools()

        async def _step(tool_name: str, arguments: dict[str, Any]) -> TurnRecord:
            nonlocal total_tool_time_s, latest_telemetry
            rec, _, telemetry = await _dispatch_tool_step(
                env,
                turn=len(turns) + 1,
                tool_name=tool_name,
                arguments=arguments,
            )
            turns.append(rec)
            total_tool_time_s += rec.tool_time_s
            if telemetry:
                latest_telemetry = telemetry
            return rec

        await _step("get_plan", {})
        if relations:
            await _step("inspect_relation", {"relation": relations[0]})
            await _step("get_column_stats", {"relation": relations[0]})

        measured_cand_id: str | None = None
        if len(aliases) >= 2:
            # Try two distinct join methods to guarantee at least one non-default MEASURED plan
            for method in ("MergeJoin", "NestLoop", "HashJoin"):
                plan_action: dict[str, Any] = {
                    "leading": aliases[:2],
                    "join_methods": [{"tables": aliases[:2], "method": method}],
                }
                rec = await _step("evaluate_candidate", {"plan_action": plan_action})
                if rec.eval_status == "MEASURED" and isinstance(rec.payload, dict):
                    measured_cand_id = str(rec.payload.get("candidate_id") or "")
                    if measured_cand_id:
                        await _step("get_plan", {"candidate_id": measured_cand_id})
                    break

        if measured_cand_id:
            terminal = await _step("finish", {"candidate_id": measured_cand_id})
        else:
            terminal = await _step("keep_default", {})

        return EpisodeResult(
            query_id=resolved_query_id,
            split=resolved_split,
            episode_id=ep_id,
            run_id=run_id,
            reward=terminal.reward,
            done=terminal.done,
            terminal_reason=str(
                latest_telemetry.get("terminal_reason") or "scripted_complete"
            ),
            turns=turns,
            telemetry=latest_telemetry,
            total_tool_time_s=total_tool_time_s,
        )
