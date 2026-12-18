"""Docker `small` integration tests for the QORL OpenEnv server and ASGI auth middleware."""

from __future__ import annotations

import asyncio
import math
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from openenv.core.env_server.mcp_types import CallToolAction
from openenv.core.mcp_client import MCPToolClient

_OPENENV_DIR = str(Path(__file__).resolve().parents[1])
_QORL_ROOT = str(Path(__file__).resolve().parents[2])
for _p in (_OPENENV_DIR, _QORL_ROOT):
    if _p not in sys.path:
        sys.path.append(_p)

from client import extract_tool_payload  # noqa: E402
from core import SCHEMA_VERSION, TIMED_OUT_REWARD  # noqa: E402
from server.app import BearerTokenAuthMiddleware  # noqa: E402

ENV_URL = os.environ.get("OPENENV_URL", "http://127.0.0.1:8003").rstrip("/")
API_TOKEN = os.environ.get("QORL_API_TOKEN", "")
AUTH_HEADERS = {"Authorization": f"Bearer {API_TOKEN}"} if API_TOKEN else {}


def _server_reachable() -> bool:
    try:
        resp = httpx.get(f"{ENV_URL}/health", timeout=2.0)
        return resp.status_code == 200
    except Exception:
        return False


requires_live_server = pytest.mark.skipif(
    not _server_reachable(),
    reason=f"Live QORL OpenEnv server not reachable at {ENV_URL}",
)


# ---------------------------------------------------------------------------
# Pure ASGI BearerTokenAuthMiddleware Tests (HTTP + WebSocket, no Docker needed)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bearer_auth_middleware_http_and_websocket() -> None:
    events: list[dict[str, Any]] = []

    async def dummy_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})
        elif scope["type"] == "websocket":
            await send({"type": "websocket.accept"})

    mw = BearerTokenAuthMiddleware(dummy_app, token="super-secret-token")

    async def _receive() -> dict[str, Any]:
        return {}

    async def _send(msg: dict[str, Any]) -> None:
        events.append(msg)

    # 1. GET /health is exempt from Bearer auth
    events.clear()
    await mw({"type": "http", "path": "/health", "headers": []}, _receive, _send)
    assert events[0]["status"] == 200

    # 2. HTTP /metrics without token -> 401
    events.clear()
    await mw({"type": "http", "path": "/metrics", "headers": []}, _receive, _send)
    assert events[0]["status"] == 401

    # 3. HTTP /metrics with valid Bearer token -> 200
    events.clear()
    await mw(
        {
            "type": "http",
            "path": "/metrics",
            "headers": [(b"authorization", b"Bearer super-secret-token")],
        },
        _receive,
        _send,
    )
    assert events[0]["status"] == 200

    # 4. WebSocket without token -> pre-accept close with code 4401
    events.clear()
    await mw({"type": "websocket", "path": "/ws", "headers": []}, _receive, _send)
    assert events == [
        {"type": "websocket.close", "code": 4401, "reason": "Unauthorized"}
    ]

    # 5. WebSocket with valid token -> accepted
    events.clear()
    await mw(
        {
            "type": "websocket",
            "path": "/ws",
            "headers": [(b"authorization", b"Bearer super-secret-token")],
        },
        _receive,
        _send,
    )
    assert events == [{"type": "websocket.accept"}]


# ---------------------------------------------------------------------------
# Live Docker `small` Stack Integration Tests
# ---------------------------------------------------------------------------


@requires_live_server
def test_http_health_metadata_metrics_and_calibrate() -> None:
    with httpx.Client(base_url=ENV_URL, headers=AUTH_HEADERS, timeout=30.0) as http:
        health = http.get("/health")
        assert health.status_code == 200

        meta = http.get("/metadata")
        assert meta.status_code == 200
        meta_json = meta.json()
        assert meta_json["name"] == "qorl_env"
        assert set(meta_json.keys()) <= {
            "name",
            "description",
            "readme_content",
            "version",
            "author",
            "documentation_url",
        }

        metrics = http.get("/metrics")
        assert metrics.status_code == 200
        m = metrics.json()
        assert m["schema_version"] == SCHEMA_VERSION
        assert m["db_profile"] == "small"
        assert m["pg_hint_plan_version"] != "unknown"
        assert m["manifest_sha256"]
        assert m["pool_size"] >= 1

        cal = http.post(
            "/calibrate/query",
            json={"query_id": "q1_customer_orders", "split": "small", "runs": 8},
        )
        assert cal.status_code == 200
        cal_json = cal.json()
        assert cal_json["query_id"] == "q1_customer_orders"
        assert len(cal_json["default_ms_runs"]) == 8
        assert cal_json["warmup_runs"] >= 2

        cal_missing = http.post(
            "/calibrate/query",
            json={"query_id": "nonexistent_query", "split": "small", "runs": 6},
        )
        assert cal_missing.status_code == 404


@requires_live_server
@pytest.mark.asyncio
async def test_six_tools_hint_statuses_and_single_emission_reward() -> None:
    async with MCPToolClient(
        base_url=ENV_URL,
        message_timeout_s=210.0,
        headers=AUTH_HEADERS or None,
    ) as env:
        tools = await env.list_tools()
        assert {t.name for t in tools} == {
            "inspect_relation",
            "get_column_stats",
            "get_plan",
            "evaluate_candidate",
            "keep_default",
            "finish",
        }

        reset_res = await env.reset(
            query_id="q1_customer_orders",
            split="small",
            episode_id="it-ep-1",
            run_id="it-run",
        )
        assert reset_res.done is False

        # inspect_relation & get_column_stats & get_plan(None)
        r_rel = await env.step(
            CallToolAction(
                tool_name="inspect_relation", arguments={"relation": "customers"}
            )
        )
        p_rel, _ = extract_tool_payload(r_rel.observation)
        assert (
            p_rel is not None
            and p_rel["ok"] is True
            and p_rel["schema_version"] == "1.0"
        )

        r_stats = await env.step(
            CallToolAction(
                tool_name="get_column_stats", arguments={"relation": "customers"}
            )
        )
        p_stats, _ = extract_tool_payload(r_stats.observation)
        assert p_stats is not None and p_stats["ok"] is True

        r_plan = await env.step(CallToolAction(tool_name="get_plan", arguments={}))
        p_plan, _ = extract_tool_payload(r_plan.observation)
        assert p_plan is not None and p_plan["ok"] is True and p_plan["plan_hash"]

        # 1. Invalid alias -> SYNTAX_ERROR / SKIPPED
        r_bad = await env.step(
            CallToolAction(
                tool_name="evaluate_candidate",
                arguments={"plan_action": {"leading": ["c", "not_a_table"]}},
            )
        )
        p_bad, _ = extract_tool_payload(r_bad.observation)
        assert p_bad is not None
        assert p_bad["hint_status"] == "SYNTAX_ERROR"
        assert p_bad["eval_status"] == "SKIPPED"

        # 2. Valid non-default candidate -> APPLIED_ALL / MEASURED (try MergeJoin, NestLoop, HashJoin)
        measured_cand_id = None
        for method in ("MergeJoin", "NestLoop", "HashJoin"):
            r_ev = await env.step(
                CallToolAction(
                    tool_name="evaluate_candidate",
                    arguments={
                        "plan_action": {
                            "leading": ["c", "o"],
                            "join_methods": [{"tables": ["c", "o"], "method": method}],
                        }
                    },
                )
            )
            p_ev, _ = extract_tool_payload(r_ev.observation)
            assert p_ev is not None
            if p_ev["eval_status"] == "MEASURED":
                measured_cand_id = p_ev["candidate_id"]
                assert p_ev["hint_status"] == "APPLIED_ALL"
                assert p_ev["speedup"] is not None and p_ev["speedup"] > 0
                break
        assert measured_cand_id is not None

        # 3. Finish emits terminal reward ONCE; subsequent call returns reward=None
        r_fin = await env.step(
            CallToolAction(
                tool_name="finish", arguments={"candidate_id": measured_cand_id}
            )
        )
        assert r_fin.done is True
        assert r_fin.reward is not None

        r_after = await env.step(CallToolAction(tool_name="keep_default", arguments={}))
        p_after, _ = extract_tool_payload(r_after.observation)
        assert r_after.done is True
        assert r_after.reward is None
        assert p_after is not None and p_after["error"] == "Episode already finished"


@requires_live_server
@pytest.mark.asyncio
async def test_deterministic_timeout_cancellation_and_recovery() -> None:
    async with MCPToolClient(
        base_url=ENV_URL,
        message_timeout_s=210.0,
        headers=AUTH_HEADERS or None,
    ) as env:
        await env.reset(
            query_id="q6_slow_nestloop",
            split="small",
            episode_id="it-timeout-ep",
            run_id="it-run",
        )
        # Force O(|o| * |li|) nested-loop sequential scan exceeding 250 ms timeout_floor_ms
        r_to = await env.step(
            CallToolAction(
                tool_name="evaluate_candidate",
                arguments={
                    "plan_action": {
                        "leading": ["o", "li"],
                        "join_methods": [{"tables": ["o", "li"], "method": "NestLoop"}],
                        "scan_methods": [
                            {"table": "o", "method": "SeqScan"},
                            {"table": "li", "method": "SeqScan"},
                        ],
                    }
                },
            )
        )
        p_to, _ = extract_tool_payload(r_to.observation)
        assert p_to is not None
        assert p_to["hint_status"] == "APPLIED_ALL"
        assert p_to["eval_status"] == "TIMED_OUT"
        assert p_to["speedup"] == pytest.approx(0.1)

        r_fin = await env.step(
            CallToolAction(
                tool_name="finish", arguments={"candidate_id": p_to["candidate_id"]}
            )
        )
        assert r_fin.done is True
        assert r_fin.reward == pytest.approx(TIMED_OUT_REWARD, rel=1e-3)

        # Verify worker recovered cleanly on a new episode
        await env.reset(
            query_id="q1_customer_orders",
            split="small",
            episode_id="it-recovery-ep",
            run_id="it-run",
        )
        r_kd = await env.step(CallToolAction(tool_name="keep_default", arguments={}))
        assert r_kd.done is True
        assert r_kd.reward == 0.0


@requires_live_server
@pytest.mark.asyncio
async def test_sessions_cancel_all_and_ws_session_cancelled() -> None:
    ep_id = "it-cancel-ep-1"
    async with MCPToolClient(
        base_url=ENV_URL,
        message_timeout_s=210.0,
        headers=AUTH_HEADERS or None,
    ) as env:
        await env.reset(
            query_id="q1_customer_orders",
            split="small",
            episode_id=ep_id,
            run_id="it-cancel-run",
        )
        async with httpx.AsyncClient(
            base_url=ENV_URL, headers=AUTH_HEADERS, timeout=10.0
        ) as http:
            resp = await http.post("/sessions/cancel_all", params={"episode_id": ep_id})
            assert resp.status_code == 200
            body = resp.json()
            assert body["episode_id"] == ep_id
            assert body["cancelled_sessions"] >= 1

        step_after_cancel = await env.step(
            CallToolAction(tool_name="get_plan", arguments={})
        )
        assert step_after_cancel.done is True
        assert step_after_cancel.reward is None
        assert step_after_cancel.observation.error is not None
        assert step_after_cancel.observation.error.message == "SESSION_CANCELLED"

        # reset() clears SESSION_CANCELLED so the same session can be reused
        await env.reset(
            query_id="q1_customer_orders",
            split="small",
            episode_id="it-cancel-ep-2",
            run_id="it-cancel-run",
        )
        r_kd = await env.step(CallToolAction(tool_name="keep_default", arguments={}))
        assert r_kd.done is True
        assert r_kd.reward == 0.0


@requires_live_server
@pytest.mark.asyncio
async def test_concurrent_sessions_serialize_leases_cleanly() -> None:
    async def _run_one(idx: int) -> float:
        async with MCPToolClient(
            base_url=ENV_URL,
            message_timeout_s=210.0,
            headers=AUTH_HEADERS or None,
        ) as env:
            await env.reset(
                query_id="q2_order_items_products",
                split="small",
                episode_id=f"it-conc-{idx}",
                run_id="it-conc-run",
            )
            await env.step(
                CallToolAction(
                    tool_name="evaluate_candidate",
                    arguments={
                        "plan_action": {
                            "leading": ["p", ["li", "o"]],
                            "join_methods": [
                                {"tables": ["li", "o"], "method": "MergeJoin"}
                            ],
                        }
                    },
                )
            )
            fin = await env.step(CallToolAction(tool_name="keep_default", arguments={}))
            assert fin.done is True
            assert fin.reward is not None
            return float(fin.reward)

    rewards = await asyncio.gather(_run_one(1), _run_one(2))
    assert rewards == [0.0, 0.0]

    async with httpx.AsyncClient(
        base_url=ENV_URL, headers=AUTH_HEADERS, timeout=10.0
    ) as http:
        m = (await http.get("/metrics")).json()
        assert m["active_eval_queries"] == 0
        assert not math.isnan(m["lease_wait_ms_p95"])
