"""FastAPI application for the QORL OpenEnv MCP server."""

from __future__ import annotations

import contextlib
import functools
import hmac
import json
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ["ENABLE_WEB_INTERFACE"] = "false"

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.env_server.types import ConcurrencyConfig

_QORL_ROOT = str(Path(__file__).resolve().parents[2])
if _QORL_ROOT not in sys.path:
    sys.path.append(_QORL_ROOT)

from core.benchmarks import (  # noqa: E402
    DEFAULT_DATA_DIR,
    load_benchmark_split,
    load_profiles,
)
from core.pg_engine import PostgresTimingEngine  # noqa: E402
from core.schema import BenchmarkQuery, HydratedManifest, ScaleName  # noqa: E402

from .qorl_environment import (  # noqa: E402
    SESSION_REGISTRY,
    QorlEnvironment,
    configure_runtime,
)

LOGGER = logging.getLogger(__name__)

SESSION_TIMEOUT_S = 240.0
DEFAULT_SMALL_PG_URL = "postgresql://qorl_ro:qorl_ro@127.0.0.1:5432/qorl_small"


class CalibrateQueryRequest(BaseModel):
    query_id: str
    split: str = "small"
    runs: int = Field(default=20, ge=6, le=200)


class BearerTokenAuthMiddleware:
    """Pure ASGI middleware enforcing optional Bearer auth on HTTP and WebSocket scopes."""

    def __init__(self, app: Any, *, token: str | None) -> None:
        self.app = app
        self.token = token or ""

    async def __call__(
        self, scope: dict[str, Any], receive: Callable, send: Callable
    ) -> None:
        if not self.token:
            await self.app(scope, receive, send)
            return

        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        if scope_type == "http" and scope.get("path") == "/health":
            await self.app(scope, receive, send)
            return

        presented = self._extract_bearer_token(scope)
        if presented is not None and hmac.compare_digest(presented, self.token):
            await self.app(scope, receive, send)
            return

        if scope_type == "http":
            body = json.dumps({"detail": "Unauthorized"}).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                        (b"www-authenticate", b"Bearer"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return

        # WebSocket: close pre-accept with custom code 4401
        await send({"type": "websocket.close", "code": 4401, "reason": "Unauthorized"})

    @staticmethod
    def _extract_bearer_token(scope: dict[str, Any]) -> str | None:
        for key, value in scope.get("headers") or ():
            if key.lower() == b"authorization":
                raw = value.decode("latin-1").strip()
                prefix = "bearer "
                if raw.lower().startswith(prefix):
                    return raw[len(prefix) :].strip()
        return None


def _parse_pg_urls(env_var: str, fallback: list[str]) -> list[str]:
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return list(fallback)
    urls = [u.strip() for u in raw.split(",") if u.strip()]
    return urls or list(fallback)


def _load_manifest_for_scale(
    scale: ScaleName, data_dir: Path
) -> HydratedManifest | None:
    manifest_env = os.getenv("QORL_MANIFEST_PATH", "").strip()
    if scale == "small" and not manifest_env:
        return None
    manifest_path = (
        Path(manifest_env) if manifest_env else (data_dir / ".hydrated_manifest.json")
    )
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Hydrated manifest required for QORL_SCALE={scale!r} not found: {manifest_path}"
        )
    return HydratedManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )


def _load_queries_for_scale(
    scale: ScaleName,
    data_dir: Path,
    manifest: HydratedManifest | None,
) -> tuple[list[BenchmarkQuery], str]:
    excluded = set(manifest.excluded_queries.keys()) if manifest else set()
    if scale == "small":
        return load_benchmark_split(
            "small", data_dir=data_dir, excluded_queries=excluded
        ), "small"

    queries: list[BenchmarkQuery] = []
    for split in ("ceb_train", "ceb_val", "job"):
        queries.extend(
            load_benchmark_split(
                split,
                data_dir=data_dir,
                check_disjoint=(split == "ceb_train"),
                excluded_queries=excluded,
            )
        )
    return queries, "ceb_train"


def build_app(
    *,
    scale: ScaleName | None = None,
    pg_urls: list[str] | None = None,
    admin_pg_urls: list[str] | None = None,
    data_dir: Path | None = None,
    api_token: str | None = None,
    engine: PostgresTimingEngine | None = None,
    queries: list[BenchmarkQuery] | None = None,
) -> FastAPI:
    """Construct the configured QORL OpenEnv FastAPI application."""
    resolved_scale: ScaleName = (
        scale or os.getenv("QORL_SCALE", "small").strip().lower()
    )  # type: ignore[assignment]
    resolved_data_dir = Path(data_dir or os.getenv("QORL_DATA_DIR") or DEFAULT_DATA_DIR)
    profiles = load_profiles(resolved_data_dir / "profiles.yaml")
    if resolved_scale not in profiles:
        raise ValueError(
            f"Unknown QORL_SCALE={resolved_scale!r}. Valid: {sorted(profiles)}"
        )
    profile = profiles[resolved_scale]

    manifest = _load_manifest_for_scale(resolved_scale, resolved_data_dir)
    if engine is None:
        resolved_pg_urls = pg_urls or _parse_pg_urls(
            "QORL_PG_URLS", [DEFAULT_SMALL_PG_URL]
        )
        resolved_admin_urls = admin_pg_urls or _parse_pg_urls(
            "QORL_PG_ADMIN_URLS", resolved_pg_urls
        )
        engine = PostgresTimingEngine(
            profile=profile,
            pg_urls=resolved_pg_urls,
            admin_pg_urls=resolved_admin_urls,
            manifest=manifest,
        )

    default_split = "small" if resolved_scale == "small" else "ceb_train"
    configure_runtime(engine, default_split=default_split)

    default_max_envs = max(16 * engine.pool_size, 128)
    raw_max_envs = os.getenv("QORL_MAX_CONCURRENT_ENVS", "").strip()
    max_envs = (
        int(raw_max_envs)
        if raw_max_envs.isdigit() and int(raw_max_envs) > 0
        else default_max_envs
    )
    fastapi_app = create_app(
        functools.partial(QorlEnvironment, engine=engine),
        CallToolAction,
        CallToolObservation,
        env_name="qorl_env",
        concurrency_config=ConcurrencyConfig(
            max_concurrent_envs=max_envs,
            session_timeout=SESSION_TIMEOUT_S,
        ),
    )

    loaded_queries_box: dict[str, list[BenchmarkQuery] | None] = {"queries": queries}

    async def _startup() -> None:
        if engine.is_initialized:
            return
        qs = loaded_queries_box["queries"]
        if qs is None:
            qs, split_name = _load_queries_for_scale(
                resolved_scale, resolved_data_dir, manifest
            )
            configure_runtime(engine, default_split=split_name)
            loaded_queries_box["queries"] = qs
        await engine.initialize(qs)
        LOGGER.info(
            "QORL OpenEnv server initialized (scale=%s, pg=%s, pg_hint_plan=%s, pool=%d)",
            resolved_scale,
            engine.pg_version,
            engine.pg_hint_plan_version,
            engine.pool_size,
        )

    async def _shutdown() -> None:
        await engine.close()

    original_lifespan = fastapi_app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def _lifespan(app_instance: FastAPI):
        async with original_lifespan(app_instance):
            await _startup()
            try:
                yield
            finally:
                await _shutdown()

    fastapi_app.router.lifespan_context = _lifespan

    @fastapi_app.get("/metrics")
    async def get_metrics() -> dict[str, Any]:
        payload = engine.get_metrics_payload()
        payload["max_concurrent_envs"] = max_envs
        return payload

    @fastapi_app.post("/calibrate/query")
    async def post_calibrate_query(req: CalibrateQueryRequest) -> dict[str, Any]:
        if not engine.is_initialized:
            raise HTTPException(
                status_code=503, detail="Worker pool is not initialized"
            )
        query_info = engine.get_cached_query(req.query_id, split=req.split)
        if query_info is None:
            query_info = engine.get_cached_query(req.query_id)
        if query_info is None:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown query_id='{req.query_id}' in split='{req.split}'",
            )
        try:
            return await engine.calibrate_query(query_info=query_info, runs=req.runs)
        except Exception as exc:
            raise HTTPException(
                status_code=503, detail=f"Calibration failed: {exc}"
            ) from exc

    @fastapi_app.post("/sessions/cancel_all")
    async def post_cancel_all(
        run_id: str | None = Query(default=None),
        episode_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        matched_envs = SESSION_REGISTRY.mark_cancelled(
            run_id=run_id, episode_id=episode_id
        )
        cancelled_pids = await engine.cancel_sessions(
            run_id=run_id, episode_id=episode_id
        )
        return {
            "run_id": run_id,
            "episode_id": episode_id,
            "cancelled_sessions": len(matched_envs),
            "cancelled_pids": cancelled_pids,
        }

    resolved_token = (
        api_token if api_token is not None else os.getenv("QORL_API_TOKEN", "")
    )
    fastapi_app.add_middleware(BearerTokenAuthMiddleware, token=resolved_token)
    fastapi_app.state.qorl_engine = engine
    return fastapi_app


app = build_app()


def main(host: str = "0.0.0.0", port: int = 8003) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
