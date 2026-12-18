# QORL OpenEnv Port (`qorl_env`)

OpenEnv MCP server and async client for PostgreSQL 16 + `pg_hint_plan` query-plan optimization.

## Local `small` Setup

Install environment and test dependencies with `uv`:

```bash
cd 11-qorl/envs/qorl/openenv
uv sync --extra dev
```

Run offline CPU-only unit tests (no Docker required):

```bash
uv run --extra dev pytest tests/test_core_hints_explain_reward.py -q
```

Start the self-contained `small` PostgreSQL + OpenEnv Docker stack (from `11-qorl/`):

```bash
docker compose -f data/docker-compose.small.yml up -d --build
curl -fsS http://127.0.0.1:8003/health
curl -fsS http://127.0.0.1:8003/metrics
```

Run the scripted rollout and integration tests:

```bash
uv run --project envs/qorl/openenv python envs/qorl/openenv/rollout.py --scripted
uv run --project envs/qorl/openenv --extra dev pytest envs/qorl/openenv/tests/test_openenv_integration.py -q
```

Run a live LLM rollout (OpenAI-compatible endpoint):

```bash
ROLLOUT_MODEL=Qwen/Qwen3-Coder-480B-A35B-Instruct:together HF_TOKEN=... \
  uv run --project envs/qorl/openenv python envs/qorl/openenv/rollout.py
```

## Remote Dedicated CPU-Host Deployment (`imdb`)

For full `imdb` runs, deploy the PostgreSQL pool and OpenEnv server on a dedicated Linux CPU host isolated from the GPU training cluster over a private VPC, Tailscale, or SSH tunnel:

```bash
ulimit -n 1048576
export QORL_SCALE=imdb
export QORL_PG_URLS="postgresql://qorl_ro:qorl_ro@127.0.0.1:5433/imdb,..."
export QORL_MANIFEST_PATH=/var/lib/qorl/imdb/.hydrated_manifest.json
export QORL_API_TOKEN="<shared-secret-token>"
uvicorn server.app:app --host 0.0.0.0 --port 8003
```

## Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `QORL_SCALE` | `small` | Dataset/environment profile (`small`, `imdb`) from `data/profiles.yaml`. |
| `QORL_PG_URLS` | `postgresql://qorl_ro:qorl_ro@127.0.0.1:5432/qorl_small` | Comma-separated PostgreSQL worker DSNs for the FIFO timing pool. |
| `QORL_PG_ADMIN_URLS` | *(same as `QORL_PG_URLS`)* | Optional comma-separated DSNs used for `pg_cancel_backend` / `pg_terminate_backend`. |
| `QORL_DATA_DIR` | `11-qorl/data` | Path to benchmark query files and `profiles.yaml`. |
| `QORL_MANIFEST_PATH` | *(required on `imdb`)* | Path to `.hydrated_manifest.json` validated at startup. |
| `QORL_API_TOKEN` | *(unset)* | Optional bearer token enforced across HTTP and WebSocket endpoints (exempting `GET /health`). |
| `OPENENV_URL` | `http://127.0.0.1:8003` | Target OpenEnv server URL for `rollout.py` and `client.py`. |
| `ROLLOUT_MODEL` | *(unset -> `--scripted`)* | OpenAI-compatible model identifier for `rollout.py`. |
