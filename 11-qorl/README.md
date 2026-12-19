# 11 · QORL: Query-Plan Optimization

**The job: inspect PostgreSQL's schema, column statistics, and default plan, propose `pg_hint_plan` overrides, verify measured execution latency, and keep only genuine speedups.**

QORL wraps a deterministic **PostgreSQL 16 + `pg_hint_plan`** query-plan search environment behind an [OpenEnv](https://github.com/openenv/OpenEnv) Model Context Protocol (MCP) server (`envs/qorl/openenv/`). Every candidate plan is verified for strict alias validity and hint application (`pg_hint_plan.debug_print = detailed`), short-circuited when equivalent to PostgreSQL's default plan, warmed up to buffer convergence, and timed over **3 alternating candidate–default pairs** (`[(C, D), (D, C), (C, D)]`) with a ±5% tie band and clipped log-speedup reward (`ln(clamp(speedup, 0.1, 10.0))`).

> **Deployment note:** QORL does not ship a hosted Hugging Face Demo Space because low-noise wall-clock measurement requires a pinned PostgreSQL 16 + `pg_hint_plan` container stack (and dedicated physical CPU cores on `imdb` runs).

## Environment Matrix

<!-- BEGIN:matrix -->
| Env | Tools | Backend | `openenv` |
|---|---|---|---|
| **qorl** | 6 | `postgresql-16+pg_hint_plan` | ✅ |
<!-- END:matrix -->

### Six `qo-agent` MCP Tools (`schema_version = "1.0"`)

| Tool | Inputs | Purpose |
| :--- | :--- | :--- |
| `inspect_relation` | `relation: str` | Columns, SQL types, nullability, indexes, `reltuples`/`relpages` (cached, `<= 4 KB`). |
| `get_column_stats` | `relation: str`, `columns?: list[str]` | Bounded `pg_stats` (top-10 MCVs, 10 sampled histogram bounds, 64-char values, `<= 4 KB`). |
| `get_plan` | `candidate_id?: str` | Compact physical plan tree (`max_nodes = 64`) for default (`None`) or a tested candidate. |
| `evaluate_candidate` | `plan_action: PlanAction` | Validates aliases/indexes, runs pre-flight `EXPLAIN` with notice parsing, short-circuits invalid/default-equivalent plans, and times up to 5 non-default candidates per episode. |
| `keep_default` | `{}` | Terminal action selecting PostgreSQL's default plan (`reward = 0.0`). |
| `finish` | `candidate_id: str` | Terminal action committing a `MEASURED` or `TIMED_OUT` candidate (`0.0` in ±5% tie band, `ln(clipped_speedup)` outside, `ln(0.1)` on timeout). |

## Environment Profiles (`small` / `imdb`)

| Dimension | `small` (Local / CI Contract) | `imdb` (Full IMDb: CEB + JOB) |
| :--- | :--- | :--- |
| **Database** | `data/small_fixture.sql` (~50 KB, `< 1 s`) | Full 8.5 GB IMDb (`VACUUM FREEZE` + `overlayfs`) |
| **Train / Eval Queries** | 6 deterministic fixture queries (`data/small_queries.json`) | Full `ceb_train` (or `--max-queries` slice) / 113 JOB |
| **Host Topology** | Single machine (`127.0.0.1`) | GPU node + separate Linux CPU env host |
| **PostgreSQL Pool (`N`)** | 1 writable container (1–2 cores, 512 MB RAM) | 8–32 timed workers (`4*N + 4` physical cores SMT-off, `96–256+` GB RAM) |
| **Model & Backend** | Scripted / API smoke (`rollout.py`) — 0 GPUs | `empero-ai/Qwen3.8-4B-Distill` (TRL SFT + Miles RL) |
| **RL Training Presets** | 0 GPUs (offline CI & local tests) | `dev` (2 GPUs, 150 steps) or `full` (4 GPUs, SFT 2 epochs + 800 steps) |

## Quickstart (`small`, `< 5 min` after image build)

Run from the FineEnvs repository root:

```bash
# 1. Offline CPU-only unit tests & static OpenEnv validation
uv run --project 11-qorl/envs/qorl/openenv --extra dev \
  pytest 11-qorl/envs/qorl/openenv/tests/test_core_hints_explain_reward.py -q
uv run --project 11-qorl/envs/qorl/openenv \
  openenv validate 11-qorl/envs/qorl/openenv --level static --skip-build

# 2. Boot the self-contained PostgreSQL 16 + pg_hint_plan + OpenEnv stack
docker compose -f 11-qorl/data/docker-compose.small.yml up -d --build
curl -fsS http://127.0.0.1:8003/health
curl -fsS http://127.0.0.1:8003/metrics

# 3. Run the deterministic scripted rollout and Docker integration tests
uv run --project 11-qorl/envs/qorl/openenv \
  python 11-qorl/envs/qorl/openenv/rollout.py --scripted
uv run --project 11-qorl/envs/qorl/openenv --extra dev \
  pytest 11-qorl/envs/qorl/openenv/tests/test_openenv_integration.py -q

# 4. Optional: run a live LLM rollout against an OpenAI-compatible endpoint
ROLLOUT_MODEL=Qwen/Qwen3-Coder-480B-A35B-Instruct:together HF_TOKEN=... \
  uv run --project 11-qorl/envs/qorl/openenv \
  python 11-qorl/envs/qorl/openenv/rollout.py

# 5. Tear down the local stack
docker compose -f 11-qorl/data/docker-compose.small.yml down -v
```

## CPU-Host Calibration, Training & Evaluation (`imdb`)

For full `imdb` runs (Milestones 2–4), isolate PostgreSQL workers on a dedicated Linux CPU host with SMT disabled, disjoint physical `cpuset` pinning (4 cores per worker), shared read-only `overlayfs` over `VACUUM FREEZE ANALYZE` `PGDATA`, and `ulimit -n 1048576`:

```bash
# Hydrate IMDb + CEB/JOB and write .hydrated_manifest.json (Milestone 2)
python 11-qorl/data/hydrate_imdb.py --data-dir /var/lib/qorl/imdb

# Render overlayfs worker pool and launch OpenEnv + N pinned PostgreSQL workers
python 11-qorl/data/render_pool.py --workers 16 --data-dir /var/lib/qorl/imdb --cpuset-start 4
docker compose -f /var/lib/qorl/imdb/docker-compose.rendered.yml up -d

# Hard pre-RL calibration gate (requires <= 2.0% mean and p90 no-op fooling rate)
python 11-qorl/eval/evaluate_job.py --calibrate --env-url http://<cpu-host>:8003

# Teacher trajectory generation, TRL SFT warm-start, Miles RL (dev/full presets), and JOB 113 eval (Milestones 3–4)
python 11-qorl/train/generate_trajectories.py --env-url http://<cpu-host>:8003 --output-dir /tmp/qorl-sft
python 11-qorl/train/run_qorl_sft.py --chat-template-path <miles>/miles/utils/chat_template_utils/templates/qwen3.5_fixed.jinja --train-jsonl /tmp/qorl-sft/train.jsonl --output-dir /tmp/qorl-sft-ckpt
python 11-qorl/train/run_qorl_rl.py --preset dev --openenv-env-url http://<cpu-host>:8003 --checkpoint /tmp/qorl-sft-ckpt --prompt-data /tmp/ceb_train.jsonl --output-dir /tmp/qorl-rl-dev
python 11-qorl/eval/evaluate_job.py --eval-job --env-url http://<cpu-host>:8003
```

### Optional Experiment Tracking

Experiment tracking is **opt-in** (`--tracker none` by default, zero tracking dependencies required). Install optional SDKs via `uv sync --project 11-qorl/train --extra tracking` and pass `--tracker` (single or comma-separated from `wandb`, `tensorboard`, `mlflow`, `trackio`) to `run_qorl_sft.py`, `run_qorl_rl.py`, or `evaluate_job.py`:

```bash
# Full SFT + Miles RL + JOB eval curves in W&B (or --tracker tensorboard / mlflow / wandb,trackio)
python 11-qorl/train/run_qorl_sft.py ... --tracker wandb --tracker-project qorl
python 11-qorl/train/run_qorl_rl.py ... --tracker wandb,trackio --tracker-project qorl --trackio-space <user>/qorl-trackio
python 11-qorl/eval/evaluate_job.py --eval-job ... --tracker wandb --tracker-project qorl --tracker-step 800
```

- `wandb`, `tensorboard`, and `mlflow` wire directly into TRL `report_to` and Miles' native `--use-*` backends (logging both Megatron `train/*` and `qorl/*` rollout metrics).
- `trackio` wires natively into TRL SFT and logs `qorl/*` rollout metrics + JOB 113 summaries from a single process (safe local SQLite + optional `--trackio-space` HF Space sync).

## Attribution & Licensing

- **Code:** Apache-2.0 (see repository root [`LICENSE`](../LICENSE)).
- **Benchmarks & IMDb Data:** The Join Order Benchmark (JOB) and Cardinality Estimation Benchmark (CEB) operate over IMDb data subject to IMDb's non-commercial research terms. IMDb dumps are never committed to Git or baked into Docker images; they are downloaded and checksum-verified externally at hydration time.
- **Reference:** Inspired by [QORL: Measured Query-Plan Search and Baseline-Anchored RL](https://rohanbansal.com/qorl).
