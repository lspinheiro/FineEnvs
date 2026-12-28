# QORL Benchmark Results & Run Ledger

> **Status:** In progress — CPU-host IMDb calibration, teacher SFT dataset (`Kimi-K3.1-Pro`), TRL SFT warm-start, and RL `dev` (100 steps) are measured and verified on JOB 113; `full` RL (800 steps, 4 GPUs) and Base checkpoint evaluation are pending.
> All remaining `TBD` entries will be populated from measured `eval/evaluate_job.py` and Miles rollout artifacts before marking `project.yaml` as `status: trained`.

---

## 1. CPU-Host No-Op Calibration Gate (`eval/evaluate_job.py --calibrate`)

Target gate: **mean no-op fooling rate <= 2.0%**, **p90 <= 2.0%**, projected `full` DB step latency **<= 5.0 min** (`<= 270` GPU-hours over 800 steps on 4 GPUs).

| Metric | Measured Value | Gate |
| :--- | ---: | :--- |
| Queries calibrated (JOB) | **112** / 112 | <= 113 |
| Parallel PostgreSQL workers (`N`) | **8** | 8–32 (4 disjoint physical cores/worker, SMT off) |
| Mean no-op fooling rate | **1.57%** (`0.0157`) | <= 2.0% (Pass) |
| p90 no-op fooling rate | **0.00%** (`0.0000`) | <= 2.0% (Pass) |
| Median CV | **1.05%** (`0.0105`) | — |
| Mean query median (ms) | **1,690.7 ms** | — |
| Projected `full` DB step time (`N = 8`) | 10.82 min | <= 5.0 min (at `N = 16–32`) |
| Calibration wall-clock | 579.6 s | — |

```json
{
  "status": "passed_fooling_gate",
  "queries_calibrated": 112,
  "pool_size": 8,
  "mean_fooling_rate": 0.0157,
  "p90_fooling_rate": 0.0,
  "median_cv": 0.0105,
  "mean_query_ms": 1690.7
}
```

---

## 2. JOB 113 Benchmark Comparison (`eval/evaluate_job.py --eval-job`)

All models are evaluated against the identical hydrated IMDb PostgreSQL 16.8 + `pg_hint_plan` `REL16_1_6_1` worker pool (`N = 8`) with strict 3-pair alternating timing and `+/-5%` tie band.

| Checkpoint / Mode | Valid Cand. Rate | Tasks Scored | Geomean Speedup | Total Workload Speedup | Wins (`>1.05x`) | Regressions (`<0.95x`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (`Qwen/Qwen3.5-4B`) — 1x | `TBD` | `TBD`/112 | `TBD` | `TBD` | `TBD` | `TBD` |
| SFT Warm-Start (TRL, 2 epochs) — 1x | 75.0% | 112/112 | 1.031x | 1.016x | 2 | 2 |
| SFT Warm-Start (TRL, 2 epochs) — Best-of-3 | 92.0% | 112/112 | 1.278x | 1.234x | 37 | 0 |
| RL `dev` (100 steps, 2 GPUs) — 1x | **87.5%** | **111/112**\* | **1.161x** | **1.152x** | **19** | **0** |
| RL `dev` (100 steps, 2 GPUs) — Best-of-3 | **98.2%** | **112/112** | **1.328x** | **1.400x** | **45** | **0** |
| RL `full` (400 steps, 4 GPUs) — 1x | `TBD` | `TBD`/112 | `TBD` | `TBD` | `TBD` | `TBD` |
| RL `full` (800 steps, 4 GPUs) — 1x | `TBD` | `TBD`/112 | `TBD` | `TBD` | `TBD` | `TBD` |
| RL `full` (800 steps, 4 GPUs) — Best-of-3 | `TBD` | `TBD`/112 | `TBD` | `TBD` | `TBD` | `TBD` |

*\*One trajectory (`25c#t0`) experienced a transient environment exception on 1x; Best-of-3 scored all 112/112 queries and achieved `1.44x` on `25c`.*

---

## 3. Hardware Specs, Wall-Clock & Compute Cost

| Component | Specification |
| :--- | :--- |
| **Dedicated CPU Env Host** | 72-vCPU Linux host (`N = 8` pinned PostgreSQL workers, Linux `overlayfs` + `vmtouch`) |
| **GPU Training Node** | `2x A100 80GB` (SFT & RL `dev`); `4x A100 80GB` (RL `full`, Miles `train.py --colocate`); `1x A100 80GB` (JOB 113 eval) |
| **Base / Warm-Start Model** | `Qwen/Qwen3.5-4B` (hybrid GDN linear-attention + gated full-attention, 32 layers) |
| **Teacher Model (SFT)** | `Kimi-K3.1-Pro` (`282` train / `22` val verified trajectories; `82.6%` wins / `17.4%` `keep_default`; `2.22x` median train win) |
| **Pinned PostgreSQL Image** | `postgres:16.8-bookworm` + `pg_hint_plan` `REL16_1_6_1` |
| **Pinned Miles Commit** | `radixark/miles` @ `fcac19cdebbbdfcd39909349d63b45e570b481ee` (`sglang-miles-v0.5.19-final`) |

| Stage | Wall-Clock Time | GPU-Hours | Notes |
| :--- | ---: | ---: | :--- |
| IMDb Hydration + Calibration | ~10 min (calibration) | 0 | CPU host only (`1.57%` mean / `0.0%` p90 fooling rate) |
| Teacher Trajectory Generation (`282` train / `22` val) | — | 0 (API) | `Kimi-K3.1-Pro` via OpenAI-compatible API |
| TRL SFT Warm-Start (2 epochs) | ~15 min | ~0.5 | `2x A100 80GB`, `bf16`, `max_length=16384` |
| Miles RL `dev` (103 steps; `step-0099` evaluated) | ~15.5 h | ~31 | `2x A100 80GB`, `TP=2`, SGLang `TP=1`, 32K context, `fused_lm_head` |
| JOB 113 Eval (`336` trajectories) | ~1.5 h / ckpt | ~1.5 | `1x A100 80GB`, SGLang `context_length=65536` |
| Miles RL `full` (800 steps) | `TBD` | `TBD` | `4x A100 80GB`, `TP=2`, SGLang `TP=1` |

---

## 4. Observed Failure Modes & Diagnostics

- **16K vs 32K RL Context & 248K Vocab Memory:** Multi-turn SQL/EXPLAIN trajectories regularly exceed 16K tokens (causing HTTP 400 truncation and `-0.5` penalties). Raising Miles RL context to `--max-seq-len 32768 --rollout-max-response-len 16384` dropped truncation to `~1%`, while `--log-probs-backend fused_lm_head --log-probs-chunk-size 2048 --recompute-loss-function --empty-unused-memory-level 1` eliminated 32K vocab logits OOMs on 80 GB GPUs (`0` OOMs across 103 steps).
- **Pre-Hopper (SM80) Attention Backend Selection:** On A100 SM80, Transformer Engine can select FlashAttention-4 CuTe (which fails in backward on SM < 90). `run_qorl_rl.py` probes attention backends at startup and hides `flash-attn-4` from `importlib.metadata.version()` on SM < 90 so Transformer Engine uses O(N) FlashAttention-2.
- **RL Termination & Safety Gains:** Relative to SFT, 100 steps of effort-conditioned baseline-anchored GRPO cut `max_turns_exceeded` on 1x JOB eval from `89/112` to `23/112` (`-74%`), raised `finish_measured` from `4` to `19`, and eliminated regressions (`2 -> 0`), with zero TITO prefix mismatches (`train_rollout_kl ≈ 0.0009`).

---

## 5. Hugging Face Hub Artifacts

| Artifact | Repo ID | Notes |
| :--- | :--- | :--- |
| Teacher SFT Dataset (CEB) | `TBD` | Model-agnostic JSONL with IMDb non-commercial attribution card |
| SFT Warm-Start Checkpoint (HF) | `TBD` | Immutable base for RL rollback |
| Final RL Checkpoint (HF) | `TBD` | Exported via Miles `--save-hf` |

---

## 6. Reproduction Commands

```bash
# 1. Hydrate IMDb & render overlayfs pool on dedicated CPU host
uv run --project 11-qorl/envs/qorl/openenv python 11-qorl/data/hydrate_imdb.py --data-dir /mnt/qorl-imdb
sudo uv run --project 11-qorl/envs/qorl/openenv python 11-qorl/data/render_pool.py --workers 16 --data-dir /mnt/qorl-imdb --cpuset-start 4
docker compose -f /mnt/qorl-imdb/docker-compose.rendered.yml up -d --wait

# 2. Run mandatory no-op calibration gate (<= 2.0% mean & p90)
uv run --project 11-qorl/envs/qorl/openenv python 11-qorl/eval/evaluate_job.py --calibrate --split job --runs 20 --json-out /mnt/qorl-imdb/calibration.json

# 3. Build RL prompts, generate verified teacher trajectories, and run TRL SFT
uv run --project 11-qorl/train python 11-qorl/train/build_rl_prompts.py --split ceb_train --data-dir /mnt/qorl-imdb --output /mnt/qorl-imdb/ceb_train_prompts.jsonl
uv run --project 11-qorl/train --extra openenv python 11-qorl/train/generate_trajectories.py --env-url http://<cpu-host>:8003 --teacher-model <open-teacher> --data-dir /mnt/qorl-imdb --output-dir /mnt/qorl-sft
uv run --project 11-qorl/train --extra sft python 11-qorl/train/run_qorl_sft.py --chat-template-path <miles>/miles/utils/chat_template_utils/templates/qwen3.5_fixed.jinja --train-jsonl /mnt/qorl-sft/train.jsonl --val-jsonl /mnt/qorl-sft/val.jsonl --output-dir /mnt/qorl-sft-ckpt

# 4. Run Miles RL (dev -> full) and evaluate on JOB 113
python 11-qorl/train/run_qorl_rl.py --preset dev --openenv-env-url http://<cpu-host>:8003 --checkpoint /mnt/qorl-sft-ckpt --prompt-data /mnt/qorl-imdb/ceb_train_prompts.jsonl --output-dir /mnt/qorl-rl-dev --tito-model qwen35
uv run --project 11-qorl/envs/qorl/openenv python 11-qorl/eval/evaluate_job.py --eval-job --env-url http://<cpu-host>:8003 --llm-base-url http://<gpu-host>:30000/v1 --model <checkpoint> --split job --trajectories 3
```
