# QORL Benchmark Results & Run Ledger

> **Status:** Pending dedicated CPU-host IMDb calibration and multi-GPU SFT + RL runs.
> All table entries marked `TBD` will be populated from measured `eval/evaluate_job.py` and Miles rollout artifacts before marking `project.yaml` as `status: trained`.

---

## 1. CPU-Host No-Op Calibration Gate (`eval/evaluate_job.py --calibrate`)

Target gate: **mean no-op fooling rate <= 2.0%**, **p90 <= 2.0%**, projected `full` DB step latency **<= 5.0 min** (`<= 270` GPU-hours over 800 steps on 4 GPUs).

| Metric | Measured Value | Gate |
| :--- | ---: | :--- |
| Queries calibrated (JOB) | `TBD` / 113 | 113 |
| Parallel PostgreSQL workers (`N`) | `TBD` | 8–32 (4 disjoint physical cores/worker, SMT off) |
| Mean no-op fooling rate | `TBD` | <= 2.0% |
| p90 no-op fooling rate | `TBD` | <= 2.0% |
| Median CV | `TBD` | — |
| Mean query median (ms) | `TBD` | — |
| Projected `full` DB step time | `TBD` | <= 5.0 min |
| Projected 800-step 4-GPU budget | `TBD` | <= 270 GPU-h |

```json
{
  "status": "pending_cpu_host_calibration"
}
```

---

## 2. JOB 113 Benchmark Comparison (`eval/evaluate_job.py --eval-job`)

All models are evaluated against the identical hydrated IMDb PostgreSQL 16.8 + `pg_hint_plan` `REL16_1_6_1` worker pool with strict 3-pair alternating timing and `+/-5%` tie band.

| Checkpoint / Mode | Valid Cand. Rate | Tasks Scored | Geomean Speedup | Total Workload Speedup | Wins (`>1.05x`) | Regressions (`<0.95x`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (`empero-ai/Qwen3.8-4B-Distill`) — 1x | `TBD` | `TBD`/113 | `TBD` | `TBD` | `TBD` | `TBD` |
| SFT Warm-Start (TRL, 2 epochs) — 1x | `TBD` | `TBD`/113 | `TBD` | `TBD` | `TBD` | `TBD` |
| RL `dev` (150 steps, 2 GPUs) — 1x | `TBD` | `TBD`/113 | `TBD` | `TBD` | `TBD` | `TBD` |
| RL `full` (400 steps, 4 GPUs) — 1x | `TBD` | `TBD`/113 | `TBD` | `TBD` | `TBD` | `TBD` |
| RL `full` (800 steps, 4 GPUs) — 1x | `TBD` | `TBD`/113 | `TBD` | `TBD` | `TBD` | `TBD` |
| RL `full` (800 steps, 4 GPUs) — Best-of-3 | `TBD` | `TBD`/113 | `TBD` | `TBD` | `TBD` | `TBD` |

---

## 3. Hardware Specs, Wall-Clock & Compute Cost

| Component | Specification |
| :--- | :--- |
| **Dedicated CPU Env Host** | `TBD` (`4*N + 4` physical cores, SMT off, `>= 96 GB` RAM, Linux `overlayfs` + `vmtouch`) |
| **GPU Training Node** | `TBD` (2 GPUs for SFT & RL `dev`; 4 GPUs for RL `full`, Miles `train.py --colocate`) |
| **Pinned PostgreSQL Image** | `postgres:16.8-bookworm` + `pg_hint_plan` `REL16_1_6_1` |
| **Pinned Miles Commit** | `radixark/miles` @ `fcac19cdebbbdfcd39909349d63b45e570b481ee` (`sglang-miles-v0.5.19-final`) |

| Stage | Wall-Clock Time | GPU-Hours | Notes |
| :--- | ---: | ---: | :--- |
| IMDb Hydration + Calibration | `TBD` | 0 | CPU host only |
| Teacher Trajectory Generation (`>= 280` train / `>= 20` val) | `TBD` | `TBD` | Open-weights teacher via OpenAI-compat API |
| TRL SFT Warm-Start (2 epochs) | `TBD` | `TBD` | 2 GPUs, `bf16`, `max_length=16384` |
| Miles RL `dev` (150 steps) | `TBD` | `TBD` | 2 GPUs, `TP=2`, SGLang `TP=1` |
| Miles RL `full` (800 steps) | `TBD` | `TBD` | 4 GPUs, `TP=2`, SGLang `TP=1` |

---

## 4. Observed Failure Modes & Diagnostics

*(To be populated during CPU calibration, teacher pilot, SFT, and RL `dev` → `full` runs: e.g., ignored hint patterns, `TIMED_OUT` queries, inline default dispersion drift events, and `tito_session_mismatch_rate`.)*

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
