#!/usr/bin/env python3
"""No-op calibration (`--calibrate`) and JOB 113 benchmark evaluation (`--eval-job`) for QORL."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

_QORL_ROOT = Path(__file__).resolve().parents[1] / "envs" / "qorl"
_TRAIN_ROOT = Path(__file__).resolve().parents[1] / "train"
for _p in (str(_QORL_ROOT / "openenv"), str(_QORL_ROOT), str(_TRAIN_ROOT)):
    if _p not in sys.path:
        sys.path.append(_p)

from client import EpisodeResult, run_llm_episode, run_scripted_episode  # noqa: E402
from core import (  # noqa: E402
    TIE_BAND,
    compute_noop_fooling_rate,
    load_benchmark_split,
    load_profiles,
)
from core.schema import HydratedManifest, SplitName  # noqa: E402
from tracking import (  # noqa: E402
    add_tracker_arguments,
    log_scalars_once,
    parse_trackers,
)

WIN_THRESHOLD = 1.0 + TIE_BAND
REGRESSION_THRESHOLD = 1.0 - TIE_BAND
DEFAULT_MAX_FOOLING = 0.02
MAX_STEP_LATENCY_MIN = 5.0
MAX_FULL_GPU_HOURS = 270.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) over a non-empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def summarize_calibration(
    per_query_results: Sequence[dict[str, Any]],
    *,
    pool_size: int,
    wall_elapsed_s: float,
    max_mean_fooling: float = DEFAULT_MAX_FOOLING,
    max_p90_fooling: float = DEFAULT_MAX_FOOLING,
    full_trajectories_per_step: int = 64,
    avg_candidates_per_traj: float = 4.0,
    avg_queries_per_candidate: float = 12.0,
    full_rl_steps: int = 800,
    full_gpus: int = 4,
) -> dict[str, Any]:
    """Aggregate per-query 120-trial no-op calibration results and step-latency projections."""
    if not per_query_results:
        raise ValueError("No calibration query results to summarize")

    fooling_rates = [float(r["fooling_rate"]) for r in per_query_results]
    cvs = [float(r["cv"]) for r in per_query_results]
    medians_ms = [float(r["median_ms"]) for r in per_query_results]

    mean_fooling = float(statistics.mean(fooling_rates))
    p90_fooling = percentile(fooling_rates, 90.0)
    median_cv = float(statistics.median(cvs))
    mean_query_s = float(statistics.mean(medians_ms)) / 1000.0

    # Projected N-way RL step DB time and 800-step 4-GPU budget
    queries_per_step = (
        full_trajectories_per_step * avg_candidates_per_traj * avg_queries_per_candidate
    )
    est_step_db_s = (queries_per_step / max(1, pool_size)) * mean_query_s
    est_step_db_min = est_step_db_s / 60.0
    est_full_gpu_hours = (est_step_db_min * full_rl_steps / 60.0) * full_gpus

    passed_fooling = (mean_fooling <= max_mean_fooling) and (
        p90_fooling <= max_p90_fooling
    )
    passed_latency = est_step_db_min <= MAX_STEP_LATENCY_MIN

    worst_queries = sorted(
        per_query_results,
        key=lambda item: (-float(item["fooling_rate"]), -float(item["cv"])),
    )[:10]

    return {
        "queries_calibrated": len(per_query_results),
        "pool_size": pool_size,
        "wall_elapsed_s": round(wall_elapsed_s, 3),
        "mean_fooling_rate": mean_fooling,
        "p90_fooling_rate": p90_fooling,
        "median_cv": median_cv,
        "mean_query_ms": round(mean_query_s * 1000.0, 3),
        "estimated_step_db_min": round(est_step_db_min, 3),
        "estimated_full_gpu_hours": round(est_full_gpu_hours, 2),
        "max_mean_fooling_rate": max_mean_fooling,
        "max_p90_fooling_rate": max_p90_fooling,
        "passed_fooling_gate": passed_fooling,
        "passed_latency_gate": passed_latency,
        "passed": passed_fooling,
        "worst_queries": worst_queries,
        "per_query": list(per_query_results),
    }


@dataclass(frozen=True)
class MeasuredCandidate:
    """One MEASURED candidate observed during an evaluation episode."""

    candidate_id: str
    speedup: float
    default_median_ms: float
    candidate_median_ms: float


@dataclass
class EpisodeEvalSummary:
    """Normalized per-episode metrics used for single-trajectory and best-of-K aggregation."""

    query_id: str
    trajectory_idx: int
    scored: bool
    has_valid_candidate: bool
    terminal_reason: str
    reward: float | None
    selected_candidate_id: str | None
    effective_speedup: float
    default_median_ms: float
    selected_median_ms: float
    measured_candidates: list[MeasuredCandidate] = field(default_factory=list)
    infra_error: str | None = None


def extract_episode_eval_metrics(
    ep: EpisodeResult,
    *,
    baseline_default_ms: float | None = None,
    trajectory_idx: int = 0,
) -> EpisodeEvalSummary:
    """Extract normalized JOB evaluation metrics from one completed EpisodeResult."""
    has_valid = False
    measured: list[MeasuredCandidate] = []
    by_id: dict[str, MeasuredCandidate] = {}

    for turn in ep.turns:
        if turn.tool_name != "evaluate_candidate":
            continue
        if turn.hint_status == "APPLIED_ALL":
            has_valid = True
        payload = turn.payload or {}
        if (
            turn.eval_status == "MEASURED"
            and turn.speedup is not None
            and payload.get("default_median_ms") is not None
            and payload.get("candidate_median_ms") is not None
        ):
            cand = MeasuredCandidate(
                candidate_id=str(payload.get("candidate_id") or ""),
                speedup=float(turn.speedup),
                default_median_ms=float(payload["default_median_ms"]),
                candidate_median_ms=float(payload["candidate_median_ms"]),
            )
            measured.append(cand)
            if cand.candidate_id:
                by_id[cand.candidate_id] = cand

    fallback_default_ms = (
        measured[0].default_median_ms
        if measured
        else (float(baseline_default_ms) if baseline_default_ms is not None else 0.0)
    )
    selected_id = ep.telemetry.get("selected_candidate_id")

    if ep.infra_error is not None:
        return EpisodeEvalSummary(
            query_id=ep.query_id,
            trajectory_idx=trajectory_idx,
            scored=False,
            has_valid_candidate=has_valid,
            terminal_reason=ep.terminal_reason,
            reward=None,
            selected_candidate_id=selected_id,
            effective_speedup=1.0,
            default_median_ms=fallback_default_ms,
            selected_median_ms=fallback_default_ms,
            measured_candidates=measured,
            infra_error=ep.infra_error,
        )

    # Single-trajectory selection: map keep_default / tie-band / failed / timed-out / truncated -> 1.0
    selected_cand = by_id.get(str(selected_id)) if selected_id else None
    if (
        ep.terminal_reason == "finish_measured"
        and selected_cand is not None
        and abs(selected_cand.speedup - 1.0) > TIE_BAND
    ):
        eff_speedup = selected_cand.speedup
        def_ms = selected_cand.default_median_ms
        sel_ms = selected_cand.candidate_median_ms
    else:
        eff_speedup = 1.0
        def_ms = fallback_default_ms
        sel_ms = fallback_default_ms

    return EpisodeEvalSummary(
        query_id=ep.query_id,
        trajectory_idx=trajectory_idx,
        scored=True,
        has_valid_candidate=has_valid,
        terminal_reason=ep.terminal_reason,
        reward=ep.reward,
        selected_candidate_id=selected_id,
        effective_speedup=eff_speedup,
        default_median_ms=def_ms,
        selected_median_ms=sel_ms,
        measured_candidates=measured,
    )


def aggregate_eval_metrics(
    per_query_trajectories: dict[str, list[EpisodeEvalSummary]],
    *,
    trajectories: int = 1,
) -> dict[str, Any]:
    """Compute JOB benchmark metrics for single-trajectory (1x) or best-of-K mode."""
    total_tasks = len(per_query_trajectories)
    if total_tasks == 0:
        raise ValueError("No evaluation episodes to aggregate")

    valid_tasks = 0
    scored_tasks = 0
    speedups: list[float] = []
    total_default_ms = 0.0
    total_selected_ms = 0.0
    wins = 0
    regressions = 0
    per_query_out: list[dict[str, Any]] = []

    for query_id in sorted(per_query_trajectories.keys()):
        traj_list = per_query_trajectories[query_id][:trajectories]
        if not traj_list:
            continue

        if trajectories == 1:
            ep = traj_list[0]
            has_valid = ep.has_valid_candidate
            scored = ep.scored
            eff_speedup = ep.effective_speedup
            def_ms = ep.default_median_ms
            sel_ms = ep.selected_median_ms
            mode_reason = ep.terminal_reason
        else:
            has_valid = any(ep.has_valid_candidate for ep in traj_list)
            scored = any(ep.scored for ep in traj_list)
            all_measured = [c for ep in traj_list for c in ep.measured_candidates]
            best = max(all_measured, key=lambda c: c.speedup) if all_measured else None
            fallback_def = next(
                (ep.default_median_ms for ep in traj_list if ep.default_median_ms > 0),
                0.0,
            )
            if best is not None and best.speedup > WIN_THRESHOLD:
                eff_speedup = best.speedup
                def_ms = best.default_median_ms
                sel_ms = best.candidate_median_ms
                mode_reason = "best_of_k_win"
            else:
                eff_speedup = 1.0
                def_ms = best.default_median_ms if best is not None else fallback_def
                sel_ms = def_ms
                mode_reason = "best_of_k_fallback"

        if has_valid:
            valid_tasks += 1
        if scored:
            scored_tasks += 1
            speedups.append(eff_speedup)
            total_default_ms += def_ms
            total_selected_ms += sel_ms
            if eff_speedup > WIN_THRESHOLD:
                wins += 1
            elif eff_speedup < REGRESSION_THRESHOLD:
                regressions += 1

        per_query_out.append(
            {
                "query_id": query_id,
                "scored": scored,
                "has_valid_candidate": has_valid,
                "speedup": round(eff_speedup, 4),
                "default_median_ms": round(def_ms, 3),
                "selected_median_ms": round(sel_ms, 3),
                "reason": mode_reason,
            }
        )

    geomean = (
        math.exp(sum(math.log(s) for s in speedups) / len(speedups))
        if speedups
        else 1.0
    )
    workload_speedup = (
        (total_default_ms / total_selected_ms) if total_selected_ms > 0 else 1.0
    )

    return {
        "trajectories": trajectories,
        "total_tasks": total_tasks,
        "tasks_scored": scored_tasks,
        "valid_candidate_rate": valid_tasks / total_tasks,
        "geometric_mean_speedup": geomean,
        "total_workload_speedup": workload_speedup,
        "total_default_ms": round(total_default_ms, 3),
        "total_selected_ms": round(total_selected_ms, 3),
        "wins": wins,
        "regressions": regressions,
        "per_query": per_query_out,
    }


def _auth_headers(api_token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_token}"} if api_token else {}


def _load_manifest_baselines(data_dir: Path | None) -> dict[str, float]:
    if data_dir is None:
        return {}
    manifest_path = data_dir / ".hydrated_manifest.json"
    if not manifest_path.exists():
        return {}
    manifest = HydratedManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    return dict(manifest.default_baseline_ms)


def _load_manifest_excluded(data_dir: Path | None) -> set[str]:
    if data_dir is None:
        return set()
    manifest_path = data_dir / ".hydrated_manifest.json"
    if not manifest_path.exists():
        return set()
    manifest = HydratedManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    return set(manifest.excluded_queries.keys())


async def run_calibration(
    *,
    env_url: str,
    split: SplitName,
    data_dir: Path | None,
    runs: int,
    concurrency: int | None,
    max_queries: int | None,
    api_token: str | None,
    max_mean_fooling: float,
    max_p90_fooling: float,
) -> dict[str, Any]:
    """Fan out N concurrent POST /calibrate/query requests across the target benchmark split."""
    base_url = env_url.rstrip("/")
    headers = _auth_headers(api_token)
    excluded = _load_manifest_excluded(data_dir)
    queries = load_benchmark_split(
        split, data_dir=data_dir, max_queries=max_queries, excluded_queries=excluded
    )

    async with httpx.AsyncClient(
        base_url=base_url, headers=headers, timeout=600.0
    ) as http:
        health = await http.get("/health")
        health.raise_for_status()
        metrics_resp = await http.get("/metrics")
        metrics_resp.raise_for_status()
        metrics = metrics_resp.json()

        pool_size = int(metrics.get("pool_size") or 1)
        workers = concurrency or pool_size
        sem = asyncio.Semaphore(workers)
        done_count = 0
        total_queries = len(queries)

        async def _calibrate_one(query_id: str) -> dict[str, Any]:
            nonlocal done_count
            async with sem:
                resp = await http.post(
                    "/calibrate/query",
                    json={"query_id": query_id, "split": split, "runs": runs},
                )
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"POST /calibrate/query failed for query_id={query_id!r} "
                        f"(HTTP {resp.status_code}): {resp.text}"
                    )
                body = resp.json()
                stats = compute_noop_fooling_rate(
                    body["default_ms_runs"], tie_band=TIE_BAND
                )
                done_count += 1
                if done_count % 10 == 0 or done_count == total_queries:
                    print(
                        f"[calibrate] {done_count}/{total_queries} "
                        f"(last={query_id}, fooling={stats['fooling_rate']:.3f})",
                        flush=True,
                    )
                return {
                    "query_id": query_id,
                    "worker_id": body.get("worker_id"),
                    "warmup_runs": body.get("warmup_runs"),
                    "warmup_converged": body.get("warmup_converged"),
                    **stats,
                }

        t0 = time.monotonic()
        results = await asyncio.gather(*(_calibrate_one(q.query_id) for q in queries))
        elapsed = time.monotonic() - t0

    summary = summarize_calibration(
        results,
        pool_size=workers,
        wall_elapsed_s=elapsed,
        max_mean_fooling=max_mean_fooling,
        max_p90_fooling=max_p90_fooling,
    )
    summary["server_metrics"] = metrics
    return summary


async def run_job_evaluation(
    *,
    env_url: str,
    split: SplitName,
    data_dir: Path | None,
    max_queries: int | None,
    trajectories: int,
    concurrency: int,
    api_token: str | None,
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    temperature: float | None,
    max_tokens: int | None,
    max_turns: int,
    scripted: bool,
) -> dict[str, Any]:
    """Evaluate an inference endpoint (or scripted smoke agent) on JOB across 1 or K trajectories."""
    excluded = _load_manifest_excluded(data_dir)
    queries = load_benchmark_split(
        split, data_dir=data_dir, max_queries=max_queries, excluded_queries=excluded
    )
    baselines = _load_manifest_baselines(data_dir)
    sem = asyncio.Semaphore(max(1, concurrency))

    llm_client: AsyncOpenAI | None = None
    if not scripted:
        if not model:
            raise ValueError(
                "--model is required for --eval-job unless --scripted is passed"
            )
        resolved_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("HF_TOKEN")
            or "EMPTY"
        )
        llm_client = AsyncOpenAI(api_key=resolved_key, base_url=base_url or None)

    per_query: dict[str, list[EpisodeEvalSummary]] = {q.query_id: [] for q in queries}
    total_episodes = len(queries) * trajectories
    done_episodes = 0
    wins_so_far = 0
    errors_so_far = 0

    async def _eval_one(query_id: str, traj_idx: int) -> EpisodeEvalSummary:
        nonlocal done_episodes, wins_so_far, errors_so_far
        async with sem:
            if scripted:
                ep = await run_scripted_episode(
                    env_url=env_url,
                    query_id=query_id,
                    split=split,
                    run_id=f"eval-t{traj_idx}",
                    api_token=api_token,
                )
            else:
                assert llm_client is not None and model is not None
                ep = await run_llm_episode(
                    env_url=env_url,
                    llm_client=llm_client,
                    model=model,
                    query_id=query_id,
                    split=split,
                    run_id=f"eval-t{traj_idx}",
                    api_token=api_token,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_turns=max_turns,
                )
            summary = extract_episode_eval_metrics(
                ep,
                baseline_default_ms=baselines.get(query_id),
                trajectory_idx=traj_idx,
            )
            done_episodes += 1
            if summary.effective_speedup > WIN_THRESHOLD:
                wins_so_far += 1
            if summary.infra_error:
                errors_so_far += 1
                print(
                    f"[eval] infra_error on {query_id}#t{traj_idx}: {summary.infra_error}",
                    flush=True,
                )
            if done_episodes % 10 == 0 or done_episodes == total_episodes:
                print(
                    f"[eval] {done_episodes}/{total_episodes} "
                    f"(last={query_id}#t{traj_idx} reason={summary.terminal_reason} "
                    f"speedup={summary.effective_speedup:.3f}x wins={wins_so_far} errs={errors_so_far})",
                    flush=True,
                )
            return summary

    tasks = [
        _eval_one(q.query_id, traj_idx)
        for q in queries
        for traj_idx in range(trajectories)
    ]
    completed = await asyncio.gather(*tasks)
    for summary in completed:
        per_query[summary.query_id].append(summary)
    for qid in per_query:
        per_query[qid].sort(key=lambda item: item.trajectory_idx)

    report: dict[str, Any] = {
        "split": split,
        "model": "scripted" if scripted else model,
        "single_trajectory": aggregate_eval_metrics(per_query, trajectories=1),
    }
    if trajectories > 1:
        report[f"best_of_{trajectories}"] = aggregate_eval_metrics(
            per_query, trajectories=trajectories
        )
    return report


def _format_calibration_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "### QORL No-Op Calibration Report",
        "",
        "| Metric | Value | Gate |",
        "| :--- | ---: | :--- |",
        f"| Queries calibrated | {summary['queries_calibrated']} | — |",
        f"| Parallel workers (`N`) | {summary['pool_size']} | — |",
        f"| Mean no-op fooling rate | {summary['mean_fooling_rate'] * 100:.2f}% | <= {summary['max_mean_fooling_rate'] * 100:.1f}% |",
        f"| p90 no-op fooling rate | {summary['p90_fooling_rate'] * 100:.2f}% | <= {summary['max_p90_fooling_rate'] * 100:.1f}% |",
        f"| Median CV | {summary['median_cv'] * 100:.2f}% | — |",
        f"| Mean query median (ms) | {summary['mean_query_ms']:.2f} | — |",
        f"| Projected `full` DB step time | {summary['estimated_step_db_min']:.2f} min | <= {MAX_STEP_LATENCY_MIN:.1f} min |",
        f"| Projected 800-step 4-GPU budget | {summary['estimated_full_gpu_hours']:.1f} GPU-h | <= {MAX_FULL_GPU_HOURS:.0f} GPU-h |",
    ]
    if not summary["passed"]:
        lines.extend(
            [
                "",
                "#### Worst Queries (Variance Diagnostics)",
                "",
                "| Query | Fooling Rate | CV | Median (ms) | Warmup Converged |",
                "| :--- | ---: | ---: | ---: | :--- |",
            ]
        )
        for q in summary["worst_queries"]:
            lines.append(
                f"| `{q['query_id']}` | {q['fooling_rate'] * 100:.2f}% | "
                f"{q['cv'] * 100:.2f}% | {q['median_ms']:.2f} | {q['warmup_converged']} |"
            )
        lines.extend(
            [
                "",
                "Remediation: verify SMT is disabled, workers pin 4 disjoint physical cores via `cpuset`, "
                "OS page cache is pre-warmed (`overlayfs` lowerdir), and lower `--workers N` if contention persists.",
            ]
        )
    return "\n".join(lines)


def _format_eval_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"### QORL Evaluation Summary (`{report['model']}` on `{report['split']}`)",
        "",
        "| Mode | Valid Cand. Rate | Tasks Scored | Geomean Speedup | Total Workload Speedup | Wins (>1.05x) | Regressions (<0.95x) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in (
        ("Single trajectory (1x)", "single_trajectory"),
        *(
            (f"Best-of-{k.split('_')[-1]}", k)
            for k in report
            if k.startswith("best_of_")
        ),
    ):
        m = report[key]
        lines.append(
            f"| {label} | {m['valid_candidate_rate'] * 100:.1f}% | "
            f"{m['tasks_scored']}/{m['total_tasks']} | "
            f"{m['geometric_mean_speedup']:.3f}x | "
            f"{m['total_workload_speedup']:.3f}x | "
            f"{m['wins']} | {m['regressions']} |"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run QORL no-op calibration (--calibrate) or JOB evaluation (--eval-job)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--calibrate",
        action="store_true",
        help="Run N-way parallel no-op calibration via POST /calibrate/query.",
    )
    mode.add_argument(
        "--eval-job",
        action="store_true",
        help="Evaluate a model checkpoint (or --scripted smoke agent) across JOB queries.",
    )
    parser.add_argument(
        "--env-url",
        default=os.environ.get("OPENENV_URL", "http://127.0.0.1:8003"),
        help="QORL OpenEnv server base URL.",
    )
    parser.add_argument(
        "--api-token",
        default=os.environ.get("QORL_API_TOKEN", ""),
        help="Optional Bearer token for the QORL OpenEnv server.",
    )
    parser.add_argument(
        "--split",
        choices=("small", "ceb_train", "ceb_val", "job"),
        default="job",
        help="Benchmark split to calibrate or evaluate (default: job).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing hydrated benchmark splits and .hydrated_manifest.json.",
    )
    parser.add_argument(
        "--max-queries", type=int, default=None, help="Optional query slice limit."
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Concurrent workers (defaults to server pool_size for --calibrate, 4 for --eval-job).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Default executions per query in --calibrate (default: 20 -> 120 trials).",
    )
    parser.add_argument(
        "--max-mean-fooling",
        type=float,
        default=None,
        help="Override max mean fooling rate threshold (default: from profiles.yaml, 0.02).",
    )
    parser.add_argument(
        "--max-p90-fooling",
        type=float,
        default=None,
        help="Override max p90 fooling rate threshold (default: from profiles.yaml, 0.02).",
    )
    parser.add_argument(
        "--model", default=os.environ.get("ROLLOUT_MODEL", ""), help="Model name."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", ""),
        help="OpenAI-compatible inference base URL (e.g., SGLang server).",
    )
    parser.add_argument("--api-key", default="", help="Optional inference API key.")
    parser.add_argument(
        "--temperature", type=float, default=0.7, help="Sampling temperature."
    )
    parser.add_argument(
        "--max-tokens", type=int, default=None, help="Max generation tokens."
    )
    parser.add_argument(
        "--max-turns", type=int, default=15, help="Max turns per episode."
    )
    parser.add_argument(
        "--trajectories",
        type=int,
        default=1,
        help="Trajectories per query in --eval-job (1 for single, 3 for best-of-3).",
    )
    parser.add_argument(
        "--scripted",
        action="store_true",
        help="Use deterministic scripted agent in --eval-job (smoke test without LLM).",
    )
    parser.add_argument(
        "--output-json", type=Path, default=None, help="Write JSON report path."
    )
    parser.add_argument(
        "--output-md", type=Path, default=None, help="Write Markdown report path."
    )
    add_tracker_arguments(parser, default_project="qorl-eval", include_step=True)
    return parser.parse_args(argv)


def _calibration_tracking_scalars(summary: dict[str, Any]) -> dict[str, float]:
    return {
        "calibration/queries_calibrated": float(summary.get("queries_calibrated", 0)),
        "calibration/pool_size": float(summary.get("pool_size", 0)),
        "calibration/mean_fooling_rate": float(summary.get("mean_fooling_rate", 0.0)),
        "calibration/p90_fooling_rate": float(summary.get("p90_fooling_rate", 0.0)),
        "calibration/median_cv": float(summary.get("median_cv", 0.0)),
        "calibration/mean_query_median_ms": float(
            summary.get("mean_query_ms", summary.get("mean_query_median_ms", 0.0))
        ),
        "calibration/projected_full_step_min": float(
            summary.get(
                "estimated_step_db_min", summary.get("projected_full_step_min", 0.0)
            )
        ),
        "calibration/projected_full_gpu_hours": float(
            summary.get(
                "estimated_full_gpu_hours",
                summary.get("projected_full_gpu_hours", 0.0),
            )
        ),
        "calibration/passed": 1.0 if summary.get("passed") else 0.0,
    }


def _eval_tracking_scalars(report: dict[str, Any]) -> dict[str, float]:
    scalars: dict[str, float] = {}

    def _emit(prefix: str, block: Any) -> None:
        if not isinstance(block, dict):
            return
        key_map = (
            ("valid_candidate_rate", "valid_candidate_rate"),
            ("tasks_scored", "tasks_scored"),
            ("geometric_mean_speedup", "geomean_speedup"),
            ("geomean_speedup", "geomean_speedup"),
            ("total_workload_speedup", "total_workload_speedup"),
            ("wins", "wins"),
            ("regressions", "regressions"),
        )
        for src_key, dst_key in key_map:
            if src_key in block and block[src_key] is not None:
                scalars[f"{prefix}/{dst_key}"] = float(block[src_key])

    _emit("eval/single", report.get("single_trajectory") or report.get("single"))
    best_block = report.get("best_of_k")
    if best_block is None:
        for key, val in report.items():
            if key.startswith("best_of_") and isinstance(val, dict):
                best_block = val
                break
    _emit("eval/best_of_k", best_block)
    return scalars


async def _async_main(args: argparse.Namespace) -> int:
    profiles = load_profiles()
    profile = profiles["small" if args.split == "small" else "imdb"]
    api_token = args.api_token or None

    if args.calibrate:
        max_mean = (
            args.max_mean_fooling
            if args.max_mean_fooling is not None
            else profile.max_mean_fooling_rate
        )
        max_p90 = (
            args.max_p90_fooling
            if args.max_p90_fooling is not None
            else profile.max_p90_fooling_rate
        )
        summary = await run_calibration(
            env_url=args.env_url,
            split=args.split,
            data_dir=args.data_dir,
            runs=args.runs,
            concurrency=args.concurrency,
            max_queries=args.max_queries,
            api_token=api_token,
            max_mean_fooling=max_mean,
            max_p90_fooling=max_p90,
        )
        md = _format_calibration_markdown(summary)
        print(md)
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
        if args.output_md:
            args.output_md.parent.mkdir(parents=True, exist_ok=True)
            args.output_md.write_text(md + "\n", encoding="utf-8")
        trackers = parse_trackers(args.tracker)
        if trackers:
            log_scalars_once(
                trackers=trackers,
                metrics=_calibration_tracking_scalars(summary),
                project=args.tracker_project,
                run_name=args.tracker_run_name or f"calibrate-{args.split}",
                step=args.tracker_step,
                config={"mode": "calibrate", "split": args.split, "runs": args.runs},
                tracker_dir=args.tracker_dir,
                wandb_mode=args.wandb_mode,
                wandb_entity=args.wandb_entity,
                mlflow_tracking_uri=args.mlflow_tracking_uri,
                trackio_space=args.trackio_space,
                trackio_bucket=args.trackio_bucket,
            )
        return 0 if summary["passed"] else 1

    report = await run_job_evaluation(
        env_url=args.env_url,
        split=args.split,
        data_dir=args.data_dir,
        max_queries=args.max_queries,
        trajectories=args.trajectories,
        concurrency=args.concurrency or 4,
        api_token=api_token,
        model=args.model or None,
        base_url=args.base_url or None,
        api_key=args.api_key or None,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
        scripted=args.scripted,
    )
    md = _format_eval_markdown(report)
    print(md)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md + "\n", encoding="utf-8")
    trackers = parse_trackers(args.tracker)
    if trackers:
        log_scalars_once(
            trackers=trackers,
            metrics=_eval_tracking_scalars(report),
            project=args.tracker_project,
            run_name=args.tracker_run_name
            or f"eval-{args.split}-{args.model or 'scripted'}",
            step=args.tracker_step,
            config={
                "mode": "eval_job",
                "split": args.split,
                "model": args.model or "scripted",
                "trajectories": args.trajectories,
            },
            tracker_dir=args.tracker_dir,
            wandb_mode=args.wandb_mode,
            wandb_entity=args.wandb_entity,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
            trackio_space=args.trackio_space,
            trackio_bucket=args.trackio_bucket,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
