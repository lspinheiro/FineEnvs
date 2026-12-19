"""Miles custom rollout logger (`qorl/*` telemetry + 3-step inline default drift guard)."""

from __future__ import annotations

import argparse
import logging
import math
import os
import statistics
from typing import Any

from anchored_grpo import (
    extract_sample_reward,
    extract_timed_candidates_used,
    post_process_rewards,
)
from tracking import TrackioRolloutSink

LOGGER = logging.getLogger(__name__)

DRIFT_RATE_THRESHOLD = 0.05
MIN_DRIFT_QUERY_MS = 20.0
DEFAULT_DRIFT_ABORT_STEPS = 3

_DRIFT_STATE: dict[str, int] = {"consecutive_steps": 0}
_TRACKIO_SINK = TrackioRolloutSink()


def reset_drift_state() -> None:
    """Reset module-level consecutive drift counter and optional Trackio sink."""
    _DRIFT_STATE["consecutive_steps"] = 0
    _TRACKIO_SINK.reset()


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (idx - lo) * (ordered[hi] - ordered[lo])


def _get_agent_metrics(sample: Any) -> dict[str, Any]:
    meta = getattr(sample, "metadata", None)
    if not isinstance(meta, dict):
        return {}
    am = meta.get("agent_metrics")
    return am if isinstance(am, dict) else {}


def _dedupe_rollout_representatives(samples: list[Any]) -> list[Any]:
    """Return one representative sample per rollout so multi-segment trajectories are not double-counted."""
    seen: set[Any] = set()
    reps: list[Any] = []
    for idx, sample in enumerate(samples):
        key = (
            getattr(sample, "group_index", None),
            getattr(sample, "rollout_id", None)
            if getattr(sample, "rollout_id", None) is not None
            else getattr(sample, "index", idx),
        )
        if key in seen:
            continue
        seen.add(key)
        reps.append(sample)
    return reps


def _compute_nonzero_adv_group_frac(fn_args: Any, samples: list[Any]) -> float:
    if not samples:
        return 0.0
    if all(getattr(s, "group_index", None) is not None for s in samples):
        _, advantages = post_process_rewards(fn_args, samples)
        groups: dict[int, list[float]] = {}
        for sample, adv in zip(samples, advantages, strict=True):
            groups.setdefault(int(sample.group_index), []).append(adv)
        nonzero = sum(1 for advs in groups.values() if any(abs(a) > 1e-9 for a in advs))
        return nonzero / len(groups) if groups else 0.0

    # Fallback when group_index is absent in synthetic test inputs
    rewards = [extract_sample_reward(fn_args, s) for s in samples]
    timed = [extract_timed_candidates_used(s) for s in samples]
    has_signal = any(r != 0.0 or t == 0 for r, t in zip(rewards, timed, strict=True))
    return 1.0 if has_signal else 0.0


def _resolve_drift_abort_steps(fn_args: Any) -> int:
    if fn_args is not None and getattr(fn_args, "drift_abort_steps", None) is not None:
        return int(fn_args.drift_abort_steps)
    return int(os.getenv("QORL_DRIFT_ABORT_STEPS", str(DEFAULT_DRIFT_ABORT_STEPS)))


def log_rollout(
    rollout_id: Any,
    fn_args: Any,
    samples: list[Any],
    rollout_extra_metrics: dict[str, Any] | None,
    rollout_time: float,
) -> bool:
    """Compute `qorl/*` metrics, enforce 3-step drift guard, mutate dict in place, and return False."""
    del rollout_time

    if rollout_extra_metrics is None:
        return False

    reps = _dedupe_rollout_representatives(samples)
    total_episodes = len(reps)

    hint_applied_total = 0
    hint_ignored_total = 0
    default_equiv_total = 0
    timeout_total = 0
    keep_default_episodes = 0
    tie_band_episodes = 0
    speedups: list[float] = []
    drift_ratios: list[float] = []
    drift_gt5_count = 0
    drift_eligible = 0

    for sample in reps:
        am = _get_agent_metrics(sample)
        hint_applied_total += int(am.get("hint_applied_count") or 0)
        hint_ignored_total += int(am.get("hint_ignored_count") or 0)
        default_equiv_total += int(am.get("default_equiv_count") or 0)
        timeout_total += int(am.get("timeout_count") or 0)
        if am.get("keep_default"):
            keep_default_episodes += 1
        if am.get("tie_band_hit"):
            tie_band_episodes += 1
        sp = am.get("selected_speedup")
        if sp is not None:
            speedups.append(float(sp))

        default_ms = am.get("default_median_ms")
        if default_ms is not None and float(default_ms) >= MIN_DRIFT_QUERY_MS:
            drift_eligible += 1
            if am.get("default_disp_ratio") is not None:
                drift_ratios.append(float(am["default_disp_ratio"]))
            if am.get("default_adj_gt5pct"):
                drift_gt5_count += 1

    total_hint_attempts = hint_applied_total + hint_ignored_total
    hint_applied_rate = (
        hint_applied_total / total_hint_attempts if total_hint_attempts > 0 else 0.0
    )
    hint_ignored_rate = (
        hint_ignored_total / total_hint_attempts if total_hint_attempts > 0 else 0.0
    )
    default_equiv_rate = (
        default_equiv_total / total_hint_attempts if total_hint_attempts > 0 else 0.0
    )
    timeout_rate = (
        timeout_total / total_hint_attempts if total_hint_attempts > 0 else 0.0
    )
    keep_default_rate = (
        keep_default_episodes / total_episodes if total_episodes > 0 else 0.0
    )
    tie_band_rate = tie_band_episodes / total_episodes if total_episodes > 0 else 0.0
    median_speedup = statistics.median(speedups) if speedups else 1.0
    p95_speedup = _percentile(speedups, 95.0) if speedups else 1.0
    nonzero_adv_group_frac = _compute_nonzero_adv_group_frac(fn_args, samples)
    default_disp_p95_ratio = _percentile(drift_ratios, 95.0) if drift_ratios else 0.0
    default_adj_gt5pct_rate = (
        drift_gt5_count / drift_eligible if drift_eligible > 0 else 0.0
    )

    qorl_metrics = {
        "qorl/hint_applied_rate": hint_applied_rate,
        "qorl/hint_ignored_rate": hint_ignored_rate,
        "qorl/default_equiv_rate": default_equiv_rate,
        "qorl/keep_default_rate": keep_default_rate,
        "qorl/tie_band_rate": tie_band_rate,
        "qorl/timeout_rate": timeout_rate,
        "qorl/median_speedup": median_speedup,
        "qorl/p95_speedup": p95_speedup,
        "qorl/nonzero_adv_group_frac": nonzero_adv_group_frac,
        "qorl/default_disp_p95_ratio": default_disp_p95_ratio,
        "qorl/default_adj_gt5pct_rate": default_adj_gt5pct_rate,
    }
    rollout_extra_metrics.update(qorl_metrics)
    step_int = rollout_id if isinstance(rollout_id, int) else None
    _TRACKIO_SINK.log(qorl_metrics, step=step_int)

    drift_abort_steps = _resolve_drift_abort_steps(fn_args)
    if drift_eligible > 0 and default_adj_gt5pct_rate > DRIFT_RATE_THRESHOLD:
        _DRIFT_STATE["consecutive_steps"] += 1
        streak = _DRIFT_STATE["consecutive_steps"]
        LOGGER.warning(
            "QORL timing drift detected at rollout_id=%s: "
            "qorl/default_adj_gt5pct_rate=%.4f > %.2f (streak=%d/%d, eligible=%d). "
            "Verify CPU host isolation and re-run eval/evaluate_job.py --calibrate.",
            rollout_id,
            default_adj_gt5pct_rate,
            DRIFT_RATE_THRESHOLD,
            streak,
            drift_abort_steps,
            drift_eligible,
        )
        if drift_abort_steps > 0 and streak >= drift_abort_steps:
            raise RuntimeError(
                f"QORL inline default drift guard triggered at rollout_id={rollout_id}: "
                f"qorl/default_adj_gt5pct_rate={default_adj_gt5pct_rate:.4f} > {DRIFT_RATE_THRESHOLD:.2f} "
                f"for {streak} consecutive step(s) (threshold={drift_abort_steps}). "
                "Aborting RL run; inspect CPU host load/overlayfs page cache and re-run "
                "`eval/evaluate_job.py --calibrate` before resuming."
            )
    else:
        _DRIFT_STATE["consecutive_steps"] = 0

    # Always return False so Miles' built-in rollout/TITO/perf/DP-schedule logging still runs.
    return False


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--drift-abort-steps",
        type=int,
        default=DEFAULT_DRIFT_ABORT_STEPS,
        help=(
            "Consecutive RL steps with qorl/default_adj_gt5pct_rate > 0.05 before aborting "
            "(default: 3; pass 0 for warn-only)."
        ),
    )


log_rollout.add_arguments = _add_arguments  # type: ignore[attr-defined]
