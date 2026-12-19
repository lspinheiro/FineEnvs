"""Baseline-anchored, effort-conditioned GRPO reward post-processor for Miles."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

PASSIVE_BAILOUT_CAP = -0.10


def _fallback_reward_group_segments(samples: Sequence[Any]) -> list[list[int]]:
    by_prompt: dict[int, list[int]] = {}
    for row, sample in enumerate(samples):
        by_prompt.setdefault(int(sample.group_index), []).append(row)
    return list(by_prompt.values())


def _fallback_rollout_segments(
    samples: Sequence[Any], rows: Sequence[int]
) -> list[list[int]]:
    by_rollout: dict[Any, list[int]] = {}
    for row in rows:
        sample = samples[row]
        key = (
            sample.rollout_id
            if getattr(sample, "rollout_id", None) is not None
            else getattr(sample, "index", None)
        )
        by_rollout.setdefault(key if key is not None else ("row", row), []).append(row)
    return list(by_rollout.values())


def _group_and_rollout_helpers():
    try:
        from miles.rollout.reward_shaping import (
            reward_group_segments,
            rollout_segments,
        )

        return reward_group_segments, rollout_segments
    except ImportError:
        return (
            lambda _args, samples: _fallback_reward_group_segments(samples),
            _fallback_rollout_segments,
        )


def extract_sample_reward(fn_args: Any, sample: Any) -> float:
    """Extract scalar float reward from a Miles Sample or offline test stub."""
    if hasattr(sample, "get_reward_value"):
        val = sample.get_reward_value(fn_args)
    else:
        val = getattr(sample, "reward", None)
        if val is None:
            meta = getattr(sample, "metadata", None)
            if isinstance(meta, dict):
                val = meta.get("reward")
    if isinstance(val, dict):
        val = val.get("reward", 0.0)
    return 0.0 if val is None else float(val)


def extract_timed_candidates_used(sample: Any) -> int:
    """Read timed_candidates_used recorded by qorl_agent_function.run."""
    meta = getattr(sample, "metadata", None)
    if not isinstance(meta, dict):
        return 0
    agent_metrics = meta.get("agent_metrics")
    if isinstance(agent_metrics, dict) and "timed_candidates_used" in agent_metrics:
        return int(agent_metrics["timed_candidates_used"] or 0)
    if "timed_candidates_used" in meta:
        return int(meta["timed_candidates_used"] or 0)
    return 0


def post_process_rewards(
    fn_args: Any, samples: list[Any]
) -> tuple[list[float], list[float]]:
    """Compute unscaled baseline-anchored GRPO advantages per prompt group.

    Contract for Miles `--custom-reward-post-process-path anchored_grpo.post_process_rewards`:
    - Asserts every sample carries `group_index is not None`.
    - Groups samples via `reward_group_segments` and `rollout_segments`.
    - When `max(r) > 0`: `adv_i = r_i - max(0.0, mean(r))` (unscaled, no std division).
    - When `max(r) <= 0`: `adv_i = min(r_i, -0.10)` if `timed_candidates_used == 0`
      (passive bail-out), else `adv_i = r_i` (`0.0` for search-verified `keep_default`,
      negative for regressions/truncations).
    """
    if not samples:
        return [], []

    assert all(getattr(s, "group_index", None) is not None for s in samples), (
        "anchored_grpo.post_process_rewards requires group_index is not None on every sample"
    )

    reward_group_segments_fn, rollout_segments_fn = _group_and_rollout_helpers()
    raw_rewards = [extract_sample_reward(fn_args, s) for s in samples]
    advantages = [0.0] * len(samples)

    for rows in reward_group_segments_fn(fn_args, samples):
        segments = rollout_segments_fn(samples, rows)
        rollout_entries: list[tuple[list[int], float, int]] = []
        for siblings in segments:
            r_val = raw_rewards[siblings[0]]
            if any(abs(raw_rewards[row] - r_val) > 1e-9 for row in siblings[1:]):
                raise ValueError(
                    "All sibling segments belonging to one rollout must share one reward"
                )
            timed_used = max(
                extract_timed_candidates_used(samples[row]) for row in siblings
            )
            rollout_entries.append((list(siblings), r_val, timed_used))

        group_rewards = [r_val for _, r_val, _ in rollout_entries]
        if max(group_rewards) > 0.0:
            anchor = max(0.0, sum(group_rewards) / len(group_rewards))
            for siblings, r_val, _ in rollout_entries:
                adv = r_val - anchor
                for row in siblings:
                    advantages[row] = adv
        else:
            for siblings, r_val, timed_used in rollout_entries:
                adv = min(r_val, PASSIVE_BAILOUT_CAP) if timed_used == 0 else r_val
                for row in siblings:
                    advantages[row] = adv

    return raw_rewards, advantages
