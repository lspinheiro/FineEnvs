#!/usr/bin/env python3
"""Generate verified teacher SFT trajectories on CEB splits via OpenEnv client.py."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import random
import re
import statistics
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

_QORL_ROOT = str(Path(__file__).resolve().parents[1] / "envs" / "qorl")
_OPENENV_ROOT = str(Path(__file__).resolve().parents[1] / "envs" / "qorl" / "openenv")
for _p in (_QORL_ROOT, _OPENENV_ROOT):
    if _p not in sys.path:
        sys.path.append(_p)

from core import (  # noqa: E402
    DEFAULT_MAX_TURNS,
    HydratedManifest,
    load_benchmark_split,
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MIN_WIN_SPEEDUP = 1.05
MIN_KEEP_DEFAULT_CANDIDATES = 2
TARGET_TRAIN_EXAMPLES = 280
TARGET_VAL_EXAMPLES = 20
TARGET_KEEP_DEFAULT_MIN = 0.15
TARGET_KEEP_DEFAULT_MAX = 0.20
PILOT_QUERY_COUNT = 20
PILOT_MIN_WIN_YIELD = 0.25

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _normalize_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Normalize tool call arguments to a Python dict (`{}` for zero-arg calls)."""
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, dict):
        return copy.deepcopy(raw_args)
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def extract_reasoning_and_clean_content(message: dict[str, Any]) -> dict[str, Any]:
    """Store teacher reasoning in `reasoning_content`, strip `<think>` from `content`, and dict-normalize tool args."""
    msg = copy.deepcopy(message)
    role = msg.get("role")
    if role != "assistant":
        return msg

    raw_content = msg.get("content")
    content_text = raw_content if isinstance(raw_content, str) else ""

    # Pull provider-supplied reasoning (`reasoning_content` or `reasoning`)
    existing_reasoning = ""
    if isinstance(msg.get("reasoning_content"), str):
        existing_reasoning = msg["reasoning_content"]
    elif isinstance(msg.get("reasoning"), str):
        existing_reasoning = msg["reasoning"]
    msg.pop("reasoning", None)

    extracted_blocks: list[str] = []

    def _capture(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            extracted_blocks.append(inner)
        return ""

    cleaned_content = _THINK_BLOCK_RE.sub(_capture, content_text).strip()
    # Guard against unclosed stray <think> / </think> tags
    cleaned_content = (
        cleaned_content.replace("<think>", "").replace("</think>", "").strip()
    )

    reasoning_parts: list[str] = []
    if existing_reasoning.strip():
        reasoning_parts.append(existing_reasoning.strip())
    for block in extracted_blocks:
        if block and block not in reasoning_parts:
            reasoning_parts.append(block)

    msg["reasoning_content"] = "\n\n".join(reasoning_parts)
    msg["content"] = cleaned_content

    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        normalized_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = str(fn.get("name") or "")
            args_dict = _normalize_tool_arguments(fn.get("arguments"))
            normalized_calls.append(
                {
                    "id": str(tc.get("id") or f"call_{idx + 1}"),
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args_dict,
                    },
                }
            )
        msg["tool_calls"] = normalized_calls

    return msg


def normalize_trajectory_messages(
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize an entire conversation into model-agnostic SFT message dicts."""
    return [extract_reasoning_and_clean_content(m) for m in messages]


def _turn_to_dict(turn: Any) -> dict[str, Any]:
    if isinstance(turn, dict):
        return turn
    return {
        "turn": getattr(turn, "turn", 0),
        "tool_name": getattr(turn, "tool_name", ""),
        "arguments": getattr(turn, "arguments", {}),
        "payload": getattr(turn, "payload", None),
        "hint_status": getattr(turn, "hint_status", None),
        "eval_status": getattr(turn, "eval_status", None),
        "speedup": getattr(turn, "speedup", None),
        "reward": getattr(turn, "reward", None),
        "done": getattr(turn, "done", False),
        "error": getattr(turn, "error", None),
    }


def classify_trajectory(
    episode: Any,
    *,
    min_win_speedup: float = MIN_WIN_SPEEDUP,
    min_keep_default_candidates: int = MIN_KEEP_DEFAULT_CANDIDATES,
) -> tuple[str, dict[str, Any]]:
    """Classify a completed episode as `'win'`, `'keep_default'`, or `'reject'`."""
    if isinstance(episode, dict):
        infra_error = episode.get("infra_error")
        done = bool(episode.get("done", False))
        reward = episode.get("reward")
        turns_raw = episode.get("turns") or []
        messages = episode.get("messages") or []
    else:
        infra_error = getattr(episode, "infra_error", None)
        done = bool(getattr(episode, "done", False))
        reward = getattr(episode, "reward", None)
        turns_raw = getattr(episode, "turns", None) or []
        messages = getattr(episode, "messages", None) or []

    turns = [_turn_to_dict(t) for t in turns_raw]

    if infra_error:
        return "reject", {"reason": f"infra_error:{infra_error}"}
    if not done or reward is None:
        return "reject", {"reason": "incomplete_episode"}
    if not turns or not messages:
        return "reject", {"reason": "empty_turns_or_messages"}

    candidates_by_id: dict[str, dict[str, Any]] = {}
    valid_candidates_tested = 0
    measured_speedups: list[float] = []

    for t in turns:
        if t.get("tool_name") != "evaluate_candidate":
            continue
        payload = t.get("payload") if isinstance(t.get("payload"), dict) else {}
        hint_status = t.get("hint_status") or payload.get("hint_status")
        eval_status = t.get("eval_status") or payload.get("eval_status")
        cand_id = str(payload.get("candidate_id") or "")
        speedup = t.get("speedup")
        if speedup is None:
            speedup = payload.get("speedup")

        if hint_status == "APPLIED_ALL" and eval_status in {
            "MEASURED",
            "DEFAULT_EQUIVALENT",
            "TIMED_OUT",
        }:
            valid_candidates_tested += 1

        if cand_id:
            candidates_by_id[cand_id] = {
                "hint_status": hint_status,
                "eval_status": eval_status,
                "speedup": float(speedup) if speedup is not None else None,
            }

        if (
            hint_status == "APPLIED_ALL"
            and eval_status == "MEASURED"
            and speedup is not None
        ):
            measured_speedups.append(float(speedup))

    terminal = turns[-1]
    terminal_tool = terminal.get("tool_name")
    terminal_payload = (
        terminal.get("payload") if isinstance(terminal.get("payload"), dict) else {}
    )
    terminal_ok = terminal_payload.get("ok", True) is not False

    if not terminal.get("done") or not terminal_ok:
        return "reject", {"reason": "non_terminal_or_failed_final_turn"}

    max_speedup = max(measured_speedups) if measured_speedups else None

    if terminal_tool == "finish":
        selected_id = str(
            terminal_payload.get("selected_candidate_id")
            or (terminal.get("arguments") or {}).get("candidate_id")
            or ""
        )
        cand = candidates_by_id.get(selected_id)
        if cand is None:
            return "reject", {"reason": "unknown_selected_candidate"}
        if cand["hint_status"] != "APPLIED_ALL":
            return "reject", {"reason": f"hint_status:{cand['hint_status']}"}
        if cand["eval_status"] != "MEASURED" or cand["speedup"] is None:
            return "reject", {"reason": f"eval_status:{cand['eval_status']}"}
        if cand["speedup"] <= min_win_speedup or float(reward) <= 0.0:
            return "reject", {
                "reason": f"speedup_below_threshold:{cand['speedup']:.3f}"
            }
        return "win", {
            "selected_candidate_id": selected_id,
            "speedup": cand["speedup"],
            "valid_candidates_tested": valid_candidates_tested,
            "reward": float(reward),
        }

    if terminal_tool == "keep_default":
        if valid_candidates_tested < min_keep_default_candidates:
            return "reject", {
                "reason": (
                    f"insufficient_candidates_for_keep_default:{valid_candidates_tested}<{min_keep_default_candidates}"
                )
            }
        if max_speedup is not None and max_speedup > min_win_speedup:
            return "reject", {"reason": f"missed_faster_candidate:{max_speedup:.3f}"}
        if abs(float(reward)) > 1e-9:
            return "reject", {"reason": f"unexpected_keep_default_reward:{reward}"}
        return "keep_default", {
            "selected_candidate_id": None,
            "speedup": 1.0,
            "valid_candidates_tested": valid_candidates_tested,
            "reward": 0.0,
        }

    return "reject", {"reason": f"unexpected_terminal_tool:{terminal_tool}"}


def balance_sft_dataset(
    records: Sequence[dict[str, Any]],
    *,
    target_keep_default_min: float = TARGET_KEEP_DEFAULT_MIN,
    target_keep_default_max: float = TARGET_KEEP_DEFAULT_MAX,
    seed: int = 42,
    strict: bool = False,
) -> list[dict[str, Any]]:
    """Balance verified wins (80-85%) and keep_default (15-20%) trajectories deterministically."""
    wins = [r for r in records if r.get("category") == "win"]
    keeps = [r for r in records if r.get("category") == "keep_default"]
    if not wins and not keeps:
        return []

    rng = random.Random(seed)
    wins_shuffled = list(wins)
    keeps_shuffled = list(keeps)
    rng.shuffle(wins_shuffled)
    rng.shuffle(keeps_shuffled)

    target_mid = 0.5 * (target_keep_default_min + target_keep_default_max)

    if wins_shuffled and keeps_shuffled:
        total = len(wins_shuffled) + len(keeps_shuffled)
        keep_frac = len(keeps_shuffled) / total
        if keep_frac > target_keep_default_max:
            # Cap keep_default so its share lands near midpoint (17.5%)
            max_keeps = max(
                1, round(len(wins_shuffled) * target_mid / (1.0 - target_mid))
            )
            keeps_shuffled = keeps_shuffled[:max_keeps]
        elif strict and keep_frac < target_keep_default_min:
            # Optionally cap wins so keep_default reaches target_keep_default_min
            max_wins = max(
                1,
                round(
                    len(keeps_shuffled)
                    * (1.0 - target_keep_default_min)
                    / target_keep_default_min
                ),
            )
            wins_shuffled = wins_shuffled[:max_wins]

    combined = [*wins_shuffled, *keeps_shuffled]
    combined.sort(
        key=lambda r: (str(r.get("query_id") or ""), str(r.get("category") or ""))
    )
    return combined


def compute_dataset_stats(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute counts, class ratios, and speedup statistics for a trajectory dataset."""
    total = len(records)
    wins = [r for r in records if r.get("category") == "win"]
    keeps = [r for r in records if r.get("category") == "keep_default"]
    win_speedups = [float(r["speedup"]) for r in wins if r.get("speedup") is not None]
    return {
        "total": total,
        "wins": len(wins),
        "keep_default": len(keeps),
        "win_fraction": (len(wins) / total) if total else 0.0,
        "keep_default_fraction": (len(keeps) / total) if total else 0.0,
        "median_win_speedup": statistics.median(win_speedups) if win_speedups else None,
    }


def build_sft_record(
    *,
    episode: Any,
    category: str,
    info: dict[str, Any],
    teacher_model: str,
    tools: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build one model-agnostic SFT JSONL record from a verified EpisodeResult."""
    messages = normalize_trajectory_messages(getattr(episode, "messages", []))
    return {
        "query_id": getattr(episode, "query_id", ""),
        "split": getattr(episode, "split", ""),
        "category": category,
        "teacher_model": teacher_model,
        "reward": info["reward"],
        "speedup": info["speedup"],
        "selected_candidate_id": info["selected_candidate_id"],
        "valid_candidates_tested": info["valid_candidates_tested"],
        "tools": list(tools),
        "messages": messages,
    }


def render_dataset_card(
    *,
    repo_id: str,
    teacher_model: str,
    train_stats: dict[str, Any],
    val_stats: dict[str, Any],
) -> str:
    """Render a Hugging Face Dataset Card with explicit IMDb non-commercial attribution."""
    return (
        "---\n"
        "license: other\n"
        "license_name: imdb-non-commercial-research\n"
        "task_categories:\n"
        "  - text-generation\n"
        "tags:\n"
        "  - sql-optimization\n"
        "  - postgresql\n"
        "  - openenv\n"
        "  - qorl\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        "Verified multi-turn PostgreSQL 16 query-plan optimization (QORL) trajectories "
        f"generated by `{teacher_model}` over CEB (Cardinality Estimation Benchmark) queries.\n\n"
        "## Dataset Summary\n\n"
        f"- **Train split:** {train_stats['total']} trajectories "
        f"({train_stats['wins']} wins [{train_stats['win_fraction']:.1%}], "
        f"{train_stats['keep_default']} `keep_default` [{train_stats['keep_default_fraction']:.1%}])\n"
        f"- **Val split:** {val_stats['total']} trajectories "
        f"({val_stats['wins']} wins [{val_stats['win_fraction']:.1%}], "
        f"{val_stats['keep_default']} `keep_default` [{val_stats['keep_default_fraction']:.1%}])\n"
        "- **Format:** Model-agnostic OpenAI-style `messages` + `tools` JSONL with teacher "
        "reasoning stored in `message['reasoning_content']` (stripped from `content`) and "
        "dict-normalized tool-call arguments.\n\n"
        "## Data Attribution & License\n\n"
        "Trajectories contain table statistics (`pg_stats.most_common_vals` and histograms) "
        "derived from the May 2013 IMDb dataset distributed with the Join Order Benchmark (JOB) "
        "and Cardinality Estimation Benchmark (CEB). IMDb data is provided strictly for "
        "**non-commercial academic and research use**; users must comply with IMDb's non-commercial "
        "terms of use.\n"
    )


def _write_jsonl_atomic(records: Sequence[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


async def _fetch_openai_tools(
    env_url: str, *, api_token: str | None
) -> list[dict[str, Any]]:
    from client import mcp_tools_to_openai
    from openenv.core.mcp_client import MCPToolClient

    headers = {"Authorization": f"Bearer {api_token}"} if api_token else None
    async with MCPToolClient(base_url=env_url, headers=headers) as env:
        return mcp_tools_to_openai(await env.list_tools())


def _load_split_checkpoint(
    checkpoint_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, int], set[str]]:
    """Load previously completed episodes from an incremental JSONL checkpoint."""
    accepted: list[dict[str, Any]] = []
    reject_reasons: dict[str, int] = {}
    completed_ids: set[str] = set()
    if not checkpoint_path.exists():
        return accepted, reject_reasons, completed_ids

    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        qid = str(entry.get("query_id") or "")
        status = str(entry.get("status") or "")
        if not qid:
            continue
        if status == "accepted" and isinstance(entry.get("record"), dict):
            if qid not in completed_ids:
                accepted.append(entry["record"])
                completed_ids.add(qid)
        elif status == "rejected":
            reason = str(entry.get("reason") or "rejected")
            # Do not permanently skip transient rate-limit / infra failures on resume.
            if not reason.startswith("infra_error:") and qid not in completed_ids:
                reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
                completed_ids.add(qid)
    return accepted, reject_reasons, completed_ids


def _template_key(query_id: str) -> str:
    return query_id.split("_", 1)[0] if "_" in query_id else query_id


def _stratified_interleave_ids(
    pending_ids: Sequence[str],
    existing_accepted: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
) -> list[str]:
    """Order pending query IDs round-robin across templates, balancing existing accepted counts."""
    buckets: dict[str, list[str]] = {}
    for qid in pending_ids:
        buckets.setdefault(_template_key(qid), []).append(qid)
    rng = random.Random(seed)
    for tmpl in sorted(buckets):
        rng.shuffle(buckets[tmpl])

    counts: dict[str, int] = {tmpl: 0 for tmpl in buckets}
    for rec in existing_accepted:
        tmpl = _template_key(str(rec.get("query_id") or ""))
        if tmpl in counts:
            counts[tmpl] += 1

    ordered: list[str] = []
    active_templates = sorted(buckets.keys())
    while active_templates:
        # Pick the template with fewest scheduled/accepted items so early-stopping stays uniform.
        active_templates.sort(key=lambda t: (counts[t], t))
        chosen = active_templates[0]
        ordered.append(buckets[chosen].pop())
        counts[chosen] += 1
        if not buckets[chosen]:
            active_templates.pop(0)
    return ordered


def _append_checkpoint_entry(checkpoint_path: Path, entry: dict[str, Any]) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()


async def _generate_split(
    *,
    split: str,
    query_ids: Sequence[str],
    env_url: str,
    api_token: str | None,
    llm_client: AsyncOpenAI,
    teacher_model: str,
    tools: Sequence[dict[str, Any]],
    concurrency: int,
    temperature: float,
    max_turns: int,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    target_accepted: int | None = None,
    strict_balance: bool = False,
    seed: int = 42,
    max_rate_limit_retries: int = 8,
    max_rollout_time_s: float = 1800.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from client import run_llm_episode

    accepted: list[dict[str, Any]] = []
    reject_reasons: dict[str, int] = {}
    completed_ids: set[str] = set()

    if checkpoint_path is not None:
        if resume and checkpoint_path.exists():
            accepted, reject_reasons, completed_ids = _load_split_checkpoint(
                checkpoint_path
            )
            if completed_ids:
                cur_stats = compute_dataset_stats(accepted)
                print(
                    f"[sft-{split}] Resuming from {checkpoint_path.name}: "
                    f"done={len(completed_ids)} wins={cur_stats['wins']} "
                    f"keep_default={cur_stats['keep_default']} "
                    f"rejects={sum(reject_reasons.values())}",
                    flush=True,
                )
        elif not resume and checkpoint_path.exists():
            checkpoint_path.unlink(missing_ok=True)

    pending_ids = _stratified_interleave_ids(
        [qid for qid in query_ids if qid not in completed_ids],
        accepted,
        seed=seed,
    )
    work_q: asyncio.Queue[str] = asyncio.Queue()
    for qid in pending_ids:
        work_q.put_nowait(qid)

    done_count = len(completed_ids)
    total_candidates = len(query_ids)
    stop_event = asyncio.Event()
    state_lock = asyncio.Lock()

    def _target_reached() -> bool:
        if target_accepted is None or target_accepted <= 0:
            return False
        balanced = balance_sft_dataset(accepted, seed=42, strict=strict_balance)
        return len(balanced) >= target_accepted

    if _target_reached():
        stop_event.set()

    async def _worker() -> None:
        nonlocal done_count
        while not stop_event.is_set():
            try:
                qid = work_q.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                ep = await run_llm_episode(
                    env_url=env_url,
                    llm_client=llm_client,
                    model=teacher_model,
                    query_id=qid,
                    split=split,
                    run_id=f"sft-{split}",
                    api_token=api_token,
                    temperature=temperature,
                    max_turns=max_turns,
                    max_rollout_time_s=max_rollout_time_s,
                    max_rate_limit_retries=max_rate_limit_retries,
                )
                cat, info = classify_trajectory(ep)
                async with state_lock:
                    done_count += 1
                    if cat in {"win", "keep_default"}:
                        record = build_sft_record(
                            episode=ep,
                            category=cat,
                            info=info,
                            teacher_model=teacher_model,
                            tools=tools,
                        )
                        accepted.append(record)
                        if checkpoint_path is not None:
                            _append_checkpoint_entry(
                                checkpoint_path,
                                {
                                    "query_id": qid,
                                    "status": "accepted",
                                    "record": record,
                                },
                            )
                        outcome_desc = (
                            f"{cat} {info['speedup']:.2f}x"
                            if cat == "win"
                            else "keep_default"
                        )
                    else:
                        reason = str(info.get("reason") or "rejected")
                        reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
                        if checkpoint_path is not None and not reason.startswith(
                            "infra_error:"
                        ):
                            _append_checkpoint_entry(
                                checkpoint_path,
                                {
                                    "query_id": qid,
                                    "status": "rejected",
                                    "reason": reason,
                                },
                            )
                        outcome_desc = f"reject({reason[:60]})"

                    wins_now = sum(1 for r in accepted if r["category"] == "win")
                    kd_now = sum(1 for r in accepted if r["category"] == "keep_default")
                    target_str = f"/{target_accepted}" if target_accepted else ""
                    print(
                        f"[sft-{split}] accepted={len(accepted)}{target_str} "
                        f"(wins={wins_now}, keep_default={kd_now}, "
                        f"done={done_count}/{total_candidates}) "
                        f"last={qid}:{outcome_desc}",
                        flush=True,
                    )
                    if _target_reached():
                        stop_event.set()
            finally:
                work_q.task_done()

    worker_count = min(max(1, concurrency), max(1, len(pending_ids)))
    if not stop_event.is_set() and pending_ids:
        await asyncio.gather(*(_worker() for _ in range(worker_count)))
    return accepted, reject_reasons


def _push_dataset_to_hub(
    *,
    repo_id: str,
    output_dir: Path,
    teacher_model: str,
    train_stats: dict[str, Any],
    val_stats: dict[str, Any],
) -> None:
    from huggingface_hub import HfApi

    readme_path = output_dir / "README.md"
    readme_path.write_text(
        render_dataset_card(
            repo_id=repo_id,
            teacher_model=teacher_model,
            train_stats=train_stats,
            val_stats=val_stats,
        ),
        encoding="utf-8",
    )
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
    for filename in ("train.jsonl", "val.jsonl", "README.md"):
        local = output_dir / filename
        if local.exists():
            api.upload_file(
                path_or_fileobj=str(local),
                path_in_repo=filename,
                repo_id=repo_id,
                repo_type="dataset",
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate verified open-weights teacher SFT trajectories on CEB splits."
    )
    parser.add_argument(
        "--env-url",
        default=os.getenv("OPENENV_ENV_URL", "http://127.0.0.1:8003"),
        help="QORL OpenEnv server URL.",
    )
    parser.add_argument(
        "--api-token",
        default=os.getenv("QORL_API_TOKEN", ""),
        help="Optional QORL_API_TOKEN bearer secret.",
    )
    parser.add_argument(
        "--teacher-base-url",
        default=os.getenv("TEACHER_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="OpenAI-compatible base URL serving the open-weights teacher model.",
    )
    parser.add_argument(
        "--teacher-api-key",
        default=os.getenv("TEACHER_API_KEY", "EMPTY"),
        help="API key for the teacher endpoint.",
    )
    parser.add_argument(
        "--teacher-model",
        default=os.getenv("TEACHER_MODEL", ""),
        required=False,
        help="Teacher model identifier (e.g. DeepSeek-V3 / Qwen3-235B / Kimi-K2).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing benchmark splits and optional .hydrated_manifest.json.",
    )
    parser.add_argument(
        "--train-split",
        choices=("small", "ceb_train"),
        default="ceb_train",
        help="Split for training trajectories (default: ceb_train).",
    )
    parser.add_argument(
        "--val-split",
        choices=("small", "ceb_val"),
        default="ceb_val",
        help="Split for validation trajectories (default: ceb_val).",
    )
    parser.add_argument(
        "--max-train-queries",
        type=int,
        default=None,
        help="Optional cap on train queries sampled.",
    )
    parser.add_argument(
        "--max-val-queries",
        type=int,
        default=60,
        help="Optional cap on validation queries sampled (default: 60).",
    )
    parser.add_argument(
        "--target-train",
        type=int,
        default=TARGET_TRAIN_EXAMPLES,
        help=f"Minimum verified train trajectories target (default: {TARGET_TRAIN_EXAMPLES}).",
    )
    parser.add_argument(
        "--target-val",
        type=int,
        default=TARGET_VAL_EXAMPLES,
        help=f"Minimum verified val trajectories target (default: {TARGET_VAL_EXAMPLES}).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Max concurrent teacher episodes (default: 4).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Teacher sampling temperature (default: 0.7).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help=f"Max tool turns per episode (default: {DEFAULT_MAX_TURNS}).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for slicing and balancing."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for train.jsonl, val.jsonl, and summary.json.",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run a 20-query pilot gate and check >= 25% verified speedup yield.",
    )
    parser.add_argument(
        "--strict-balance",
        action="store_true",
        help="Cap excess wins if keep_default fraction falls below 15%.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from incremental .<split>_progress.jsonl checkpoints in --output-dir.",
    )
    parser.add_argument(
        "--max-rate-limit-retries",
        type=int,
        default=8,
        help="Max per-turn Retry-After retries on HTTP 429 / transient 5xx (default: 8).",
    )
    parser.add_argument(
        "--max-rollout-time-s",
        type=float,
        default=1800.0,
        help="Per-episode wall-clock cap in seconds (default: 1800).",
    )
    parser.add_argument(
        "--push-to-hub",
        default=None,
        help="Optional Hugging Face dataset repo ID to upload train.jsonl, val.jsonl, and README.md.",
    )
    return parser.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> int:
    if not args.teacher_model:
        raise SystemExit("ERROR: --teacher-model (or TEACHER_MODEL) is required.")

    data_dir = args.data_dir.resolve()
    excluded: set[str] = set()
    manifest_path = data_dir / ".hydrated_manifest.json"
    if args.train_split != "small" and manifest_path.exists():
        manifest = HydratedManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        excluded = set(manifest.excluded_queries.keys())

    tools = await _fetch_openai_tools(args.env_url, api_token=args.api_token or None)
    llm_client = AsyncOpenAI(
        base_url=args.teacher_base_url,
        api_key=args.teacher_api_key,
        max_retries=0,
    )
    output_dir = args.output_dir.resolve()

    if args.pilot:
        pilot_queries = load_benchmark_split(
            args.train_split,
            data_dir=data_dir,
            max_queries=PILOT_QUERY_COUNT,
            seed=args.seed,
            excluded_queries=excluded,
        )
        accepted, rejects = await _generate_split(
            split=args.train_split,
            query_ids=[q.query_id for q in pilot_queries],
            env_url=args.env_url,
            api_token=args.api_token or None,
            llm_client=llm_client,
            teacher_model=args.teacher_model,
            tools=tools,
            concurrency=args.concurrency,
            temperature=args.temperature,
            max_turns=args.max_turns,
            checkpoint_path=output_dir / ".pilot_progress.jsonl",
            resume=args.resume,
            seed=args.seed,
            max_rate_limit_retries=args.max_rate_limit_retries,
            max_rollout_time_s=args.max_rollout_time_s,
        )
        stats = compute_dataset_stats(accepted)
        win_yield = stats["wins"] / max(1, len(pilot_queries))
        _write_jsonl_atomic(accepted, output_dir / "pilot.jsonl")
        print(
            f"[pilot] queries={len(pilot_queries)} wins={stats['wins']} "
            f"keep_default={stats['keep_default']} win_yield={win_yield:.1%} "
            f"(gate >= {PILOT_MIN_WIN_YIELD:.0%}) rejects={rejects}"
        )
        return 0 if win_yield >= PILOT_MIN_WIN_YIELD else 1

    train_queries = load_benchmark_split(
        args.train_split,
        data_dir=data_dir,
        max_queries=args.max_train_queries,
        seed=args.seed,
        excluded_queries=excluded,
    )
    val_queries = load_benchmark_split(
        args.val_split,
        data_dir=data_dir,
        max_queries=args.max_val_queries,
        seed=args.seed,
        excluded_queries=excluded,
    )

    raw_train, train_rejects = await _generate_split(
        split=args.train_split,
        query_ids=[q.query_id for q in train_queries],
        env_url=args.env_url,
        api_token=args.api_token or None,
        llm_client=llm_client,
        teacher_model=args.teacher_model,
        tools=tools,
        concurrency=args.concurrency,
        temperature=args.temperature,
        max_turns=args.max_turns,
        checkpoint_path=output_dir / ".train_progress.jsonl",
        resume=args.resume,
        target_accepted=args.target_train,
        strict_balance=args.strict_balance,
        seed=args.seed,
        max_rate_limit_retries=args.max_rate_limit_retries,
        max_rollout_time_s=args.max_rollout_time_s,
    )
    raw_val, val_rejects = await _generate_split(
        split=args.val_split,
        query_ids=[q.query_id for q in val_queries],
        env_url=args.env_url,
        api_token=args.api_token or None,
        llm_client=llm_client,
        teacher_model=args.teacher_model,
        tools=tools,
        concurrency=args.concurrency,
        temperature=args.temperature,
        max_turns=args.max_turns,
        checkpoint_path=output_dir / ".val_progress.jsonl",
        resume=args.resume,
        target_accepted=args.target_val,
        strict_balance=args.strict_balance,
        seed=args.seed,
        max_rate_limit_retries=args.max_rate_limit_retries,
        max_rollout_time_s=args.max_rollout_time_s,
    )

    train_records = balance_sft_dataset(
        raw_train, seed=args.seed, strict=args.strict_balance
    )
    val_records = balance_sft_dataset(
        raw_val, seed=args.seed, strict=args.strict_balance
    )

    _write_jsonl_atomic(train_records, output_dir / "train.jsonl")
    _write_jsonl_atomic(val_records, output_dir / "val.jsonl")

    train_stats = compute_dataset_stats(train_records)
    val_stats = compute_dataset_stats(val_records)
    summary = {
        "teacher_model": args.teacher_model,
        "train": train_stats,
        "val": val_stats,
        "train_rejects": train_rejects,
        "val_rejects": val_rejects,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))

    if args.push_to_hub:
        _push_dataset_to_hub(
            repo_id=args.push_to_hub,
            output_dir=output_dir,
            teacher_model=args.teacher_model,
            train_stats=train_stats,
            val_stats=val_stats,
        )
        print(f"[hub] Uploaded dataset + IMDb attribution card to {args.push_to_hub}")

    meets_targets = (
        train_stats["total"] >= args.target_train
        and val_stats["total"] >= args.target_val
    )
    if not meets_targets:
        print(
            f"[warn] Trajectory count below target: train={train_stats['total']} "
            f"(target >= {args.target_train}), val={val_stats['total']} "
            f"(target >= {args.target_val})",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
