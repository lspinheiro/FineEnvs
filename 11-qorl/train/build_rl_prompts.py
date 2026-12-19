#!/usr/bin/env python3
"""Build RL --prompt-data JSONL for Miles training from CEB/JOB/small splits."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_QORL_ROOT = str(Path(__file__).resolve().parents[1] / "envs" / "qorl")
if _QORL_ROOT not in sys.path:
    sys.path.append(_QORL_ROOT)

from core import (  # noqa: E402
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_TURNS,
    SHARED_SYSTEM_PROMPT,
    BenchmarkQuery,
    HydratedManifest,
    SplitName,
    load_benchmark_split,
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def format_query_user_prompt(
    query: BenchmarkQuery,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> str:
    """Format the initial user message identically to openenv/client.py."""
    return (
        f"Optimize PostgreSQL query `{query.query_id}`.\n\n"
        f"SQL:\n```sql\n{query.sql}\n```\n\n"
        f"Legal table aliases: {', '.join(query.legal_aliases)}\n"
        f"Base relations: {', '.join(query.relations)}\n"
        f"Budgets: max_turns={max_turns}, max_timed_candidates={max_candidates}.\n"
        "Inspect the default plan and table/column statistics, test candidate hints with "
        "`evaluate_candidate`, and finish by calling `finish(candidate_id)` or `keep_default()`."
    )


def build_prompt_record(
    query: BenchmarkQuery,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> dict[str, Any]:
    """Construct one Miles --prompt-data JSONL record for a benchmark query."""
    return {
        "prompt": [
            {"role": "system", "content": SHARED_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": format_query_user_prompt(
                    query, max_turns=max_turns, max_candidates=max_candidates
                ),
            },
        ],
        "metadata": {
            "query_id": query.query_id,
            "split": query.split,
        },
    }


def build_prompt_records(
    queries: Sequence[BenchmarkQuery],
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> list[dict[str, Any]]:
    """Build Miles prompt records for a sequence of BenchmarkQuery items."""
    return [
        build_prompt_record(query, max_turns=max_turns, max_candidates=max_candidates)
        for query in queries
    ]


def write_jsonl_atomic(records: Sequence[dict[str, Any]], output_path: Path) -> None:
    """Atomically write JSONL records to disk."""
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


def load_excluded_queries(
    *, data_dir: Path, manifest_path: Path | None, split: SplitName
) -> set[str]:
    """Read excluded_queries from .hydrated_manifest.json when present."""
    if manifest_path is not None:
        manifest = HydratedManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        return set(manifest.excluded_queries.keys())
    if split != "small":
        default_manifest = data_dir / ".hydrated_manifest.json"
        if default_manifest.exists():
            manifest = HydratedManifest.model_validate_json(
                default_manifest.read_text(encoding="utf-8")
            )
            return set(manifest.excluded_queries.keys())
    return set()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Miles RL --prompt-data JSONL from QORL benchmark splits."
    )
    parser.add_argument(
        "--split",
        choices=("small", "ceb_train", "ceb_val", "job"),
        default="ceb_train",
        help="Benchmark split to export (default: ceb_train).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing benchmark SQL splits and optional .hydrated_manifest.json.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Explicit path to .hydrated_manifest.json for excluded_queries filtering.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Optional deterministic query cap (e.g. 500-2000 for dev RL runs).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed when slicing with --max-queries (default: 42).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help=f"Max tool turns advertised in user prompt (default: {DEFAULT_MAX_TURNS}).",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=DEFAULT_MAX_CANDIDATES,
        help=f"Max timed candidates advertised in user prompt (default: {DEFAULT_MAX_CANDIDATES}).",
    )
    parser.add_argument(
        "--skip-disjoint-check",
        action="store_true",
        help="Skip CEB/JOB sqlglot join-topology disjointness verification.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = args.data_dir.resolve()
    excluded = load_excluded_queries(
        data_dir=data_dir,
        manifest_path=args.manifest.resolve() if args.manifest else None,
        split=args.split,
    )
    queries = load_benchmark_split(
        args.split,
        data_dir=data_dir,
        max_queries=args.max_queries,
        seed=args.seed,
        check_disjoint=not args.skip_disjoint_check,
        excluded_queries=excluded,
    )
    records = build_prompt_records(
        queries,
        max_turns=args.max_turns,
        max_candidates=args.max_candidates,
    )
    write_jsonl_atomic(records, args.output.resolve())
    print(
        f"[prompts] Wrote {len(records)} '{args.split}' RL prompt record(s) to "
        f"{args.output.resolve()} (excluded={len(excluded)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
