"""PostgreSQL 16 + pg_hint_plan compiler, EXPLAIN analyzer, async pool, and timing engine."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import itertools
import json
import logging
import math
import re
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from .benchmarks import extract_referenced_columns, extract_sql_aliases
from .schema import (
    SCHEMA_VERSION,
    BenchmarkQuery,
    ColumnStatsResponse,
    DatasetProfile,
    EvalStatus,
    HintStatus,
    HydratedManifest,
    InspectRelationResponse,
    PlanAction,
    PlanResponse,
)

LOGGER = logging.getLogger(__name__)

MAX_METADATA_BYTES = 4096
MAX_PLAN_NODES = 64
MAX_APP_NAME_BYTES = 63
WARMUP_MIN_RUNS = 2
WARMUP_MAX_RUNS = 5
TIE_BAND = 0.05
SPEEDUP_MIN = 0.1
SPEEDUP_MAX = 10.0

_PREEXISTING_HINT_RE = re.compile(r"/\*\+")
_LEADING_SQL_SKIP_RE = re.compile(
    r"^(?:\s+|--[^\n]*(?:\n|$)|/\*(?!\+).*?\*/)+",
    re.DOTALL,
)
_TOP_LEVEL_SELECT_RE = re.compile(r"^(?:WITH|SELECT)\b", re.IGNORECASE)

_CANONICAL_NODE_KEYS = (
    "Node Type",
    "Join Type",
    "Relation Name",
    "Alias",
    "Index Name",
    "Scan Direction",
    "Strategy",
    "Parallel Aware",
    "Async Capable",
    "Parent Relationship",
    "Subplan Name",
    "CTE Name",
    "Hash Cond",
    "Merge Cond",
    "Index Cond",
    "Recheck Cond",
    "Join Filter",
    "One-Time Filter",
    "Sort Key",
    "Group Key",
)

_NOTICE_SECTION_RE = re.compile(
    r"^\s*(used|not used|duplication|duplicate|error)\s+hints?\s*:\s*(.*)$",
    re.IGNORECASE,
)
_HINT_STATE_DUMP_FIELD_RE = re.compile(
    r"\{(used|not used|duplicate|duplication|error)\s+hints?\s*:\s*([^}]*)\}",
    re.IGNORECASE,
)
_NOTICE_ERROR_RE = re.compile(
    r"(?:hint\s+syntax\s+error|unrecognized\s+hint|invalid\s+hint|error\s+in\s+hint)",
    re.IGNORECASE,
)


class HintCompilationError(ValueError):
    """Raised when a PlanAction or SQL string fails hint validation/compilation."""


class DefaultQueryTimeoutError(RuntimeError):
    """Raised when PostgreSQL's own default plan D times out under transient load."""


class LeaseTimeoutError(TimeoutError):
    """Raised when waiting for a PostgreSQL worker lease exceeds lease_wait_cap_s."""


@dataclass(frozen=True)
class CompiledHint:
    """Compiled pg_hint_plan comment block and individual directive strings."""

    hint_block: str
    directives: tuple[str, ...]


@dataclass(frozen=True)
class HintNoticeParseResult:
    """Parsed pg_hint_plan detailed debug notices."""

    hint_status: HintStatus
    used_hints: tuple[str, ...]
    not_used_hints: tuple[str, ...]
    duplication_hints: tuple[str, ...]
    error_hints: tuple[str, ...]
    diagnostics: tuple[str, ...]


@dataclass(frozen=True)
class TimingEvaluationResult:
    """Result returned by PostgresTimingEngine.evaluate_candidate."""

    hint_status: HintStatus
    eval_status: EvalStatus
    plan_hash: str | None = None
    plan_summary: dict[str, Any] | None = None
    plan_truncated: bool = False
    default_median_ms: float | None = None
    candidate_median_ms: float | None = None
    raw_speedup: float | None = None
    speedup: float | None = None
    tie_band_hit: bool = False
    default_disp_ratio: float | None = None
    default_adj_gt5pct: bool = False
    warmup_runs_default: int = 0
    warmup_runs_candidate: int = 0
    warmup_converged: bool = True
    lease_wait_ms: float = 0.0
    db_exec_ms: float = 0.0
    diagnostics: tuple[str, ...] = ()


@dataclass
class CachedQueryInfo:
    """Startup-cached metadata and default plan for one benchmark query."""

    query: BenchmarkQuery
    alias_to_relation: dict[str, str]
    referenced_columns: dict[str, set[str]]
    default_plan_hash: str
    default_plan_summary: dict[str, Any]
    default_plan_truncated: bool
    default_baseline_ms: float


def _format_leading_tree(node: Any, *, is_root: bool = False) -> str:
    """Format validated Leading tree into pg_hint_plan syntax."""
    if isinstance(node, str):
        return node
    if is_root and all(isinstance(child, str) for child in node):
        return " ".join(node)
    left, right = node
    return f"({_format_leading_tree(left)} {_format_leading_tree(right)})"


def compile_plan_action(
    plan_action: PlanAction | dict[str, Any],
    legal_aliases: Iterable[str],
    *,
    legal_indexes_by_relation: dict[str, set[str]] | None = None,
    alias_to_relation: dict[str, str] | None = None,
) -> CompiledHint:
    """Validate PlanAction against query aliases/indexes and compile pg_hint_plan directives."""
    try:
        action = (
            plan_action
            if isinstance(plan_action, PlanAction)
            else PlanAction.model_validate(plan_action)
        )
    except ValidationError as exc:
        raise HintCompilationError(f"Invalid PlanAction schema: {exc}") from exc

    allowed_aliases = {alias.lower() for alias in legal_aliases}
    alias_map = {k.lower(): v.lower() for k, v in (alias_to_relation or {}).items()}
    all_known_indexes: set[str] = set()
    if legal_indexes_by_relation:
        for idxs in legal_indexes_by_relation.values():
            all_known_indexes.update(idx.lower() for idx in idxs)

    def _check_alias(alias: str) -> str:
        lower = alias.lower()
        if lower not in allowed_aliases:
            raise HintCompilationError(
                f"Unknown relation alias '{alias}'. Legal aliases: {sorted(allowed_aliases)}"
            )
        return lower

    directives: list[str] = []

    if action.leading is not None:
        for leaf in action.leading_leaves():
            _check_alias(leaf)

        def _lower_tree(node: Any) -> Any:
            return (
                node.lower()
                if isinstance(node, str)
                else [_lower_tree(c) for c in node]
            )

        formatted = _format_leading_tree(_lower_tree(action.leading), is_root=True)
        directives.append(f"Leading({formatted})")

    for join_dir in action.join_methods:
        checked = [_check_alias(t) for t in join_dir.tables]
        directives.append(f"{join_dir.method}({' '.join(checked)})")

    for scan_dir in action.scan_methods:
        checked_table = _check_alias(scan_dir.table)
        if scan_dir.index is not None:
            idx_lower = scan_dir.index.lower()
            if legal_indexes_by_relation is not None:
                rel = alias_map.get(checked_table)
                if rel is not None:
                    rel_indexes = {
                        i.lower() for i in legal_indexes_by_relation.get(rel, set())
                    }
                    if idx_lower not in rel_indexes:
                        raise HintCompilationError(
                            f"Index '{scan_dir.index}' does not exist on relation '{rel}' "
                            f"(alias '{checked_table}'). Available: {sorted(rel_indexes)}"
                        )
                elif idx_lower not in all_known_indexes:
                    raise HintCompilationError(
                        f"Unknown catalog index '{scan_dir.index}'"
                    )
            directives.append(f"{scan_dir.method}({checked_table} {scan_dir.index})")
        else:
            directives.append(f"{scan_dir.method}({checked_table})")

    hint_block = "/*+ " + " ".join(directives) + " */"
    return CompiledHint(hint_block=hint_block, directives=tuple(directives))


def inject_hint(sql: str, hint_block: str) -> str:
    """Inject a compiled `/*+ ... */` block immediately before top-level WITH/SELECT."""
    if _PREEXISTING_HINT_RE.search(sql):
        raise HintCompilationError(
            "SQL query already contains a pre-existing '/*+' hint block"
        )

    if not (hint_block.startswith("/*+") and hint_block.endswith("*/")):
        raise HintCompilationError("hint_block must be wrapped in /*+ ... */")
    inner = hint_block[3:-2]
    if "/*" in inner or "*/" in inner:
        raise HintCompilationError("hint_block contains illegal nested comment markers")

    skip = _LEADING_SQL_SKIP_RE.match(sql)
    pos = skip.end() if skip else 0
    remainder = sql[pos:]
    if not _TOP_LEVEL_SELECT_RE.match(remainder):
        raise HintCompilationError(
            "SQL query must begin with a top-level WITH or SELECT statement"
        )
    return f"{sql[:pos]}{hint_block}\n{remainder}"


def parse_hint_notices(
    notices: Sequence[str],
    *,
    expected_directives: int = 1,
) -> HintNoticeParseResult:
    """Parse PostgreSQL pg_hint_plan detailed debug notices into a HintStatus."""
    used: list[str] = []
    not_used: list[str] = []
    duplication: list[str] = []
    errors: list[str] = []
    diagnostics: list[str] = []

    current_section: str | None = None
    for raw_notice in notices:
        text = raw_notice.strip()
        if not text:
            continue
        diagnostics.append(text)
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if re.match(r"^pg_hint_plan(?:\[[^\]]*\])?:\s*$", line, re.IGNORECASE):
                current_section = None
                continue
            prefixed = re.match(
                r"^pg_hint_plan(?:\[[^\]]*\])?:\s*(.+)$", line, re.IGNORECASE
            )
            if prefixed:
                body = prefixed.group(1).strip()
                if _NOTICE_ERROR_RE.search(body):
                    errors.append(body)
                    current_section = None
                    continue
                line = body

            # Handle pg_hint_plan detailed single-line HintStateDump format:
            # HintStateDump: {used hints:...}, {not used hints:(none)}, {duplicate hints:(none)}, {error hints:(none)}
            if "HintStateDump:" in line:
                for dump_match in _HINT_STATE_DUMP_FIELD_RE.finditer(line):
                    sec_name = dump_match.group(1).lower()
                    val = dump_match.group(2).strip()
                    if val and val.lower() != "(none)":
                        _append_section(
                            sec_name, val, used, not_used, duplication, errors
                        )
                current_section = None
                continue

            sec_match = _NOTICE_SECTION_RE.match(line)
            if sec_match:
                current_section = sec_match.group(1).lower()
                tail = sec_match.group(2).strip()
                if tail and tail.lower() != "(none)":
                    _append_section(
                        current_section, tail, used, not_used, duplication, errors
                    )
                continue

            if _NOTICE_ERROR_RE.search(line):
                errors.append(line)
                continue

            if current_section is not None and line.lower() != "(none)":
                _append_section(
                    current_section, line, used, not_used, duplication, errors
                )

    if errors:
        status: HintStatus = "ERROR_HINT"
    elif not_used or duplication or (expected_directives > 0 and not used):
        status = "PARTIAL_IGNORED"
    else:
        status = "APPLIED_ALL"

    return HintNoticeParseResult(
        hint_status=status,
        used_hints=tuple(used),
        not_used_hints=tuple(not_used),
        duplication_hints=tuple(duplication),
        error_hints=tuple(errors),
        diagnostics=tuple(diagnostics),
    )


def _append_section(
    section: str,
    item: str,
    used: list[str],
    not_used: list[str],
    duplication: list[str],
    errors: list[str],
) -> None:
    if section == "used":
        used.append(item)
    elif section == "not used":
        not_used.append(item)
    elif section in {"duplication", "duplicate"}:
        duplication.append(item)
    elif section == "error":
        errors.append(item)


def _extract_root_plan(explain_json: Any) -> dict[str, Any]:
    if isinstance(explain_json, list):
        if not explain_json:
            raise ValueError("Empty EXPLAIN JSON list")
        first = explain_json[0]
        if isinstance(first, dict) and "Plan" in first:
            return first["Plan"]
        if isinstance(first, dict):
            return first
    if isinstance(explain_json, dict):
        if "Plan" in explain_json:
            return explain_json["Plan"]
        return explain_json
    raise ValueError(
        f"Unsupported EXPLAIN JSON payload type: {type(explain_json).__name__}"
    )


def canonicalize_plan(plan_node: dict[str, Any]) -> dict[str, Any]:
    """Normalize a PostgreSQL EXPLAIN plan tree, stripping cost/row/timing floats."""
    canon: dict[str, Any] = {}
    for key in _CANONICAL_NODE_KEYS:
        if key in plan_node and plan_node[key] is not None:
            canon[key] = plan_node[key]
    children = plan_node.get("Plans") or []
    if children:
        canon["Plans"] = [canonicalize_plan(child) for child in children]
    return canon


def canonical_plan_hash(explain_json: Any) -> str:
    """Compute SHA-256 hash over the canonical physical plan structure."""
    root = _extract_root_plan(explain_json)
    canonical = canonicalize_plan(root)
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def summarize_plan(
    explain_json: Any, max_nodes: int = MAX_PLAN_NODES
) -> tuple[dict[str, Any], bool]:
    """Produce a compact bounded plan tree capped at `max_nodes` nodes."""
    root = _extract_root_plan(explain_json)
    state = {"count": 0, "truncated": False}

    def _visit(node: dict[str, Any]) -> dict[str, Any] | None:
        if state["count"] >= max_nodes:
            state["truncated"] = True
            return None
        state["count"] += 1
        summary: dict[str, Any] = {"node_type": node.get("Node Type", "Unknown")}
        for src, dst in (
            ("Join Type", "join_type"),
            ("Alias", "alias"),
            ("Relation Name", "relation"),
            ("Index Name", "index_name"),
            ("Join Filter", "join_filter"),
            ("Hash Cond", "hash_cond"),
            ("Merge Cond", "merge_cond"),
            ("Index Cond", "index_cond"),
            ("Plan Rows", "est_rows"),
            ("Total Cost", "est_cost"),
        ):
            if src in node and node[src] is not None:
                summary[dst] = node[src]

        children = node.get("Plans") or []
        if children:
            child_summaries: list[dict[str, Any]] = []
            for child in children:
                rendered = _visit(child)
                if rendered is not None:
                    child_summaries.append(rendered)
            if child_summaries:
                summary["plans"] = child_summaries
        return summary

    summary_tree = _visit(root) or {}
    return summary_tree, state["truncated"]


def extract_aliases_from_explain(explain_json: Any) -> dict[str, str]:
    """Walk an EXPLAIN (VERBOSE, FORMAT JSON) tree to extract `{alias: relation_name}`."""
    root = _extract_root_plan(explain_json)
    aliases: dict[str, str] = {}

    def _walk(node: dict[str, Any]) -> None:
        rel = node.get("Relation Name")
        if rel:
            alias = (node.get("Alias") or rel).lower()
            aliases[alias] = str(rel).lower()
        for child in node.get("Plans") or []:
            _walk(child)

    _walk(root)
    return aliases


def extract_execution_time_ms(explain_json: Any) -> float:
    """Extract server-side Execution Time (ms) from EXPLAIN (ANALYZE, SUMMARY ON, FORMAT JSON)."""
    doc = (
        explain_json[0]
        if isinstance(explain_json, list) and explain_json
        else explain_json
    )
    if not isinstance(doc, dict) or "Execution Time" not in doc:
        raise ValueError("EXPLAIN JSON missing top-level 'Execution Time'")
    return float(doc["Execution Time"])


def extract_root_buffers(explain_json: Any) -> tuple[int, int]:
    """Extract root (Shared Hit Blocks, Shared Read Blocks) from EXPLAIN (ANALYZE, BUFFERS)."""
    root = _extract_root_plan(explain_json)
    hit = int(root.get("Shared Hit Blocks", 0) or 0)
    read = int(root.get("Shared Read Blocks", 0) or 0)
    return hit, read


def is_warmup_converged(
    prev_hit: int, prev_read: int, cur_hit: int, cur_read: int
) -> bool:
    """Check QORL buffer warm-up convergence criteria."""
    if prev_hit == 0 and prev_read == 0 and cur_hit == 0 and cur_read == 0:
        return True
    total_blocks = cur_hit + cur_read
    tol = max(0.02 * total_blocks, 16.0)
    return abs(cur_hit - prev_hit) <= tol and abs(cur_read - prev_read) <= tol


def compute_timeout_ms(
    default_baseline_ms: float,
    *,
    floor_ms: int = 250,
    cap_ms: int = 30000,
) -> int:
    """Compute baseline-relative statement timeout: clamp(ceil(10 * D_ms), floor, cap)."""
    raw = math.ceil(10.0 * max(0.0, float(default_baseline_ms)))
    return max(floor_ms, min(cap_ms, raw))


def compute_inline_dispersion(
    default_runs_ms: Sequence[float],
) -> tuple[float | None, bool]:
    """Compute (max/min ratio, any adjacent jump > 5%) across the 3 default D executions."""
    if len(default_runs_ms) < 2:
        return None, False
    min_ms = min(default_runs_ms)
    max_ms = max(default_runs_ms)
    ratio = (max_ms / min_ms) if min_ms > 0 else None
    adj_gt5pct = any(
        abs((default_runs_ms[i + 1] / default_runs_ms[i]) - 1.0) > TIE_BAND
        for i in range(len(default_runs_ms) - 1)
        if default_runs_ms[i] > 0
    )
    return ratio, adj_gt5pct


def compute_noop_fooling_rate(
    default_ms_runs: Sequence[float],
    *,
    tie_band: float = TIE_BAND,
) -> dict[str, Any]:
    """Slide a 6-run window across default timings (15 windows x 8 orderings = 120 trials for 20 runs)."""
    n = len(default_ms_runs)
    if n < 6:
        raise ValueError(
            f"Need at least 6 default timing runs for no-op calibration, got {n}"
        )

    trials = 0
    fooled = 0
    for start in range(n - 5):
        window = default_ms_runs[start : start + 6]
        pairs = ((window[0], window[1]), (window[2], window[3]), (window[4], window[5]))
        for bits in itertools.product((0, 1), repeat=3):
            group_a = [pair[b] for pair, b in zip(pairs, bits, strict=True)]
            group_b = [pair[1 - b] for pair, b in zip(pairs, bits, strict=True)]
            med_a = statistics.median(group_a)
            med_b = statistics.median(group_b)
            trials += 1
            if med_b <= 0:
                fooled += 1
                continue
            ratio = med_a / med_b
            if abs(ratio - 1.0) > tie_band:
                fooled += 1

    mean_ms = statistics.mean(default_ms_runs)
    cv = (statistics.stdev(default_ms_runs) / mean_ms) if n > 1 and mean_ms > 0 else 0.0
    return {
        "trials": trials,
        "fooled": fooled,
        "fooling_rate": fooled / trials if trials else 0.0,
        "median_ms": statistics.median(default_ms_runs),
        "cv": cv,
    }


def format_application_name(run_id: str, episode_id: str, query_id: str) -> str:
    """Build a PostgreSQL application_name truncated safely to <= 63 UTF-8 bytes."""
    raw = f"qorl:{run_id}:{episode_id}:{query_id}"
    encoded = raw.encode("utf-8")
    if len(encoded) <= MAX_APP_NAME_BYTES:
        return raw
    return encoded[:MAX_APP_NAME_BYTES].decode("utf-8", errors="ignore")


def _truncate_str(value: Any, max_chars: int = 64) -> Any:
    if isinstance(value, str) and len(value) > max_chars:
        return value[: max_chars - 3] + "..."
    return value


def _sample_list(values: list[Any], max_items: int = 10) -> list[Any]:
    if len(values) <= max_items:
        return [_truncate_str(v) for v in values]
    step = (len(values) - 1) / (max_items - 1)
    indices = [round(i * step) for i in range(max_items)]
    return [_truncate_str(values[idx]) for idx in indices]


def _parse_pg_array_text(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    text = str(raw).strip()
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1]
        if not inner:
            return []
        return [part.strip().strip('"') for part in inner.split(",")]
    return [text]


def cap_inspect_relation_response(
    resp: InspectRelationResponse,
) -> InspectRelationResponse:
    """Enforce the <= 4 KB JSON size cap on inspect_relation responses."""
    if len(resp.model_dump_json().encode("utf-8")) <= MAX_METADATA_BYTES:
        return resp
    indexes = [
        {
            "name": idx.get("name", ""),
            "definition": _truncate_str(idx.get("definition", ""), 160),
        }
        for idx in resp.indexes
    ]
    columns = list(resp.columns)
    candidate = resp.model_copy(update={"columns": columns, "indexes": indexes})
    while (
        len(candidate.model_dump_json().encode("utf-8")) > MAX_METADATA_BYTES
        and len(indexes) > 1
    ):
        indexes = indexes[:-1]
        candidate = candidate.model_copy(update={"indexes": indexes})
    while (
        len(candidate.model_dump_json().encode("utf-8")) > MAX_METADATA_BYTES
        and len(columns) > 1
    ):
        columns = columns[:-1]
        candidate = candidate.model_copy(update={"columns": columns})
    return candidate


def cap_column_stats_response(resp: ColumnStatsResponse) -> ColumnStatsResponse:
    """Enforce top-10 MCVs, 10 sampled histogram bounds, 64-char strings, and <= 4 KB total cap."""
    normalized: list[dict[str, Any]] = []
    for row in resp.stats:
        mcvs = [
            _truncate_str(v, 64)
            for v in _parse_pg_array_text(row.get("most_common_vals"))[:10]
        ]
        freqs_raw = row.get("most_common_freqs")
        freqs = list(freqs_raw[:10]) if isinstance(freqs_raw, list) else []
        hist = _sample_list(_parse_pg_array_text(row.get("histogram_bounds")), 10)
        normalized.append(
            {
                "attname": str(row.get("attname", "")),
                "null_frac": row.get("null_frac"),
                "n_distinct": row.get("n_distinct"),
                "most_common_vals": mcvs,
                "most_common_freqs": freqs,
                "histogram_bounds": hist,
            }
        )
    candidate = resp.model_copy(update={"stats": normalized})
    while (
        len(candidate.model_dump_json().encode("utf-8")) > MAX_METADATA_BYTES
        and len(normalized) > 1
    ):
        normalized = normalized[:-1]
        candidate = candidate.model_copy(update={"stats": normalized})
    return candidate


def cancel_backend_sync(dsn: str, pid: int, *, grace_s: float = 2.0) -> bool:
    """Synchronously cancel and, after grace_s, terminate a PostgreSQL backend PID."""
    import psycopg

    try:
        with psycopg.connect(dsn, autocommit=True, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_cancel_backend(%s)", (pid,))
            deadline = time.monotonic() + grace_s
            while time.monotonic() < deadline:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT state FROM pg_stat_activity WHERE pid = %s",
                        (pid,),
                    )
                    row = cur.fetchone()
                if row is None or row[0] == "idle":
                    return True
                time.sleep(0.1)
            with conn.cursor() as cur:
                cur.execute("SELECT pg_terminate_backend(%s)", (pid,))
            return True
    except Exception as exc:  # pragma: no cover - defensive cleanup path
        LOGGER.warning("Failed to cancel/terminate PG backend pid=%s: %s", pid, exc)
        return False


@dataclass
class _WorkerSlot:
    worker_id: int
    dsn: str
    admin_dsn: str
    conn: Any = None
    backend_pid: int | None = None


@dataclass
class _ActiveLease:
    worker: _WorkerSlot
    session_id: str
    episode_id: str
    run_id: str
    pid: int


@dataclass
class EngineMetrics:
    """Live runtime counters exported via GET /metrics."""

    active_eval_queries: int = 0
    cancelled_queries_total: int = 0
    statement_timeouts_total: int = 0
    lease_wait_ms_samples: deque[float] = field(
        default_factory=lambda: deque(maxlen=512)
    )

    def snapshot(self) -> dict[str, Any]:
        samples = sorted(self.lease_wait_ms_samples)
        if not samples:
            p50 = 0.0
            p95 = 0.0
        else:
            p50 = samples[int(0.50 * (len(samples) - 1))]
            p95 = samples[int(0.95 * (len(samples) - 1))]
        return {
            "active_eval_queries": self.active_eval_queries,
            "cancelled_queries_total": self.cancelled_queries_total,
            "statement_timeouts_total": self.statement_timeouts_total,
            "lease_wait_ms_p50": round(p50, 3),
            "lease_wait_ms_p95": round(p95, 3),
        }


class PostgresTimingEngine:
    """Async FIFO-leased PostgreSQL 16 + pg_hint_plan measurement and metadata engine."""

    def __init__(
        self,
        *,
        profile: DatasetProfile,
        pg_urls: Sequence[str],
        admin_pg_urls: Sequence[str] | None = None,
        manifest: HydratedManifest | None = None,
    ) -> None:
        if not pg_urls:
            raise ValueError("At least one PostgreSQL worker URL is required")
        self.profile = profile
        self.pg_urls = list(pg_urls)
        self.admin_pg_urls = list(admin_pg_urls) if admin_pg_urls else list(pg_urls)
        if len(self.admin_pg_urls) != len(self.pg_urls):
            raise ValueError("admin_pg_urls length must match pg_urls length")

        self.manifest = manifest
        self.pg_version: str = "unknown"
        self.pg_hint_plan_version: str = "unknown"
        self.manifest_sha256: str = manifest.manifest_sha256 if manifest else ""
        self.excluded_queries: dict[str, str] = (
            dict(manifest.excluded_queries) if manifest else {}
        )

        self._workers: list[_WorkerSlot] = [
            _WorkerSlot(worker_id=i, dsn=dsn, admin_dsn=admin_dsn)
            for i, (dsn, admin_dsn) in enumerate(
                zip(self.pg_urls, self.admin_pg_urls, strict=True)
            )
        ]
        self._pool_queue: asyncio.Queue[_WorkerSlot] | None = None
        self._initialized = False
        self._init_lock: asyncio.Lock | None = None

        self._active_leases: dict[int, _ActiveLease] = {}
        self._lease_lock = threading.Lock()
        self.metrics = EngineMetrics()

        # Startup static metadata caches (read-only after initialize())
        self._relations: dict[str, InspectRelationResponse] = {}
        self._indexes_by_relation: dict[str, set[str]] = {}
        self._column_stats: dict[str, list[dict[str, Any]]] = {}
        self._queries: dict[tuple[str, str], CachedQueryInfo] = {}
        self._queries_by_split: dict[str, list[str]] = {}

    @property
    def pool_size(self) -> int:
        return len(self._workers)

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def get_metrics_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "pg_version": self.pg_version,
            "pg_hint_plan_version": self.pg_hint_plan_version,
            "db_profile": self.profile.name,
            "manifest_sha256": self.manifest_sha256,
            "pool_size": self.pool_size,
            "excluded_queries_count": len(self.excluded_queries),
            **self.metrics.snapshot(),
        }

    def list_query_ids(self, split: str) -> list[str]:
        return list(self._queries_by_split.get(split, ()))

    def get_cached_query(
        self, query_id: str, split: str | None = None
    ) -> CachedQueryInfo | None:
        if split is not None:
            return self._queries.get((split, query_id))
        for (_, qid), info in self._queries.items():
            if qid == query_id:
                return info
        return None

    def inspect_relation(
        self, relation: str, allowed_relations: Iterable[str]
    ) -> InspectRelationResponse:
        rel_lower = relation.strip().lower()
        allowed = {r.lower() for r in allowed_relations}
        if rel_lower not in allowed or rel_lower not in self._relations:
            return InspectRelationResponse(
                ok=False,
                error=f"Relation '{relation}' is not in the active query schema ({sorted(allowed)})",
                relation=relation,
            )
        return self._relations[rel_lower]

    def get_column_stats(
        self,
        relation: str,
        columns: Sequence[str] | None,
        *,
        allowed_relations: Iterable[str],
        default_columns: Iterable[str] = (),
    ) -> ColumnStatsResponse:
        rel_lower = relation.strip().lower()
        allowed = {r.lower() for r in allowed_relations}
        if rel_lower not in allowed or rel_lower not in self._column_stats:
            return ColumnStatsResponse(
                ok=False,
                error=f"Relation '{relation}' is not in the active query schema ({sorted(allowed)})",
                relation=relation,
            )

        all_rows = self._column_stats[rel_lower]
        if columns:
            requested = [c.strip().lower() for c in columns]
            by_col = {row["attname"].lower(): row for row in all_rows}
            missing = [c for c in requested if c not in by_col]
            if missing:
                return ColumnStatsResponse(
                    ok=False,
                    error=f"Unknown column(s) {missing} on relation '{rel_lower}'",
                    relation=rel_lower,
                )
            selected = [by_col[c] for c in requested]
        else:
            ref_set = {c.lower() for c in default_columns}
            selected = [
                r for r in all_rows if not ref_set or r["attname"].lower() in ref_set
            ]
            if not selected:
                selected = all_rows

        return cap_column_stats_response(
            ColumnStatsResponse(ok=True, relation=rel_lower, stats=selected)
        )

    def get_default_plan(self, query_info: CachedQueryInfo) -> PlanResponse:
        return PlanResponse(
            ok=True,
            candidate_id=None,
            plan_hash=query_info.default_plan_hash,
            plan_summary=query_info.default_plan_summary,
            truncated=query_info.default_plan_truncated,
        )

    async def initialize(self, queries: Sequence[BenchmarkQuery]) -> None:
        """Connect to workers, verify pg_hint_plan, and populate static metadata & default plans."""
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        async with self._init_lock:
            if self._initialized:
                return

            self._pool_queue = asyncio.Queue()
            for slot in self._workers:
                await self._pool_queue.put(slot)

            worker = await self._pool_queue.get()
            try:
                conn = await self._ensure_worker_connection(worker)
                async with conn.cursor() as cur:
                    await cur.execute("SHOW server_version")
                    row = await cur.fetchone()
                    self.pg_version = str(row[0]) if row else "unknown"

                    await cur.execute(
                        "SELECT extversion FROM pg_extension WHERE extname = 'pg_hint_plan'"
                    )
                    ext_row = await cur.fetchone()
                    if ext_row:
                        self.pg_hint_plan_version = str(ext_row[0])
                    else:
                        await cur.execute("SHOW pg_hint_plan.enable_hint")
                        enable_row = await cur.fetchone()
                        if not enable_row:
                            raise RuntimeError(
                                "pg_hint_plan is not loaded in PostgreSQL"
                            )
                        self.pg_hint_plan_version = self.profile.pg_hint_plan_tag

                await self._preload_catalog_metadata(conn)
                await self._preload_queries(conn, queries)
                if not self.manifest_sha256:
                    hasher = hashlib.sha256()
                    hasher.update(self.profile.name.encode("utf-8"))
                    hasher.update(self.pg_version.encode("utf-8"))
                    for q in sorted(
                        queries, key=lambda item: (item.split, item.query_id)
                    ):
                        hasher.update(q.query_id.encode("utf-8"))
                        hasher.update(q.sql.encode("utf-8"))
                    self.manifest_sha256 = hasher.hexdigest()
            finally:
                await self._pool_queue.put(worker)

            self._initialized = True

    async def close(self) -> None:
        """Close all open async worker connections."""
        for slot in self._workers:
            if slot.conn is not None:
                with contextlib.suppress(Exception):
                    await slot.conn.close()
                slot.conn = None
                slot.backend_pid = None

    async def _ensure_worker_connection(self, worker: _WorkerSlot) -> Any:
        import psycopg

        if worker.conn is not None and not worker.conn.closed:
            return worker.conn
        conn = await psycopg.AsyncConnection.connect(
            worker.dsn,
            autocommit=True,
            prepare_threshold=None,
        )
        async with conn.cursor() as cur:
            await cur.execute("SELECT pg_backend_pid()")
            row = await cur.fetchone()
            worker.backend_pid = int(row[0])
        worker.conn = conn
        return conn

    async def _preload_catalog_metadata(self, conn: Any) -> None:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT c.relname, COALESCE(c.reltuples::bigint, 0), COALESCE(c.relpages, 0)
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p', 'm')
                ORDER BY c.relname
                """
            )
            tables = await cur.fetchall()

            await cur.execute(
                """
                SELECT table_name, column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = 'public'
                ORDER BY table_name, ordinal_position
                """
            )
            col_rows = await cur.fetchall()

            await cur.execute(
                """
                SELECT tablename, indexname, indexdef
                FROM pg_indexes
                WHERE schemaname = 'public'
                ORDER BY tablename, indexname
                """
            )
            idx_rows = await cur.fetchall()

            await cur.execute(
                """
                SELECT tablename, attname, null_frac, n_distinct,
                       most_common_vals::text, most_common_freqs, histogram_bounds::text
                FROM pg_stats
                WHERE schemaname = 'public'
                ORDER BY tablename, attname
                """
            )
            stat_rows = await cur.fetchall()

        cols_by_table: dict[str, list[dict[str, Any]]] = {}
        for tbl, col_name, dtype, nullable in col_rows:
            cols_by_table.setdefault(str(tbl).lower(), []).append(
                {
                    "name": str(col_name),
                    "data_type": str(dtype),
                    "nullable": str(nullable).upper() == "YES",
                }
            )

        idxs_by_table: dict[str, list[dict[str, Any]]] = {}
        self._indexes_by_relation.clear()
        for tbl, idx_name, idx_def in idx_rows:
            tbl_lower = str(tbl).lower()
            idxs_by_table.setdefault(tbl_lower, []).append(
                {"name": str(idx_name), "definition": str(idx_def)}
            )
            self._indexes_by_relation.setdefault(tbl_lower, set()).add(
                str(idx_name).lower()
            )

        self._relations.clear()
        for relname, reltuples, relpages in tables:
            rel_lower = str(relname).lower()
            resp = InspectRelationResponse(
                ok=True,
                relation=rel_lower,
                columns=cols_by_table.get(rel_lower, []),
                indexes=idxs_by_table.get(rel_lower, []),
                reltuples=int(reltuples),
                relpages=int(relpages),
            )
            self._relations[rel_lower] = cap_inspect_relation_response(resp)

        self._column_stats.clear()
        for tbl, attname, null_frac, n_distinct, mcvs, freqs, hist in stat_rows:
            tbl_lower = str(tbl).lower()
            self._column_stats.setdefault(tbl_lower, []).append(
                {
                    "attname": str(attname),
                    "null_frac": float(null_frac) if null_frac is not None else None,
                    "n_distinct": float(n_distinct) if n_distinct is not None else None,
                    "most_common_vals": mcvs,
                    "most_common_freqs": list(freqs) if freqs is not None else [],
                    "histogram_bounds": hist,
                }
            )

    async def _preload_queries(
        self, conn: Any, queries: Sequence[BenchmarkQuery]
    ) -> None:
        self._queries.clear()
        self._queries_by_split.clear()

        for query in queries:
            if query.query_id in self.excluded_queries:
                continue

            sql_aliases = extract_sql_aliases(query.sql)
            async with conn.cursor() as cur:
                await cur.execute("BEGIN TRANSACTION READ ONLY")
                try:
                    await cur.execute("SET LOCAL pg_hint_plan.enable_hint = off")
                    await cur.execute(f"EXPLAIN (VERBOSE, FORMAT JSON) {query.sql}")
                    row = await cur.fetchone()
                    explain_json = row[0]
                finally:
                    await cur.execute("ROLLBACK")

            explain_aliases = extract_aliases_from_explain(explain_json)
            merged_aliases = {**sql_aliases, **explain_aliases}
            ref_cols = extract_referenced_columns(query.sql, merged_aliases)

            plan_hash = canonical_plan_hash(explain_json)
            plan_summary, plan_truncated = summarize_plan(explain_json, MAX_PLAN_NODES)

            if self.manifest and query.query_id in self.manifest.default_baseline_ms:
                baseline_ms = float(self.manifest.default_baseline_ms[query.query_id])
            else:
                baseline_ms = await self._measure_startup_baseline_ms(conn, query.sql)

            enriched_query = query.model_copy(
                update={
                    "legal_aliases": sorted(merged_aliases.keys()),
                    "relations": sorted(set(merged_aliases.values())),
                }
            )
            info = CachedQueryInfo(
                query=enriched_query,
                alias_to_relation=merged_aliases,
                referenced_columns=ref_cols,
                default_plan_hash=plan_hash,
                default_plan_summary=plan_summary,
                default_plan_truncated=plan_truncated,
                default_baseline_ms=baseline_ms,
            )
            self._queries[(query.split, query.query_id)] = info
            self._queries_by_split.setdefault(query.split, []).append(query.query_id)

    async def _measure_startup_baseline_ms(self, conn: Any, sql: str) -> float:
        """Measure quick startup default_baseline_ms on small scale."""
        times: list[float] = []
        for _ in range(3):
            async with conn.cursor() as cur:
                await cur.execute("BEGIN TRANSACTION READ ONLY")
                try:
                    await cur.execute("SET LOCAL pg_hint_plan.enable_hint = off")
                    await cur.execute(
                        f"SET LOCAL statement_timeout = '{self.profile.timeout_cap_ms}ms'"
                    )
                    await cur.execute(
                        f"EXPLAIN (ANALYZE, TIMING OFF, SUMMARY ON, FORMAT JSON) {sql}"
                    )
                    row = await cur.fetchone()
                    times.append(extract_execution_time_ms(row[0]))
                finally:
                    await cur.execute("ROLLBACK")
        return float(statistics.median(times))

    async def _acquire_worker(
        self,
        *,
        session_id: str,
        episode_id: str,
        run_id: str,
        query_id: str,
    ) -> tuple[_WorkerSlot, Any, float]:
        if self._pool_queue is None:
            raise RuntimeError(
                "PostgresTimingEngine.initialize() must be called before use"
            )

        wait_start = time.monotonic()
        try:
            worker = await asyncio.wait_for(
                self._pool_queue.get(),
                timeout=float(self.profile.lease_wait_cap_s),
            )
        except TimeoutError as exc:
            raise LeaseTimeoutError(
                f"Timed out after {self.profile.lease_wait_cap_s}s waiting for a DB worker lease"
            ) from exc

        lease_wait_ms = (time.monotonic() - wait_start) * 1000.0
        self.metrics.lease_wait_ms_samples.append(lease_wait_ms)

        try:
            conn = await self._ensure_worker_connection(worker)
            # Autocommit DISCARD ALL and parameterized application_name outside any transaction
            async with conn.cursor() as cur:
                await cur.execute("DISCARD ALL")
                app_name = format_application_name(run_id, episode_id, query_id)
                await cur.execute(
                    "SELECT set_config('application_name', %s, false)", (app_name,)
                )
                await cur.execute("SELECT pg_backend_pid()")
                row = await cur.fetchone()
                worker.backend_pid = int(row[0])
        except Exception:
            await self._reset_broken_worker(worker)
            await self._pool_queue.put(worker)
            raise

        with self._lease_lock:
            self._active_leases[worker.worker_id] = _ActiveLease(
                worker=worker,
                session_id=session_id,
                episode_id=episode_id,
                run_id=run_id,
                pid=worker.backend_pid,
            )
            self.metrics.active_eval_queries += 1
        return worker, conn, lease_wait_ms

    async def _release_worker(
        self, worker: _WorkerSlot, *, cancelled: bool = False
    ) -> None:
        with self._lease_lock:
            lease = self._active_leases.pop(worker.worker_id, None)
            if lease is not None:
                self.metrics.active_eval_queries = max(
                    0, self.metrics.active_eval_queries - 1
                )

        try:
            if cancelled and lease is not None:
                self.metrics.cancelled_queries_total += 1
                await asyncio.to_thread(
                    cancel_backend_sync, worker.admin_dsn, lease.pid, 2.0
                )
                await self._reset_broken_worker(worker)
            elif worker.conn is not None and not worker.conn.closed:
                try:
                    async with worker.conn.cursor() as cur:
                        await cur.execute("DISCARD ALL")
                except Exception:
                    await self._reset_broken_worker(worker)
        finally:
            if self._pool_queue is not None:
                await self._pool_queue.put(worker)

    async def _reset_broken_worker(self, worker: _WorkerSlot) -> None:
        if worker.conn is not None:
            with contextlib.suppress(Exception):
                await worker.conn.close()
            worker.conn = None
            worker.backend_pid = None

    def cancel_session_sync(self, session_id: str) -> list[int]:
        """Synchronously cancel all active PG backends owned by one OpenEnv session."""
        targets: list[tuple[str, int]] = []
        with self._lease_lock:
            for lease in self._active_leases.values():
                if lease.session_id == session_id:
                    targets.append((lease.worker.admin_dsn, lease.pid))
        cancelled_pids: list[int] = []
        for admin_dsn, pid in targets:
            if cancel_backend_sync(admin_dsn, pid, grace_s=2.0):
                cancelled_pids.append(pid)
                self.metrics.cancelled_queries_total += 1
        return cancelled_pids

    async def cancel_sessions(
        self,
        *,
        run_id: str | None = None,
        episode_id: str | None = None,
    ) -> list[int]:
        """Cancel active PostgreSQL backends matching run_id and/or episode_id."""
        targets: list[tuple[str, int]] = []
        with self._lease_lock:
            for lease in self._active_leases.values():
                match_run = run_id is None or lease.run_id == run_id
                match_ep = episode_id is None or lease.episode_id == episode_id
                if match_run and match_ep:
                    targets.append((lease.worker.admin_dsn, lease.pid))
        cancelled_pids: list[int] = []
        for admin_dsn, pid in targets:
            ok = await asyncio.to_thread(cancel_backend_sync, admin_dsn, pid, 2.0)
            if ok:
                cancelled_pids.append(pid)
                self.metrics.cancelled_queries_total += 1
        return cancelled_pids

    async def _run_explain_once(
        self,
        conn: Any,
        sql: str,
        *,
        analyze: bool,
        buffers: bool,
        enable_hint: bool,
        hint_block: str | None = None,
        timeout_ms: int | None = None,
        capture_notices: bool = False,
    ) -> tuple[Any, list[str]]:
        notices: list[str] = []

        def _notice_handler(diag: Any) -> None:
            msg = getattr(diag, "message_primary", None) or str(diag)
            detail = getattr(diag, "message_detail", None)
            notices.append(f"{msg}\n{detail}" if detail else str(msg))

        if capture_notices:
            conn.add_notice_handler(_notice_handler)

        try:
            async with conn.cursor() as cur:
                await cur.execute("BEGIN TRANSACTION READ ONLY")
                try:
                    if timeout_ms is not None:
                        await cur.execute(
                            f"SET LOCAL statement_timeout = '{int(timeout_ms)}ms'"
                        )
                    if enable_hint:
                        await cur.execute("SET LOCAL pg_hint_plan.enable_hint = on")
                        if capture_notices:
                            await cur.execute(
                                "SET LOCAL pg_hint_plan.debug_print = detailed"
                            )
                            await cur.execute(
                                "SET LOCAL pg_hint_plan.message_level = notice"
                            )
                    else:
                        await cur.execute("SET LOCAL pg_hint_plan.enable_hint = off")

                    if analyze and buffers:
                        prefix = "EXPLAIN (ANALYZE, TIMING OFF, BUFFERS, FORMAT JSON)"
                    elif analyze:
                        prefix = (
                            "EXPLAIN (ANALYZE, TIMING OFF, SUMMARY ON, FORMAT JSON)"
                        )
                    else:
                        prefix = "EXPLAIN (FORMAT JSON)"

                    # pg_hint_plan reads the leading /*+ ... */ block before EXPLAIN
                    stmt = (
                        f"{hint_block}\n{prefix} {sql}"
                        if (enable_hint and hint_block)
                        else f"{prefix} {sql}"
                    )
                    await cur.execute(stmt)
                    row = await cur.fetchone()
                    explain_json = row[0]
                finally:
                    with contextlib.suppress(Exception):
                        await cur.execute("ROLLBACK")
            return explain_json, notices
        finally:
            if capture_notices:
                conn.remove_notice_handler(_notice_handler)

    async def _run_warmup_plan(
        self,
        conn: Any,
        sql: str,
        *,
        enable_hint: bool,
        hint_block: str | None = None,
        timeout_ms: int,
        deadline: float,
        is_candidate: bool,
    ) -> tuple[int, bool]:
        prev_hit: int | None = None
        prev_read: int | None = None
        prev_hash: str | None = None
        runs = 0

        for run_idx in range(1, WARMUP_MAX_RUNS + 1):
            if time.monotonic() >= deadline:
                raise TimeoutError("candidate_wall_budget_s exceeded during warmup")
            explain_json, _ = await self._run_explain_once(
                conn,
                sql,
                analyze=True,
                buffers=True,
                enable_hint=enable_hint,
                hint_block=hint_block,
                timeout_ms=timeout_ms,
                capture_notices=False,
            )
            runs = run_idx
            cur_hit, cur_read = extract_root_buffers(explain_json)
            cur_hash = canonical_plan_hash(explain_json)

            if (
                run_idx >= WARMUP_MIN_RUNS
                and prev_hit is not None
                and prev_read is not None
                and cur_hash == prev_hash
                and is_warmup_converged(prev_hit, prev_read, cur_hit, cur_read)
            ):
                return runs, True

            prev_hit, prev_read, prev_hash = cur_hit, cur_read, cur_hash

        return runs, False

    async def evaluate_candidate(
        self,
        *,
        query_info: CachedQueryInfo,
        plan_action: PlanAction | dict[str, Any],
        session_id: str,
        episode_id: str,
        run_id: str,
        can_run_timed: Callable[[], bool] | None = None,
    ) -> TimingEvaluationResult:
        """Validate, pre-flight EXPLAIN, warm up, and run strict 3-pair timing for a candidate."""
        try:
            compiled = compile_plan_action(
                plan_action,
                query_info.query.legal_aliases,
                legal_indexes_by_relation=self._indexes_by_relation,
                alias_to_relation=query_info.alias_to_relation,
            )
            # Validate SQL has no pre-existing /*+ block and begins with WITH/SELECT
            inject_hint(query_info.query.sql, compiled.hint_block)
            base_sql = query_info.query.sql
            hint_block = compiled.hint_block
        except HintCompilationError as exc:
            return TimingEvaluationResult(
                hint_status="SYNTAX_ERROR",
                eval_status="SKIPPED",
                diagnostics=(str(exc),),
            )

        worker, conn, lease_wait_ms = await self._acquire_worker(
            session_id=session_id,
            episode_id=episode_id,
            run_id=run_id,
            query_id=query_info.query.query_id,
        )
        db_start = time.monotonic()
        cancelled = False
        try:
            # 1. Planning-only pre-flight EXPLAIN with detailed pg_hint_plan notices
            explain_json, notices = await self._run_explain_once(
                conn,
                base_sql,
                analyze=False,
                buffers=False,
                enable_hint=True,
                hint_block=hint_block,
                timeout_ms=self.profile.timeout_cap_ms,
                capture_notices=True,
            )
            parsed_notices = parse_hint_notices(
                notices, expected_directives=len(compiled.directives)
            )
            cand_hash = canonical_plan_hash(explain_json)
            cand_summary, cand_truncated = summarize_plan(explain_json, MAX_PLAN_NODES)

            if parsed_notices.hint_status != "APPLIED_ALL":
                return TimingEvaluationResult(
                    hint_status=parsed_notices.hint_status,
                    eval_status="SKIPPED",
                    plan_hash=cand_hash,
                    plan_summary=cand_summary,
                    plan_truncated=cand_truncated,
                    lease_wait_ms=lease_wait_ms,
                    db_exec_ms=(time.monotonic() - db_start) * 1000.0,
                    diagnostics=parsed_notices.diagnostics,
                )

            if cand_hash == query_info.default_plan_hash:
                return TimingEvaluationResult(
                    hint_status="APPLIED_ALL",
                    eval_status="DEFAULT_EQUIVALENT",
                    plan_hash=cand_hash,
                    plan_summary=cand_summary,
                    plan_truncated=cand_truncated,
                    lease_wait_ms=lease_wait_ms,
                    db_exec_ms=(time.monotonic() - db_start) * 1000.0,
                    diagnostics=parsed_notices.diagnostics,
                )

            if can_run_timed is not None and not can_run_timed():
                return TimingEvaluationResult(
                    hint_status="APPLIED_ALL",
                    eval_status="SKIPPED",
                    plan_hash=cand_hash,
                    plan_summary=cand_summary,
                    plan_truncated=cand_truncated,
                    lease_wait_ms=lease_wait_ms,
                    db_exec_ms=(time.monotonic() - db_start) * 1000.0,
                    diagnostics=("Timed candidate budget exhausted",),
                )

            # 2. Warm-up (D then C) and 3 alternating pairs: [(C, D), (D, C), (C, D)]
            timeout_ms = compute_timeout_ms(
                query_info.default_baseline_ms,
                floor_ms=self.profile.timeout_floor_ms,
                cap_ms=self.profile.timeout_cap_ms,
            )
            wall_deadline = time.monotonic() + float(
                self.profile.candidate_wall_budget_s
            )

            try:
                warmup_d, conv_d = await self._run_warmup_plan(
                    conn,
                    query_info.query.sql,
                    enable_hint=False,
                    timeout_ms=timeout_ms,
                    deadline=wall_deadline,
                    is_candidate=False,
                )
            except Exception as exc:
                if _is_timeout_or_temp_error(exc):
                    self.metrics.statement_timeouts_total += 1
                    raise DefaultQueryTimeoutError(
                        f"Default plan D timed out/spilled during warmup for {query_info.query.query_id}: {exc}"
                    ) from exc
                raise

            try:
                warmup_c, conv_c = await self._run_warmup_plan(
                    conn,
                    base_sql,
                    enable_hint=True,
                    hint_block=hint_block,
                    timeout_ms=timeout_ms,
                    deadline=wall_deadline,
                    is_candidate=True,
                )
            except Exception as exc:
                if _is_timeout_or_temp_error(exc):
                    self.metrics.statement_timeouts_total += 1
                    return TimingEvaluationResult(
                        hint_status="APPLIED_ALL",
                        eval_status="TIMED_OUT",
                        plan_hash=cand_hash,
                        plan_summary=cand_summary,
                        plan_truncated=cand_truncated,
                        speedup=SPEEDUP_MIN,
                        warmup_runs_default=warmup_d,
                        warmup_runs_candidate=0,
                        warmup_converged=False,
                        lease_wait_ms=lease_wait_ms,
                        db_exec_ms=(time.monotonic() - db_start) * 1000.0,
                        diagnostics=(
                            *parsed_notices.diagnostics,
                            f"Candidate timed out: {exc}",
                        ),
                    )
                raise

            c_times: list[float] = []
            d_times: list[float] = []
            pair_schedule = (("C", "D"), ("D", "C"), ("C", "D"))

            for pair in pair_schedule:
                for which in pair:
                    if time.monotonic() >= wall_deadline:
                        self.metrics.statement_timeouts_total += 1
                        return TimingEvaluationResult(
                            hint_status="APPLIED_ALL",
                            eval_status="TIMED_OUT",
                            plan_hash=cand_hash,
                            plan_summary=cand_summary,
                            plan_truncated=cand_truncated,
                            speedup=SPEEDUP_MIN,
                            warmup_runs_default=warmup_d,
                            warmup_runs_candidate=warmup_c,
                            warmup_converged=conv_d and conv_c,
                            lease_wait_ms=lease_wait_ms,
                            db_exec_ms=(time.monotonic() - db_start) * 1000.0,
                            diagnostics=(
                                *parsed_notices.diagnostics,
                                f"Candidate exceeded wall budget ({self.profile.candidate_wall_budget_s}s)",
                            ),
                        )

                    is_cand = which == "C"
                    try:
                        ex_json, _ = await self._run_explain_once(
                            conn,
                            base_sql,
                            analyze=True,
                            buffers=False,
                            enable_hint=is_cand,
                            hint_block=hint_block if is_cand else None,
                            timeout_ms=timeout_ms,
                            capture_notices=False,
                        )
                        elapsed = extract_execution_time_ms(ex_json)
                    except Exception as exc:
                        if _is_timeout_or_temp_error(exc):
                            self.metrics.statement_timeouts_total += 1
                            if is_cand:
                                return TimingEvaluationResult(
                                    hint_status="APPLIED_ALL",
                                    eval_status="TIMED_OUT",
                                    plan_hash=cand_hash,
                                    plan_summary=cand_summary,
                                    plan_truncated=cand_truncated,
                                    speedup=SPEEDUP_MIN,
                                    warmup_runs_default=warmup_d,
                                    warmup_runs_candidate=warmup_c,
                                    warmup_converged=conv_d and conv_c,
                                    lease_wait_ms=lease_wait_ms,
                                    db_exec_ms=(time.monotonic() - db_start) * 1000.0,
                                    diagnostics=(
                                        *parsed_notices.diagnostics,
                                        f"Candidate timed out during timed pair: {exc}",
                                    ),
                                )
                            raise DefaultQueryTimeoutError(
                                f"Default plan D timed out during timed pair for {query_info.query.query_id}: {exc}"
                            ) from exc
                        raise

                    if is_cand:
                        c_times.append(elapsed)
                    else:
                        d_times.append(elapsed)

            d_med = float(statistics.median(d_times))
            c_med = float(statistics.median(c_times))
            raw_speedup = (d_med / c_med) if c_med > 0 else SPEEDUP_MAX
            clipped = max(SPEEDUP_MIN, min(SPEEDUP_MAX, raw_speedup))
            tie_hit = abs(clipped - 1.0) <= TIE_BAND
            disp_ratio, adj_gt5 = compute_inline_dispersion(d_times)

            return TimingEvaluationResult(
                hint_status="APPLIED_ALL",
                eval_status="MEASURED",
                plan_hash=cand_hash,
                plan_summary=cand_summary,
                plan_truncated=cand_truncated,
                default_median_ms=d_med,
                candidate_median_ms=c_med,
                raw_speedup=raw_speedup,
                speedup=clipped,
                tie_band_hit=tie_hit,
                default_disp_ratio=disp_ratio,
                default_adj_gt5pct=adj_gt5,
                warmup_runs_default=warmup_d,
                warmup_runs_candidate=warmup_c,
                warmup_converged=conv_d and conv_c,
                lease_wait_ms=lease_wait_ms,
                db_exec_ms=(time.monotonic() - db_start) * 1000.0,
                diagnostics=parsed_notices.diagnostics,
            )
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            await self._release_worker(worker, cancelled=cancelled)

    async def calibrate_query(
        self,
        *,
        query_info: CachedQueryInfo,
        runs: int = 20,
    ) -> dict[str, Any]:
        """Run warmed-up default executions of a query on one leased worker for no-op calibration."""
        worker, conn, _ = await self._acquire_worker(
            session_id="calibrate",
            episode_id="calibrate",
            run_id="calibrate",
            query_id=query_info.query.query_id,
        )
        cancelled = False
        try:
            timeout_ms = compute_timeout_ms(
                query_info.default_baseline_ms,
                floor_ms=self.profile.timeout_floor_ms,
                cap_ms=self.profile.timeout_cap_ms,
            )
            deadline = time.monotonic() + max(180.0, float(runs) * 30.0)
            warmup_runs, warmup_converged = await self._run_warmup_plan(
                conn,
                query_info.query.sql,
                enable_hint=False,
                timeout_ms=timeout_ms,
                deadline=deadline,
                is_candidate=False,
            )
            timings: list[float] = []
            for _ in range(runs):
                ex_json, _ = await self._run_explain_once(
                    conn,
                    query_info.query.sql,
                    analyze=True,
                    buffers=False,
                    enable_hint=False,
                    timeout_ms=timeout_ms,
                    capture_notices=False,
                )
                timings.append(extract_execution_time_ms(ex_json))

            return {
                "query_id": query_info.query.query_id,
                "default_ms_runs": timings,
                "warmup_runs": warmup_runs,
                "warmup_converged": warmup_converged,
                "worker_id": worker.worker_id,
            }
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            await self._release_worker(worker, cancelled=cancelled)


def _is_timeout_or_temp_error(exc: BaseException) -> bool:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return True
    sqlstate = getattr(exc, "sqlstate", None)
    # 57014 = query_canceled (statement_timeout), 53400 = configuration_limit_exceeded (temp_file_limit)
    if sqlstate in {"57014", "53400"}:
        return True
    msg = str(exc).lower()
    return (
        "statement timeout" in msg
        or "canceling statement due to statement timeout" in msg
        or "temporary file size exceeds temp_file_limit" in msg
    )
