"""Framework-independent QORL query-plan optimization core domain package."""

from __future__ import annotations

from .benchmarks import (
    CEB_SPLIT_SEED,
    CEB_VAL_SIZE,
    JoinTopology,
    TopologyOverlapError,
    assert_ceb_job_disjoint,
    extract_join_topology,
    extract_referenced_columns,
    extract_sql_aliases,
    load_benchmark_split,
    load_profiles,
    stratified_ceb_split,
)
from .controller import (
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_TURNS,
    SPEEDUP_MAX,
    SPEEDUP_MIN,
    TIE_BAND,
    TIMED_OUT_REWARD,
    TRUNCATION_PENALTY,
    EvaluatedCandidateRecord,
    QorlEpisodeController,
    compute_candidate_reward,
)
from .pg_engine import (
    CachedQueryInfo,
    CompiledHint,
    DefaultQueryTimeoutError,
    EngineMetrics,
    HintCompilationError,
    HintNoticeParseResult,
    LeaseTimeoutError,
    PostgresTimingEngine,
    TimingEvaluationResult,
    cancel_backend_sync,
    canonical_plan_hash,
    canonicalize_plan,
    compile_plan_action,
    compute_inline_dispersion,
    compute_noop_fooling_rate,
    compute_timeout_ms,
    extract_aliases_from_explain,
    inject_hint,
    is_warmup_converged,
    parse_hint_notices,
    summarize_plan,
)
from .schema import (
    SCHEMA_VERSION,
    BenchmarkQuery,
    ColumnStatsResponse,
    DatasetProfile,
    EvalStatus,
    EvaluateCandidateResponse,
    HintStatus,
    HydratedManifest,
    InspectRelationResponse,
    JoinMethodDirective,
    PlanAction,
    PlanResponse,
    ScaleName,
    ScanMethodDirective,
    SplitName,
    TerminalActionResponse,
)

SHARED_SYSTEM_PROMPT = """You are a PostgreSQL 16 query-plan optimization agent (QORL).
Your goal is to find a faster physical execution plan for a read-only SQL query using pg_hint_plan directives, verified by measured execution latency against PostgreSQL's default plan.

Available tools:
1. `inspect_relation(relation)`: Inspect table columns, indexes, and row/page counts.
2. `get_column_stats(relation, columns=None)`: Inspect pg_stats (null_frac, n_distinct, MCVs, histograms) for columns.
3. `get_plan(candidate_id=None)`: Inspect PostgreSQL's default physical plan (`candidate_id=None`) or a previously evaluated candidate plan.
4. `evaluate_candidate(plan_action)`: Submit a structured `PlanAction` (`leading`, `join_methods`, `scan_methods`) to compile into `pg_hint_plan` hints, check hint application, and measure 3 alternating candidate-vs-default timing pairs.
5. `keep_default()`: End the episode selecting PostgreSQL's default plan (reward = 0.0).
6. `finish(candidate_id)`: End the episode selecting a `MEASURED` (or `TIMED_OUT`) candidate (reward = 0.0 within the +/-5% tie band, otherwise ln(clipped_speedup) clipped to [0.1x, 10.0x]).

Rules and budgets:
- You have at most 15 tool calls total and at most 5 timed `evaluate_candidate` evaluations (invalid or default-equivalent plans do not consume timed slots).
- `leading` accepts either a flat list of >=2 distinct legal aliases (undirected join order) or a strictly binary nested 2-element tree `[outer, inner]` (directional join order).
- `join_methods` entries specify `{"tables": [...], "method": "HashJoin"|"MergeJoin"|"NestLoop"}`.
- `scan_methods` entries specify `{"table": "<alias>", "method": "SeqScan"|"IndexScan"|"IndexOnlyScan"|"BitmapScan", "index": "<optional_index>"}` (`index` is forbidden for `SeqScan`).
- Always inspect the default plan and relevant table/column statistics before proposing hints.
- If no tested candidate beats PostgreSQL's default plan outside the 5% tie band, call `keep_default()` rather than submitting a regression.
"""

__all__ = [
    "CEB_SPLIT_SEED",
    "CEB_VAL_SIZE",
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_MAX_TURNS",
    "SCHEMA_VERSION",
    "SHARED_SYSTEM_PROMPT",
    "SPEEDUP_MAX",
    "SPEEDUP_MIN",
    "TIE_BAND",
    "TIMED_OUT_REWARD",
    "TRUNCATION_PENALTY",
    "BenchmarkQuery",
    "CachedQueryInfo",
    "ColumnStatsResponse",
    "CompiledHint",
    "DatasetProfile",
    "DefaultQueryTimeoutError",
    "EngineMetrics",
    "EvalStatus",
    "EvaluateCandidateResponse",
    "EvaluatedCandidateRecord",
    "HintCompilationError",
    "HintNoticeParseResult",
    "HintStatus",
    "HydratedManifest",
    "InspectRelationResponse",
    "JoinMethodDirective",
    "JoinTopology",
    "LeaseTimeoutError",
    "PlanAction",
    "PlanResponse",
    "PostgresTimingEngine",
    "QorlEpisodeController",
    "ScaleName",
    "ScanMethodDirective",
    "SplitName",
    "TerminalActionResponse",
    "TimingEvaluationResult",
    "TopologyOverlapError",
    "assert_ceb_job_disjoint",
    "cancel_backend_sync",
    "canonical_plan_hash",
    "canonicalize_plan",
    "compile_plan_action",
    "compute_candidate_reward",
    "compute_inline_dispersion",
    "compute_noop_fooling_rate",
    "compute_timeout_ms",
    "extract_aliases_from_explain",
    "extract_join_topology",
    "extract_referenced_columns",
    "extract_sql_aliases",
    "inject_hint",
    "is_warmup_converged",
    "load_benchmark_split",
    "load_profiles",
    "parse_hint_notices",
    "stratified_ceb_split",
    "summarize_plan",
]
