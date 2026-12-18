"""Offline CPU-only unit tests for QORL core hints, EXPLAIN hashing, rewards, and benchmarks."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

_QORL_ROOT = str(Path(__file__).resolve().parents[2])
if _QORL_ROOT not in sys.path:
    sys.path.append(_QORL_ROOT)

from core import (  # noqa: E402
    SCHEMA_VERSION,
    TIMED_OUT_REWARD,
    TRUNCATION_PENALTY,
    BenchmarkQuery,
    CachedQueryInfo,
    ColumnStatsResponse,
    HintCompilationError,
    InspectRelationResponse,
    PlanAction,
    PlanResponse,
    QorlEpisodeController,
    TimingEvaluationResult,
    TopologyOverlapError,
    assert_ceb_job_disjoint,
    canonical_plan_hash,
    compile_plan_action,
    compute_candidate_reward,
    compute_inline_dispersion,
    compute_noop_fooling_rate,
    compute_timeout_ms,
    extract_aliases_from_explain,
    extract_join_topology,
    inject_hint,
    is_warmup_converged,
    load_benchmark_split,
    load_profiles,
    parse_hint_notices,
    stratified_ceb_split,
    summarize_plan,
)
from core.pg_engine import (  # noqa: E402
    cap_column_stats_response,
    cap_inspect_relation_response,
    format_application_name,
)

# ---------------------------------------------------------------------------
# PlanAction & Hint Compilation
# ---------------------------------------------------------------------------


def test_plan_action_flat_and_binary_leading() -> None:
    flat = compile_plan_action(
        {"leading": ["mc", "cn", "t"]},
        legal_aliases=["mc", "cn", "t"],
    )
    assert flat.hint_block == "/*+ Leading(mc cn t) */"

    nested = compile_plan_action(
        {
            "leading": ["mc", ["cn", "t"]],
            "join_methods": [
                {"tables": ["cn", "t"], "method": "HashJoin"},
                {"tables": ["mc", "cn", "t"], "method": "NestLoop"},
            ],
            "scan_methods": [
                {"table": "cn", "method": "IndexScan", "index": "company_name_pkey"},
            ],
        },
        legal_aliases=["mc", "cn", "t"],
        legal_indexes_by_relation={"company_name": {"company_name_pkey"}},
        alias_to_relation={"mc": "movie_companies", "cn": "company_name", "t": "title"},
    )
    assert nested.hint_block == (
        "/*+ Leading((mc (cn t))) HashJoin(cn t) NestLoop(mc cn t) "
        "IndexScan(cn company_name_pkey) */"
    )


def test_plan_action_rejects_invalid_structures() -> None:
    # Empty directives
    with pytest.raises(ValidationError):
        PlanAction()

    # Single-leaf leading
    with pytest.raises(ValidationError):
        PlanAction(leading=["a"])

    # Duplicate leaves in leading
    with pytest.raises(ValidationError):
        PlanAction(leading=["a", ["b", "a"]])

    # Non-binary nested sublist (length 3 inside nested tree)
    with pytest.raises(ValidationError):
        PlanAction(leading=["a", ["b", "c", "d"]])

    # SeqScan forbids index
    with pytest.raises(ValidationError):
        PlanAction(scan_methods=[{"table": "a", "method": "SeqScan", "index": "idx_a"}])

    # Comment breakout / SQL injection attempt in alias
    with pytest.raises(ValidationError):
        PlanAction(leading=["a*/; DROP TABLE x; /*", "b"])


def test_compile_rejects_unknown_alias_and_index() -> None:
    with pytest.raises(HintCompilationError, match="Unknown relation alias"):
        compile_plan_action({"leading": ["c", "missing"]}, legal_aliases=["c", "o"])

    with pytest.raises(HintCompilationError, match="does not exist on relation"):
        compile_plan_action(
            {
                "scan_methods": [
                    {"table": "c", "method": "IndexScan", "index": "bad_idx"}
                ]
            },
            legal_aliases=["c"],
            legal_indexes_by_relation={"customers": {"customers_pkey"}},
            alias_to_relation={"c": "customers"},
        )


def test_inject_hint_select_with_and_rejects_preexisting() -> None:
    sql = "-- comment\nSELECT * FROM customers c JOIN orders o ON c.id = o.customer_id"
    injected = inject_hint(sql, "/*+ HashJoin(c o) */")
    assert injected.startswith("-- comment\n/*+ HashJoin(c o) */\nSELECT")

    cte_sql = "  /* doc comment */ WITH base AS (SELECT 1) SELECT * FROM base"
    injected_cte = inject_hint(cte_sql, "/*+ SeqScan(base) */")
    assert "/*+ SeqScan(base) */\nWITH base" in injected_cte

    with pytest.raises(HintCompilationError, match="pre-existing"):
        inject_hint(
            "/*+ SeqScan(c) */ SELECT * FROM customers c", "/*+ HashJoin(c o) */"
        )

    with pytest.raises(HintCompilationError, match="top-level WITH or SELECT"):
        inject_hint("DELETE FROM customers", "/*+ SeqScan(customers) */")


# ---------------------------------------------------------------------------
# pg_hint_plan Notice Parsing
# ---------------------------------------------------------------------------


def test_parse_hint_notices_status_precedence() -> None:
    applied = parse_hint_notices(
        [
            "pg_hint_plan:\nused hint:\nHashJoin(c o)\nnot used hint:\nduplication hint:\nerror hint:\n"
        ],
        expected_directives=1,
    )
    assert applied.hint_status == "APPLIED_ALL"
    assert applied.used_hints == ("HashJoin(c o)",)

    partial = parse_hint_notices(
        [
            "pg_hint_plan:\nused hint:\nHashJoin(c o)\nnot used hint:\nIndexScan(c idx_x)\nduplication hint:\nerror hint:\n"
        ],
        expected_directives=2,
    )
    assert partial.hint_status == "PARTIAL_IGNORED"
    assert partial.not_used_hints == ("IndexScan(c idx_x)",)

    err = parse_hint_notices(
        [
            "pg_hint_plan:\nused hint:\nHashJoin(c o)\nnot used hint:\nSeqScan(o)\nerror hint:\nBadHint(x)\n"
        ],
        expected_directives=2,
    )
    assert err.hint_status == "ERROR_HINT"
    assert err.error_hints == ("BadHint(x)",)

    syntax_err = parse_hint_notices(
        ['pg_hint_plan: hint syntax error at or near "Bogus"'],
        expected_directives=1,
    )
    assert syntax_err.hint_status == "ERROR_HINT"

    # Real pg_hint_plan 1.6.1 debug_print=detailed single-line HintStateDump format
    dump_applied = parse_hint_notices(
        [
            "pg_hint_plan[qno=0x0]: HintStateDump: "
            "{used hints:MergeJoin(c o)Leading(c o)}, "
            "{not used hints:(none)}, {duplicate hints:(none)}, {error hints:(none)}"
        ],
        expected_directives=2,
    )
    assert dump_applied.hint_status == "APPLIED_ALL"
    assert dump_applied.used_hints == ("MergeJoin(c o)Leading(c o)",)

    dump_partial = parse_hint_notices(
        [
            "pg_hint_plan[qno=0x0]: HintStateDump: "
            "{used hints:Leading(c o)}, "
            "{not used hints:IndexScan(c bad_idx)}, "
            "{duplicate hints:(none)}, {error hints:(none)}"
        ],
        expected_directives=2,
    )
    assert dump_partial.hint_status == "PARTIAL_IGNORED"
    assert dump_partial.not_used_hints == ("IndexScan(c bad_idx)",)


# ---------------------------------------------------------------------------
# EXPLAIN Canonical Hash, Summarizer, Warm-up & Calibration
# ---------------------------------------------------------------------------


def test_canonical_plan_hash_strips_costs_and_detects_operator_changes() -> None:
    plan_a = [
        {
            "Plan": {
                "Node Type": "Hash Join",
                "Join Type": "Inner",
                "Hash Cond": "(o.customer_id = c.id)",
                "Startup Cost": 1.0,
                "Total Cost": 42.5,
                "Plan Rows": 100,
                "Actual Total Time": 3.21,
                "Plans": [
                    {"Node Type": "Seq Scan", "Relation Name": "orders", "Alias": "o"},
                    {
                        "Node Type": "Hash",
                        "Plans": [
                            {
                                "Node Type": "Index Scan",
                                "Relation Name": "customers",
                                "Alias": "c",
                                "Index Name": "idx_customers_region_tier",
                            }
                        ],
                    },
                ],
            }
        }
    ]
    plan_a_diff_costs = [
        {
            "Plan": {
                "Node Type": "Hash Join",
                "Join Type": "Inner",
                "Hash Cond": "(o.customer_id = c.id)",
                "Startup Cost": 99.9,
                "Total Cost": 999.9,
                "Plan Rows": 9999,
                "Actual Total Time": 12.34,
                "Plans": [
                    {"Node Type": "Seq Scan", "Relation Name": "orders", "Alias": "o"},
                    {
                        "Node Type": "Hash",
                        "Plans": [
                            {
                                "Node Type": "Index Scan",
                                "Relation Name": "customers",
                                "Alias": "c",
                                "Index Name": "idx_customers_region_tier",
                            }
                        ],
                    },
                ],
            }
        }
    ]
    plan_b = [
        {
            "Plan": {
                "Node Type": "Nested Loop",
                "Join Type": "Inner",
                "Plans": [
                    {"Node Type": "Seq Scan", "Relation Name": "orders", "Alias": "o"},
                    {
                        "Node Type": "Seq Scan",
                        "Relation Name": "customers",
                        "Alias": "c",
                    },
                ],
            }
        }
    ]

    assert canonical_plan_hash(plan_a) == canonical_plan_hash(plan_a_diff_costs)
    assert canonical_plan_hash(plan_a) != canonical_plan_hash(plan_b)
    assert extract_aliases_from_explain(plan_a) == {"o": "orders", "c": "customers"}


def test_summarize_plan_truncation_cap() -> None:
    def _deep_chain(depth: int) -> dict[str, Any]:
        node: dict[str, Any] = {"Node Type": "Seq Scan", "Alias": f"t{depth}"}
        for i in range(depth - 1, -1, -1):
            node = {"Node Type": "Result", "Alias": f"n{i}", "Plans": [node]}
        return node

    small_summary, small_trunc = summarize_plan({"Plan": _deep_chain(5)}, max_nodes=64)
    assert not small_trunc
    assert small_summary["node_type"] == "Result"

    large_summary, large_trunc = summarize_plan({"Plan": _deep_chain(80)}, max_nodes=64)
    assert large_trunc
    assert large_summary["node_type"] == "Result"


def test_warmup_timeout_dispersion_and_noop_fooling_rate() -> None:
    assert is_warmup_converged(0, 0, 0, 0) is True
    assert is_warmup_converged(1000, 10, 1005, 12) is True
    assert is_warmup_converged(1000, 500, 1500, 0) is False

    assert compute_timeout_ms(5.0, floor_ms=250, cap_ms=30000) == 250
    assert compute_timeout_ms(120.0, floor_ms=250, cap_ms=30000) == 1200
    assert compute_timeout_ms(5000.0, floor_ms=250, cap_ms=30000) == 30000

    ratio_ok, adj_ok = compute_inline_dispersion([100.0, 101.0, 102.0])
    assert ratio_ok == pytest.approx(1.02)
    assert adj_ok is False

    ratio_bad, adj_bad = compute_inline_dispersion([100.0, 112.0, 101.0])
    assert ratio_bad == pytest.approx(1.12)
    assert adj_bad is True

    # 20 steady timings -> 15 windows x 8 orderings = 120 trials, 0% fooling rate
    steady = compute_noop_fooling_rate([50.0 + (i % 2) * 0.2 for i in range(20)])
    assert steady["trials"] == 120
    assert steady["fooled"] == 0
    assert steady["fooling_rate"] == 0.0

    # 20 noisy timings -> non-zero fooling rate
    noisy = compute_noop_fooling_rate([10.0 if i % 2 == 0 else 40.0 for i in range(20)])
    assert noisy["trials"] == 120
    assert noisy["fooling_rate"] > 0.2

    app_name = format_application_name("run_" + "a" * 40, "ep_" + "b" * 40, "q1")
    assert len(app_name.encode("utf-8")) <= 63


def test_metadata_caps_enforce_4kb_and_limits() -> None:
    long_str = "x" * 120
    raw_stats = ColumnStatsResponse(
        ok=True,
        relation="customers",
        stats=[
            {
                "attname": f"col_{i}",
                "null_frac": 0.0,
                "n_distinct": 100.0,
                "most_common_vals": [long_str] * 25,
                "most_common_freqs": [0.01] * 25,
                "histogram_bounds": [f"v{j}" for j in range(50)],
            }
            for i in range(40)
        ],
    )
    capped = cap_column_stats_response(raw_stats)
    assert len(capped.model_dump_json().encode("utf-8")) <= 4096
    assert len(capped.stats[0]["most_common_vals"]) == 10
    assert len(capped.stats[0]["histogram_bounds"]) == 10
    assert len(capped.stats[0]["most_common_vals"][0]) == 64

    big_rel = InspectRelationResponse(
        ok=True,
        relation="wide_table",
        columns=[
            {"name": f"c_{i}", "data_type": "text", "nullable": True}
            for i in range(150)
        ],
        indexes=[
            {"name": f"idx_{i}", "definition": "CREATE INDEX " + "z" * 200}
            for i in range(20)
        ],
    )
    capped_rel = cap_inspect_relation_response(big_rel)
    assert len(capped_rel.model_dump_json().encode("utf-8")) <= 4096


# ---------------------------------------------------------------------------
# Reward Math & Episode Controller Invariants
# ---------------------------------------------------------------------------


class _FakeBackend:
    """In-memory TimingBackend fake for offline controller unit tests."""

    def __init__(self, responses: list[TimingEvaluationResult]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def inspect_relation(
        self, relation: str, allowed_relations: Sequence[str]
    ) -> InspectRelationResponse:
        if relation not in allowed_relations:
            return InspectRelationResponse(
                ok=False, error="unknown relation", relation=relation
            )
        return InspectRelationResponse(
            ok=True, relation=relation, reltuples=100, relpages=4
        )

    def get_column_stats(
        self,
        relation: str,
        columns: Sequence[str] | None,
        *,
        allowed_relations: Sequence[str],
        default_columns: Sequence[str] = (),
    ) -> ColumnStatsResponse:
        return ColumnStatsResponse(ok=True, relation=relation, stats=[])

    def get_default_plan(self, query_info: CachedQueryInfo) -> PlanResponse:
        return PlanResponse(
            ok=True,
            candidate_id=None,
            plan_hash=query_info.default_plan_hash,
            plan_summary=query_info.default_plan_summary,
        )

    async def evaluate_candidate(
        self,
        *,
        query_info: CachedQueryInfo,
        plan_action: Any,
        session_id: str,
        episode_id: str,
        run_id: str,
        can_run_timed: Any = None,
    ) -> TimingEvaluationResult:
        res = self._responses[self.calls]
        self.calls += 1
        if (
            res.hint_status == "APPLIED_ALL"
            and res.eval_status in {"MEASURED", "TIMED_OUT"}
            and can_run_timed is not None
            and not can_run_timed()
        ):
            return TimingEvaluationResult(
                hint_status="APPLIED_ALL",
                eval_status="SKIPPED",
                plan_summary=res.plan_summary,
                diagnostics=("Timed candidate budget exhausted",),
            )
        return res


def _sample_query_info() -> CachedQueryInfo:
    q = BenchmarkQuery(
        query_id="q1_test",
        sql="SELECT * FROM customers c JOIN orders o ON c.id = o.customer_id",
        split="small",
        legal_aliases=["c", "o"],
        relations=["customers", "orders"],
    )
    return CachedQueryInfo(
        query=q,
        alias_to_relation={"c": "customers", "o": "orders"},
        referenced_columns={"customers": {"id"}, "orders": {"customer_id"}},
        default_plan_hash="hash_default",
        default_plan_summary={"node_type": "Hash Join"},
        default_plan_truncated=False,
        default_baseline_ms=10.0,
    )


def test_reward_math_tie_band_clipping_and_timeout() -> None:
    assert compute_candidate_reward("MEASURED", 1.04) == (0.0, True)
    assert compute_candidate_reward("MEASURED", 0.96) == (0.0, True)

    rew_win, tie_win = compute_candidate_reward("MEASURED", 2.0)
    assert tie_win is False
    assert rew_win == pytest.approx(math.log(2.0))

    rew_clip_hi, _ = compute_candidate_reward("MEASURED", 50.0)
    assert rew_clip_hi == pytest.approx(math.log(10.0))

    rew_clip_lo, _ = compute_candidate_reward("MEASURED", 0.01)
    assert rew_clip_lo == pytest.approx(math.log(0.1))

    rew_to, tie_to = compute_candidate_reward("TIMED_OUT", None)
    assert tie_to is False
    assert rew_to == pytest.approx(TIMED_OUT_REWARD)


@pytest.mark.asyncio
async def test_controller_budget_slots_finish_and_single_emission() -> None:
    # 1 SYNTAX_ERROR, 1 DEFAULT_EQUIVALENT (neither consumes timed slot),
    # 5 MEASURED/TIMED_OUT (consume all 5 slots), then 6th timed attempt -> rejected
    fake_results = [
        TimingEvaluationResult(hint_status="SYNTAX_ERROR", eval_status="SKIPPED"),
        TimingEvaluationResult(
            hint_status="APPLIED_ALL", eval_status="DEFAULT_EQUIVALENT"
        ),
        TimingEvaluationResult(
            hint_status="APPLIED_ALL",
            eval_status="MEASURED",
            plan_hash="h1",
            plan_summary={"node_type": "Merge Join"},
            default_median_ms=20.0,
            candidate_median_ms=10.0,
            speedup=2.0,
        ),
        TimingEvaluationResult(
            hint_status="APPLIED_ALL",
            eval_status="MEASURED",
            plan_hash="h2",
            plan_summary={"node_type": "Nested Loop"},
            default_median_ms=20.0,
            candidate_median_ms=19.8,
            speedup=1.01,
            tie_band_hit=True,
        ),
        TimingEvaluationResult(
            hint_status="APPLIED_ALL",
            eval_status="TIMED_OUT",
            plan_hash="h3",
            plan_summary={"node_type": "Nested Loop"},
            speedup=0.1,
        ),
        TimingEvaluationResult(
            hint_status="APPLIED_ALL",
            eval_status="MEASURED",
            plan_hash="h4",
            plan_summary={"node_type": "Hash Join"},
            default_median_ms=20.0,
            candidate_median_ms=15.0,
            speedup=1.33,
        ),
        TimingEvaluationResult(
            hint_status="APPLIED_ALL",
            eval_status="MEASURED",
            plan_hash="h5",
            plan_summary={"node_type": "Merge Join"},
            default_median_ms=20.0,
            candidate_median_ms=12.0,
            speedup=1.66,
        ),
        TimingEvaluationResult(
            hint_status="APPLIED_ALL",
            eval_status="MEASURED",
            plan_hash="h6",
            plan_summary={"node_type": "Merge Join"},
            default_median_ms=20.0,
            candidate_median_ms=8.0,
            speedup=2.5,
        ),
    ]
    ctrl = QorlEpisodeController(_FakeBackend(fake_results), session_id="s1")
    ctrl.reset(_sample_query_info(), episode_id="ep1", run_id="r1")

    r_syn = await ctrl.evaluate_candidate({"leading": ["c", "o"]})
    assert r_syn.schema_version == SCHEMA_VERSION
    assert r_syn.hint_status == "SYNTAX_ERROR"
    assert ctrl.timed_candidates_used == 0

    r_def = await ctrl.evaluate_candidate({"leading": ["c", "o"]})
    assert r_def.eval_status == "DEFAULT_EQUIVALENT"
    assert ctrl.timed_candidates_used == 0

    # Submitting DEFAULT_EQUIVALENT to finish() is a non-terminal error
    bad_fin = ctrl.finish(r_def.candidate_id)
    assert bad_fin.ok is False
    assert bad_fin.done is False
    assert ctrl.done is False

    measured_ids = []
    for _ in range(5):
        r = await ctrl.evaluate_candidate({"leading": ["c", "o"]})
        measured_ids.append(r.candidate_id)
    assert ctrl.timed_candidates_used == 5

    # 6th timed attempt returns non-terminal error and does not increment timed_candidates_used
    r6 = await ctrl.evaluate_candidate({"leading": ["c", "o"]})
    assert r6.ok is False
    assert "budget exhausted" in (r6.error or "").lower()
    assert ctrl.timed_candidates_used == 5
    assert ctrl.done is False

    # Finish on the first measured candidate (speedup=2.0)
    fin = ctrl.finish(measured_ids[0])
    assert fin.ok is True
    assert fin.done is True
    assert fin.reward == pytest.approx(math.log(2.0))
    assert ctrl.consume_step_reward() == pytest.approx(math.log(2.0))
    assert ctrl.consume_step_reward() is None

    # Subsequent calls short-circuit cleanly
    after = ctrl.keep_default()
    assert after.ok is False
    assert after.error == "Episode already finished"
    assert after.reward is None


def test_controller_truncation_penalty_at_max_turns() -> None:
    ctrl = QorlEpisodeController(_FakeBackend([]), session_id="s2", max_turns=3)
    ctrl.reset(_sample_query_info(), episode_id="ep2")
    ctrl.get_plan(None)
    assert ctrl.done is False
    ctrl.inspect_relation("customers")
    assert ctrl.done is False
    ctrl.inspect_relation("orders")
    assert ctrl.done is True
    assert ctrl.terminal_reason == "max_turns_exceeded"
    assert ctrl.consume_step_reward() == TRUNCATION_PENALTY
    assert ctrl.consume_step_reward() is None


def test_controller_finish_on_timed_out_candidate() -> None:
    fake_results = [
        TimingEvaluationResult(
            hint_status="APPLIED_ALL",
            eval_status="TIMED_OUT",
            plan_hash="h_to",
            plan_summary={"node_type": "Nested Loop"},
            speedup=0.1,
        )
    ]
    ctrl = QorlEpisodeController(_FakeBackend(fake_results), session_id="s3")
    ctrl.reset(_sample_query_info(), episode_id="ep3")
    import asyncio

    ev = asyncio.run(ctrl.evaluate_candidate({"leading": ["c", "o"]}))
    fin = ctrl.finish(ev.candidate_id)
    assert fin.ok is True
    assert fin.done is True
    assert fin.reward == pytest.approx(TIMED_OUT_REWARD)


# ---------------------------------------------------------------------------
# Benchmarks, Profiles & CEB/JOB Topology Disjointness
# ---------------------------------------------------------------------------


def test_profiles_and_small_split_loading() -> None:
    profiles = load_profiles()
    assert set(profiles.keys()) == {"small", "imdb"}
    assert profiles["small"].default_workers == 1
    assert profiles["imdb"].default_workers == 16

    small_queries = load_benchmark_split("small")
    assert len(small_queries) == 6
    assert any(q.query_id == "q6_slow_nestloop" for q in small_queries)


def test_topology_disjointness_and_stratified_ceb_split() -> None:
    q_a = BenchmarkQuery(
        query_id="ceb_1a_1",
        sql="SELECT * FROM title t1 JOIN movie_info mi ON t1.id = mi.movie_id",
        split="ceb_train",
        template="1a",
    )
    q_b = BenchmarkQuery(
        query_id="job_1a",
        sql="SELECT * FROM title t JOIN movie_info m ON t.id = m.movie_id",
        split="job",
    )
    q_c = BenchmarkQuery(
        query_id="job_2a",
        sql=(
            "SELECT * FROM title t "
            "JOIN cast_info ci ON t.id = ci.movie_id "
            "JOIN name n ON ci.person_id = n.id"
        ),
        split="job",
    )

    # Alias-independent topology equality
    assert extract_join_topology(q_a.sql) == extract_join_topology(q_b.sql)
    assert extract_join_topology(q_a.sql) != extract_join_topology(q_c.sql)

    assert_ceb_job_disjoint([q_a], [q_c])
    with pytest.raises(TopologyOverlapError):
        assert_ceb_job_disjoint([q_a], [q_b])

    # Stratified split determinism across templates
    synthetic_ceb = [
        BenchmarkQuery(
            query_id=f"{tmpl}_{idx:03d}",
            sql="SELECT * FROM customers c JOIN orders o ON c.id = o.customer_id",
            split="ceb_train",
            template=tmpl,
        )
        for tmpl in ("1a", "2a", "3a", "4a")
        for idx in range(100)
    ]
    tr1, va1 = stratified_ceb_split(synthetic_ceb, val_size=40, seed=42)
    tr2, va2 = stratified_ceb_split(synthetic_ceb, val_size=40, seed=42)
    assert [q.query_id for q in tr1] == [q.query_id for q in tr2]
    assert [q.query_id for q in va1] == [q.query_id for q in va2]
    assert len(va1) == 40
    assert len(tr1) == 360
    assert {q.template for q in va1} == {"1a", "2a", "3a", "4a"}
