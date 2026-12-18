"""Versioned Pydantic v2 external wire models and configuration contracts for QORL."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"

HintStatus = Literal["APPLIED_ALL", "PARTIAL_IGNORED", "SYNTAX_ERROR", "ERROR_HINT"]
EvalStatus = Literal["MEASURED", "DEFAULT_EQUIVALENT", "TIMED_OUT", "SKIPPED"]
JoinMethod = Literal["HashJoin", "MergeJoin", "NestLoop"]
ScanMethod = Literal["SeqScan", "IndexScan", "IndexOnlyScan", "BitmapScan"]
ScaleName = Literal["small", "imdb"]
SplitName = Literal["small", "ceb_train", "ceb_val", "job"]

IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")


def validate_sql_identifier(value: str, label: str = "identifier") -> str:
    """Validate that a SQL alias or index name contains only safe identifier characters."""
    if not isinstance(value, str) or not IDENTIFIER_RE.match(value):
        raise ValueError(f"Invalid SQL {label}: {value!r}")
    return value


def _collect_leading_leaves(node: Any, *, allow_flat_root: bool = False) -> list[str]:
    """Validate Leading structure and return leaf aliases in left-to-right order.

    Accepts either:
      - A flat top-level list of >= 2 alias strings (undirected Leading(a b c))
      - A strictly binary nested 2-element list [outer, inner] (directional Leading((a (b c))))
    """
    if not isinstance(node, list) or len(node) < 2:
        raise ValueError("leading must be a list with at least 2 elements")

    if allow_flat_root and all(isinstance(item, str) for item in node):
        leaves = [validate_sql_identifier(item, "alias") for item in node]
        return leaves

    if len(node) != 2:
        raise ValueError(
            "Nested leading tree must be strictly binary ([outer, inner] with length 2)"
        )

    leaves: list[str] = []
    for child in node:
        if isinstance(child, str):
            leaves.append(validate_sql_identifier(child, "alias"))
        elif isinstance(child, list):
            leaves.extend(_collect_leading_leaves(child, allow_flat_root=False))
        else:
            raise ValueError(f"Invalid leading tree element: {child!r}")
    return leaves


class JoinMethodDirective(BaseModel):
    """Force a PostgreSQL join operator across two or more relation aliases."""

    model_config = ConfigDict(extra="forbid")

    tables: list[str] = Field(min_length=2)
    method: JoinMethod

    @field_validator("tables")
    @classmethod
    def _validate_tables(cls, value: list[str]) -> list[str]:
        validated = [validate_sql_identifier(alias, "alias") for alias in value]
        if len(set(validated)) != len(validated):
            raise ValueError("join_methods[].tables must contain distinct aliases")
        return validated


class ScanMethodDirective(BaseModel):
    """Force a PostgreSQL scan operator (and optional index) on one relation alias."""

    model_config = ConfigDict(extra="forbid")

    table: str
    method: ScanMethod
    index: str | None = None

    @field_validator("table")
    @classmethod
    def _validate_table(cls, value: str) -> str:
        return validate_sql_identifier(value, "alias")

    @field_validator("index")
    @classmethod
    def _validate_index(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_sql_identifier(value, "index")

    @model_validator(mode="after")
    def _validate_index_for_method(self) -> ScanMethodDirective:
        if self.method == "SeqScan" and self.index is not None:
            raise ValueError(
                "scan_methods[].index is forbidden when method is 'SeqScan'"
            )
        return self


class PlanAction(BaseModel):
    """Structured pg_hint_plan candidate submitted to evaluate_candidate."""

    model_config = ConfigDict(extra="forbid")

    leading: list[Any] | None = None
    join_methods: list[JoinMethodDirective] = Field(default_factory=list)
    scan_methods: list[ScanMethodDirective] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_plan_action(self) -> PlanAction:
        has_leading = self.leading is not None
        if not has_leading and not self.join_methods and not self.scan_methods:
            raise ValueError(
                "PlanAction must specify at least one directive "
                "(leading, join_methods, or scan_methods)"
            )

        if self.leading is not None:
            leaves = _collect_leading_leaves(self.leading, allow_flat_root=True)
            if len(leaves) < 2:
                raise ValueError("leading must contain at least 2 leaf aliases")
            if len(set(leaves)) != len(leaves):
                raise ValueError("leading must contain distinct leaf aliases")

        return self

    def leading_leaves(self) -> list[str]:
        """Return ordered leaf aliases from `leading`, or [] when unset."""
        if self.leading is None:
            return []
        return _collect_leading_leaves(self.leading, allow_flat_root=True)


class InspectRelationResponse(BaseModel):
    """Bounded response envelope for inspect_relation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    ok: bool
    error: str | None = None
    relation: str = ""
    columns: list[dict[str, Any]] = Field(default_factory=list)
    indexes: list[dict[str, Any]] = Field(default_factory=list)
    reltuples: int = 0
    relpages: int = 0


class ColumnStatsResponse(BaseModel):
    """Bounded response envelope for get_column_stats."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    ok: bool
    error: str | None = None
    relation: str = ""
    stats: list[dict[str, Any]] = Field(default_factory=list)


class PlanResponse(BaseModel):
    """Bounded response envelope for get_plan."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    ok: bool
    error: str | None = None
    candidate_id: str | None = None
    plan_hash: str = ""
    plan_summary: dict[str, Any] = Field(default_factory=dict)
    truncated: bool = False


class EvaluateCandidateResponse(BaseModel):
    """Response envelope for evaluate_candidate."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    ok: bool
    error: str | None = None
    candidate_id: str = ""
    hint_status: HintStatus = "SYNTAX_ERROR"
    eval_status: EvalStatus = "SKIPPED"
    plan_summary: dict[str, Any] | None = None
    default_median_ms: float | None = None
    candidate_median_ms: float | None = None
    speedup: float | None = None
    tie_band_hit: bool = False
    default_disp_ratio: float | None = None
    default_adj_gt5pct: bool = False
    diagnostics: list[str] = Field(default_factory=list)


class TerminalActionResponse(BaseModel):
    """Shared response envelope for keep_default and finish."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    ok: bool
    error: str | None = None
    selected_candidate_id: str | None = None
    terminal_reason: str = ""
    reward: float | None = None
    done: bool = True


class DatasetProfile(BaseModel):
    """Declarative scale/dataset profile loaded from data/profiles.yaml."""

    model_config = ConfigDict(extra="forbid")

    name: ScaleName
    db_name: str
    pg_image: str
    pg_hint_plan_tag: str
    shared_buffers: str
    default_workers: int = Field(ge=1)
    timeout_floor_ms: int = Field(default=250, ge=1)
    timeout_cap_ms: int = Field(default=30000, ge=1)
    candidate_wall_budget_s: int = Field(default=90, ge=1)
    lease_wait_cap_s: int = Field(default=60, ge=1)
    max_candidates: int = Field(default=5, ge=1)
    max_turns: int = Field(default=15, ge=1)
    max_mean_fooling_rate: float = Field(default=0.02, ge=0.0, le=1.0)
    max_p90_fooling_rate: float = Field(default=0.02, ge=0.0, le=1.0)
    expected_row_counts: dict[str, int] = Field(default_factory=dict)
    archive_sha256: dict[str, str] = Field(default_factory=dict)


class HydratedManifest(BaseModel):
    """Manifest written by IMDb hydration and validated on OpenEnv server startup."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    scale: str
    pg_version: str
    pg_hint_plan_version: str
    default_statistics_target: int = 100
    dataset_sha256: str
    manifest_sha256: str
    default_baseline_ms: dict[str, float] = Field(default_factory=dict)
    excluded_queries: dict[str, str] = Field(default_factory=dict)


class BenchmarkQuery(BaseModel):
    """In-memory benchmark query specification."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    sql: str
    split: SplitName = "small"
    legal_aliases: list[str] = Field(default_factory=list)
    relations: list[str] = Field(default_factory=list)
    description: str = ""
    template: str = ""
