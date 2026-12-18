"""Benchmark loaders (`small`, `ceb_train`, `ceb_val`, `job`) and sqlglot topology checks."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import sqlglot
import yaml
from sqlglot import exp

from .schema import BenchmarkQuery, DatasetProfile, ScaleName, SplitName


def _default_data_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data"
        if (candidate / "profiles.yaml").exists():
            return candidate
    return here.parents[min(3, len(here.parents) - 1)] / "data"


DEFAULT_DATA_DIR = _default_data_dir()
CEB_VAL_SIZE = 200
CEB_SPLIT_SEED = 42


class TopologyOverlapError(ValueError):
    """Raised when CEB training/validation and JOB evaluation share a join topology."""


@dataclass(frozen=True)
class JoinTopology:
    """Alias-independent canonical join-graph signature for a SQL query."""

    relations: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]

    @property
    def key(self) -> str:
        rel_part = ",".join(self.relations)
        edge_part = ";".join(f"{left}--{right}" for left, right in self.edges)
        return f"rels=[{rel_part}]|edges=[{edge_part}]"


def load_profiles(profiles_path: Path | None = None) -> dict[ScaleName, DatasetProfile]:
    """Load declarative `small` and `imdb` profiles from data/profiles.yaml."""
    path = profiles_path or (DEFAULT_DATA_DIR / "profiles.yaml")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "profiles" not in raw:
        raise ValueError(
            f"Invalid profiles file (missing top-level 'profiles'): {path}"
        )
    profiles: dict[ScaleName, DatasetProfile] = {}
    for name, cfg in raw["profiles"].items():
        profile = DatasetProfile.model_validate({"name": name, **cfg})
        profiles[profile.name] = profile
    return profiles


def extract_sql_aliases(sql: str) -> dict[str, str]:
    """Extract `{alias: base_relation}` from SQL using sqlglot's PostgreSQL parser."""
    parsed = sqlglot.parse_one(sql, read="postgres")
    cte_names = {
        cte.alias_or_name.lower()
        for cte in parsed.find_all(exp.CTE)
        if cte.alias_or_name
    }
    aliases: dict[str, str] = {}
    for table in parsed.find_all(exp.Table):
        rel = table.name.lower()
        if not rel or rel in cte_names:
            continue
        alias = (table.alias or table.name).lower()
        aliases[alias] = rel
    return aliases


def extract_referenced_columns(
    sql: str, alias_to_relation: dict[str, str]
) -> dict[str, set[str]]:
    """Extract `{base_relation: {column_name, ...}}` referenced in a SQL statement."""
    parsed = sqlglot.parse_one(sql, read="postgres")
    refs: dict[str, set[str]] = defaultdict(set)
    for col in parsed.find_all(exp.Column):
        col_name = col.name.lower()
        if not col_name or col_name == "*":
            continue
        qualifier = col.table.lower() if col.table else ""
        if qualifier and qualifier in alias_to_relation:
            refs[alias_to_relation[qualifier]].add(col_name)
        elif not qualifier and len(set(alias_to_relation.values())) == 1:
            only_rel = next(iter(alias_to_relation.values()))
            refs[only_rel].add(col_name)
    return dict(refs)


def extract_join_topology(sql: str) -> JoinTopology:
    """Compute an alias-independent join-graph signature via sqlglot AST inspection."""
    parsed = sqlglot.parse_one(sql, read="postgres")
    alias_to_rel = extract_sql_aliases(sql)
    relations = tuple(sorted(alias_to_rel.values()))

    edges: set[tuple[str, str]] = set()
    for eq in parsed.find_all(exp.EQ):
        left = eq.left
        right = eq.right
        if not isinstance(left, exp.Column) or not isinstance(right, exp.Column):
            continue
        left_alias = left.table.lower() if left.table else ""
        right_alias = right.table.lower() if right.table else ""
        if not left_alias or not right_alias or left_alias == right_alias:
            continue
        left_rel = alias_to_rel.get(left_alias)
        right_rel = alias_to_rel.get(right_alias)
        if not left_rel or not right_rel:
            continue
        a, b = sorted((left_rel, right_rel))
        edges.add((a, b))

    return JoinTopology(relations=relations, edges=tuple(sorted(edges)))


def assert_ceb_job_disjoint(
    ceb_queries: Sequence[BenchmarkQuery],
    job_queries: Sequence[BenchmarkQuery],
) -> None:
    """Fail fast if any CEB query shares a join topology with any JOB query."""
    job_topologies: dict[str, list[str]] = defaultdict(list)
    for query in job_queries:
        topo = extract_join_topology(query.sql)
        job_topologies[topo.key].append(query.query_id)

    overlaps: list[str] = []
    for query in ceb_queries:
        topo = extract_join_topology(query.sql)
        if topo.key in job_topologies:
            overlaps.append(
                f"{query.query_id} overlaps JOB {job_topologies[topo.key]} ({topo.key})"
            )

    if overlaps:
        sample = "; ".join(overlaps[:5])
        raise TopologyOverlapError(
            f"Detected {len(overlaps)} CEB/JOB join-topology overlap(s): {sample}"
        )


def _infer_ceb_template(query_id: str, path: Path | None = None) -> str:
    """Infer CEB template identifier (e.g., `1a`, `2b`, `11a`) from path or query ID."""
    if (
        path is not None
        and path.parent.name
        and path.parent.name not in {"ceb", "queries"}
    ):
        return path.parent.name
    match = re.match(r"^([0-9]+[a-z]?)", query_id.lower())
    return match.group(1) if match else "default"


def stratified_ceb_split(
    queries: Sequence[BenchmarkQuery],
    *,
    val_size: int = CEB_VAL_SIZE,
    seed: int = CEB_SPLIT_SEED,
) -> tuple[list[BenchmarkQuery], list[BenchmarkQuery]]:
    """Deterministically split CEB queries into (ceb_train, ceb_val) stratified by template."""
    if not queries:
        return [], []

    by_template: dict[str, list[BenchmarkQuery]] = defaultdict(list)
    for query in sorted(queries, key=lambda q: q.query_id):
        template = query.template or _infer_ceb_template(query.query_id)
        by_template[template].append(query)

    rng = random.Random(seed)
    target_val = min(
        val_size, max(1, len(queries) // 5) if len(queries) <= val_size else val_size
    )

    templates = sorted(by_template.keys())
    total = len(queries)
    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for tmpl in templates:
        bucket = by_template[tmpl]
        exact = (len(bucket) / total) * target_val
        base = min(int(exact), max(0, len(bucket) - 1) if len(bucket) > 1 else 0)
        allocations[tmpl] = base
        assigned += base
        remainders.append((exact - base, tmpl))

    for _, tmpl in sorted(remainders, key=lambda item: (-item[0], item[1])):
        if assigned >= target_val:
            break
        bucket = by_template[tmpl]
        max_take = len(bucket) - 1 if len(bucket) > 1 else len(bucket)
        if allocations[tmpl] < max_take:
            allocations[tmpl] += 1
            assigned += 1

    train: list[BenchmarkQuery] = []
    val: list[BenchmarkQuery] = []
    for tmpl in templates:
        bucket = list(by_template[tmpl])
        rng.shuffle(bucket)
        take = allocations[tmpl]
        for query in bucket[:take]:
            val.append(query.model_copy(update={"split": "ceb_val", "template": tmpl}))
        for query in bucket[take:]:
            train.append(
                query.model_copy(update={"split": "ceb_train", "template": tmpl})
            )

    train.sort(key=lambda q: q.query_id)
    val.sort(key=lambda q: q.query_id)
    return train, val


def _load_sql_directory(directory: Path, split: SplitName) -> list[BenchmarkQuery]:
    """Load `.sql` query files recursively from a benchmark directory."""
    if not directory.exists():
        return []
    queries: list[BenchmarkQuery] = []
    for sql_file in sorted(directory.rglob("*.sql")):
        sql_text = sql_file.read_text(encoding="utf-8").strip()
        if not sql_text:
            continue
        rel_id = (
            sql_file.relative_to(directory).with_suffix("").as_posix().replace("/", "_")
        )
        alias_map = extract_sql_aliases(sql_text)
        template = (
            _infer_ceb_template(rel_id, sql_file) if split.startswith("ceb") else ""
        )
        queries.append(
            BenchmarkQuery(
                query_id=rel_id,
                sql=sql_text,
                split=split,
                legal_aliases=sorted(alias_map.keys()),
                relations=sorted(set(alias_map.values())),
                template=template,
            )
        )
    return queries


def _load_small_queries(data_dir: Path) -> list[BenchmarkQuery]:
    """Load the 6 deterministic small fixture queries from small_queries.json."""
    path = data_dir / "small_queries.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    queries: list[BenchmarkQuery] = []
    for item in raw:
        alias_map = extract_sql_aliases(item["sql"])
        declared_aliases = sorted(item.get("legal_aliases") or alias_map.keys())
        queries.append(
            BenchmarkQuery(
                query_id=item["query_id"],
                sql=item["sql"],
                split="small",
                legal_aliases=declared_aliases,
                relations=sorted(set(alias_map.values())),
                description=item.get("description", ""),
            )
        )
    return queries


def _slice_queries(
    queries: list[BenchmarkQuery],
    max_queries: int | None,
    seed: int = CEB_SPLIT_SEED,
) -> list[BenchmarkQuery]:
    if max_queries is None or max_queries >= len(queries):
        return queries
    if max_queries <= 0:
        raise ValueError(f"max_queries must be positive, got {max_queries}")
    indexed = list(queries)
    rng = random.Random(seed)
    rng.shuffle(indexed)
    selected = indexed[:max_queries]
    selected.sort(key=lambda q: q.query_id)
    return selected


def load_benchmark_split(
    split: SplitName,
    *,
    data_dir: Path | None = None,
    max_queries: int | None = None,
    seed: int = CEB_SPLIT_SEED,
    check_disjoint: bool = True,
    excluded_queries: Iterable[str] = (),
) -> list[BenchmarkQuery]:
    """Load queries for `small`, `ceb_train`, `ceb_val`, or `job`."""
    base_dir = data_dir or DEFAULT_DATA_DIR
    excluded = set(excluded_queries)

    if split == "small":
        queries = _load_small_queries(base_dir)
        queries = [q for q in queries if q.query_id not in excluded]
        return _slice_queries(queries, max_queries, seed=seed)

    ceb_dir = base_dir / "ceb"
    job_dir = base_dir / "job"
    job_queries = _load_sql_directory(job_dir, "job")
    ceb_all = _load_sql_directory(ceb_dir, "ceb_train")

    if check_disjoint and ceb_all and job_queries:
        assert_ceb_job_disjoint(ceb_all, job_queries)

    if split == "job":
        if not job_queries:
            raise FileNotFoundError(f"No JOB .sql queries found under {job_dir}")
        filtered = [q for q in job_queries if q.query_id not in excluded]
        return _slice_queries(filtered, max_queries, seed=seed)

    if not ceb_all:
        raise FileNotFoundError(f"No CEB .sql queries found under {ceb_dir}")

    ceb_train, ceb_val = stratified_ceb_split(
        ceb_all, val_size=CEB_VAL_SIZE, seed=CEB_SPLIT_SEED
    )
    selected = ceb_train if split == "ceb_train" else ceb_val
    filtered = [q for q in selected if q.query_id not in excluded]
    return _slice_queries(filtered, max_queries, seed=seed)
