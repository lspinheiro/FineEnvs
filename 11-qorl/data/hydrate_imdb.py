#!/usr/bin/env python3
"""Idempotent external IMDb + CEB/JOB hydrator for QORL (`imdb` profile)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import queue
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_QORL_ROOT = str(Path(__file__).resolve().parents[1] / "envs" / "qorl")
if _QORL_ROOT not in sys.path:
    sys.path.append(_QORL_ROOT)

from core.benchmarks import (  # noqa: E402
    assert_ceb_job_disjoint,
    load_benchmark_split,
    load_profiles,
)
from core.pg_engine import extract_execution_time_ms  # noqa: E402
from core.schema import (  # noqa: E402
    SCHEMA_VERSION,
    BenchmarkQuery,
    DatasetProfile,
    HydratedManifest,
)

DEFAULT_IMDB_URL = "https://event.cwi.nl/da/job/imdb.tgz"
DEFAULT_JOB_REPO = (
    "https://github.com/gregrahn/join-order-benchmark/archive/"
    "a39603662e023e449cb2121997a5034df9e02ebf.tar.gz"
)
DEFAULT_CEB_REPO = (
    "https://github.com/learnedsystems/ceb/archive/"
    "9eaaadbdeaba6ae48cbf80b39602b483525ddcf7.tar.gz"
)
DEFAULT_CEB_QUERIES_URL = (
    "https://github.com/RyanMarcus/imdb_pg_dataset/archive/"
    "1f39e9aa85ee64249f60bfa59543e8707b228644.tar.gz"
)
DEFAULT_CEB_SUBDIR = "ceb-imdb-3k"

MIN_FREE_DISK_GB = 25.0
DEFAULT_STATISTICS_TARGET = 100
BASELINE_TIMEOUT_MS = 30000
JOB_QUERY_RE = re.compile(r"^[0-9]+[a-z]\.sql$", re.IGNORECASE)

IMDB_TABLES: tuple[str, ...] = (
    "aka_name",
    "aka_title",
    "cast_info",
    "char_name",
    "comp_cast_type",
    "company_name",
    "company_type",
    "complete_cast",
    "info_type",
    "keyword",
    "kind_type",
    "link_type",
    "movie_companies",
    "movie_info",
    "movie_info_idx",
    "movie_keyword",
    "movie_link",
    "name",
    "person_info",
    "role_type",
    "title",
)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 1 MiB chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_sha256(path: Path, expected_sha256: str | None, *, label: str) -> str:
    """Verify file SHA-256 against expected digest (when expected is non-empty)."""
    actual = compute_file_sha256(path)
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        raise RuntimeError(
            f"SHA-256 mismatch for {label} ({path}): "
            f"expected {expected_sha256}, got {actual}"
        )
    return actual


def check_free_disk_gb(target_dir: Path, min_gb: float = MIN_FREE_DISK_GB) -> float:
    """Verify target filesystem has at least `min_gb` GiB free disk space."""
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024.0**3)
    if free_gb < min_gb:
        raise RuntimeError(
            f"Insufficient free disk space at {probe}: {free_gb:.1f} GiB < {min_gb:.1f} GiB required"
        )
    return free_gb


def verify_pg_controldata_clean_shutdown(controldata_output: str) -> None:
    """Assert `pg_controldata` reports `Database cluster state: shut down`."""
    for line in controldata_output.splitlines():
        if "database cluster state:" in line.lower():
            state = line.split(":", 1)[1].strip().lower()
            if state == "shut down":
                return
            raise RuntimeError(
                f"PostgreSQL cluster did not shut down cleanly: state={state!r} "
                "(expected 'shut down' so overlayfs workers never trigger WAL recovery copy-up)"
            )
    raise RuntimeError(
        "Could not find 'Database cluster state' in pg_controldata output"
    )


def verify_expected_row_counts(
    actual_counts: dict[str, int],
    expected_counts: dict[str, int],
) -> None:
    """Fail fast if any IMDb table row count diverges from profiles.yaml."""
    mismatches: list[str] = []
    for table, expected in sorted(expected_counts.items()):
        actual = actual_counts.get(table)
        if actual != expected:
            mismatches.append(f"{table}: expected {expected:,}, got {actual}")
    if mismatches:
        raise RuntimeError(
            "IMDb row-count verification failed:\n  - " + "\n  - ".join(mismatches)
        )


def build_hydrated_manifest(
    *,
    scale: str,
    pg_version: str,
    pg_hint_plan_version: str,
    archive_sha256: dict[str, str],
    row_counts: dict[str, int],
    default_baseline_ms: dict[str, float],
    excluded_queries: dict[str, str],
) -> HydratedManifest:
    """Compute deterministic dataset_sha256 and manifest_sha256 and return HydratedManifest."""
    ds_hasher = hashlib.sha256()
    ds_hasher.update(
        json.dumps(
            {"archives": archive_sha256, "row_counts": row_counts},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    dataset_sha256 = ds_hasher.hexdigest()

    mf_hasher = hashlib.sha256()
    mf_hasher.update(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "scale": scale,
                "pg_version": pg_version,
                "pg_hint_plan_version": pg_hint_plan_version,
                "default_statistics_target": DEFAULT_STATISTICS_TARGET,
                "dataset_sha256": dataset_sha256,
                "baseline_query_ids": sorted(default_baseline_ms.keys()),
                "excluded_queries": excluded_queries,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    manifest_sha256 = mf_hasher.hexdigest()

    return HydratedManifest(
        schema_version=SCHEMA_VERSION,
        scale=scale,
        pg_version=pg_version,
        pg_hint_plan_version=pg_hint_plan_version,
        default_statistics_target=DEFAULT_STATISTICS_TARGET,
        dataset_sha256=dataset_sha256,
        manifest_sha256=manifest_sha256,
        default_baseline_ms=default_baseline_ms,
        excluded_queries=excluded_queries,
    )


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh, length=1024 * 1024)
    os.replace(tmp, dest)
    return dest


def _ensure_archive(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None,
    label: str,
    skip_checksum: bool,
) -> str:
    if dest.exists():
        try:
            return verify_sha256(
                dest, None if skip_checksum else expected_sha256, label=label
            )
        except RuntimeError:
            print(f"[download] Cached {dest.name} failed checksum; re-downloading...")
            dest.unlink(missing_ok=True)
    _download_file(url, dest)
    return verify_sha256(dest, None if skip_checksum else expected_sha256, label=label)


def _safe_extract_tar(archive: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_resolved / member.name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise RuntimeError(f"Unsafe tar member path: {member.name!r}")
        tf.extractall(dest_resolved)


def _extract_job_assets(job_archive: Path, data_dir: Path) -> tuple[Path, Path]:
    """Extract schema.sql, fkindexes.sql, and 113 JOB SQL queries into <data-dir>/job/."""
    staging = data_dir / "downloads" / "job_extracted"
    if staging.exists():
        shutil.rmtree(staging)
    _safe_extract_tar(job_archive, staging)

    job_dir = data_dir / "job"
    job_dir.mkdir(parents=True, exist_ok=True)
    schema_sql: Path | None = None
    fkindexes_sql: Path | None = None

    for sql_file in sorted(staging.rglob("*.sql")):
        name = sql_file.name.lower()
        if name == "schema.sql":
            schema_sql = data_dir / "schema.sql"
            shutil.copy2(sql_file, schema_sql)
        elif name == "fkindexes.sql":
            fkindexes_sql = data_dir / "fkindexes.sql"
            shutil.copy2(sql_file, fkindexes_sql)
        elif JOB_QUERY_RE.match(sql_file.name):
            shutil.copy2(sql_file, job_dir / sql_file.name)

    if schema_sql is None or fkindexes_sql is None:
        raise RuntimeError(
            "JOB archive missing schema.sql or fkindexes.sql; check --job-repo archive"
        )
    job_count = len(list(job_dir.glob("*.sql")))
    if job_count != 113:
        raise RuntimeError(
            f"Expected 113 JOB queries in {job_dir}, extracted {job_count}"
        )
    return schema_sql, fkindexes_sql


def _extract_ceb_queries(
    *,
    ceb_archive: Path | None,
    ceb_sql_dir: Path | None,
    data_dir: Path,
    ceb_subdir: str | None = DEFAULT_CEB_SUBDIR,
) -> int:
    """Populate <data-dir>/ceb/ with .sql files from either a SQL directory or CEB archive."""
    out_dir = data_dir / "ceb"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    if ceb_sql_dir is not None:
        src_root = ceb_sql_dir.resolve()
        for sql_file in sorted(src_root.rglob("*.sql")):
            rel = sql_file.relative_to(src_root)
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sql_file, dst)
            count += 1
        return count

    if ceb_archive is None:
        return 0

    staging = data_dir / "downloads" / "ceb_queries_extracted"
    if staging.exists():
        shutil.rmtree(staging)
    _safe_extract_tar(ceb_archive, staging)

    search_root = staging
    if ceb_subdir:
        matches = sorted(
            p for p in staging.rglob(ceb_subdir) if p.is_dir() and p.name == ceb_subdir
        )
        if matches:
            search_root = matches[0]

    for sql_file in sorted(search_root.rglob("*.sql")):
        rel = sql_file.relative_to(search_root)
        # Preserve template parent folder name (e.g. 1a/q1.sql)
        dst = out_dir / rel.parent.name / sql_file.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sql_file, dst)
        count += 1

    if count == 0:
        # CEB workload archives store query dicts with `{"sql": ...}` in .pkl files
        for pkl_file in sorted(search_root.rglob("*.pkl")):
            with pkl_file.open("rb") as fh:
                obj = pickle.load(fh)
            sql_text = obj.get("sql") if isinstance(obj, dict) else None
            if isinstance(sql_text, str) and sql_text.strip():
                tmpl = pkl_file.parent.name or "default"
                dst = out_dir / tmpl / f"{pkl_file.stem}.sql"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(sql_text.strip() + "\n", encoding="utf-8")
                count += 1
    return count


def _run_cmd(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if check and res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(
            f"Command {cmd!r} failed with exit code {res.returncode}: {detail}"
        )
    return res


def _wait_for_pg_ready(container_name: str, *, timeout_s: int = 90) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = _run_cmd(
            [
                "docker",
                "exec",
                container_name,
                "pg_isready",
                "-U",
                "postgres",
                "-d",
                "imdb",
            ],
            check=False,
        )
        if res.returncode == 0:
            return
        time.sleep(1.0)
    raise RuntimeError(
        f"PostgreSQL bootstrap container {container_name} did not become ready"
    )


def _psql_exec(
    container_name: str,
    sql: str,
    *,
    user: str = "postgres",
    db: str = "imdb",
    tuples_only: bool = False,
) -> str:
    cmd = [
        "docker",
        "exec",
        container_name,
        "psql",
        "-v",
        "ON_ERROR_STOP=1",
        "-U",
        user,
        "-d",
        db,
    ]
    if tuples_only:
        cmd.extend(["-t", "-A"])
    cmd.extend(["-c", sql])
    res = _run_cmd(cmd)
    return res.stdout.strip()


def _measure_single_query_baseline(
    container_name: str,
    query: BenchmarkQuery,
    *,
    timeout_ms: int = BASELINE_TIMEOUT_MS,
) -> tuple[float | None, str | None]:
    """Measure one query's default_baseline_ms (median of 3 warmed runs) or exclusion reason."""
    runs: list[float] = []
    sql_clean = query.sql.strip().rstrip(";")

    for run_num in range(4):  # 1 warm-up + 3 timed runs
        stmt = (
            "BEGIN TRANSACTION READ ONLY; "
            "SET LOCAL pg_hint_plan.enable_hint = off; "
            f"SET LOCAL statement_timeout = '{timeout_ms}ms'; "
            f"EXPLAIN (ANALYZE, TIMING OFF, SUMMARY ON, FORMAT JSON) {sql_clean}; "
            "ROLLBACK;"
        )
        res = _run_cmd(
            [
                "docker",
                "exec",
                container_name,
                "psql",
                "-v",
                "ON_ERROR_STOP=1",
                "-t",
                "-A",
                "-U",
                "qorl_ro",
                "-d",
                "imdb",
                "-c",
                stmt,
            ],
            check=False,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout).strip()
            err_low = err.lower()
            if "statement timeout" in err_low:
                return None, f"default_timeout_gt_{timeout_ms}ms"
            if "temp_file_limit" in err_low:
                return None, "default_temp_spill_gt_512mb"
            return None, f"default_error: {err[:160]}"

        # PostgreSQL EXPLAIN (FORMAT JSON) emits a pretty-printed multiline JSON array.
        raw = res.stdout
        lo, hi = raw.find("["), raw.rfind("]")
        if lo == -1 or hi <= lo:
            return None, f"default_invalid_explain_json: {raw.strip()[:160]}"
        explain_json = json.loads(raw[lo : hi + 1])

        if run_num >= 1:
            runs.append(extract_execution_time_ms(explain_json))

    return (round(float(statistics.median(runs)), 3) if runs else None), None


def _measure_query_baselines(
    container_name: str,
    queries: list[BenchmarkQuery],
    *,
    timeout_ms: int = BASELINE_TIMEOUT_MS,
) -> tuple[dict[str, float], dict[str, str]]:
    """Measure per-query default_baseline_ms (median of 3 warmed runs) and flag exclusions."""
    baselines: dict[str, float] = {}
    excluded: dict[str, str] = {}
    t0 = time.monotonic()

    for idx, query in enumerate(queries, start=1):
        median_ms, failed_reason = _measure_single_query_baseline(
            container_name, query, timeout_ms=timeout_ms
        )
        if failed_reason is not None:
            excluded[query.query_id] = failed_reason
        elif median_ms is not None:
            baselines[query.query_id] = median_ms

        if idx % 50 == 0 or idx == len(queries):
            elapsed = max(0.001, time.monotonic() - t0)
            rate = idx / (elapsed / 60.0)
            print(
                f"[baseline] Measured {idx}/{len(queries)} queries "
                f"(valid={len(baselines)}, excluded={len(excluded)}, "
                f"rate={rate:.1f}/min)"
            )

    return baselines, excluded


def _read_online_cpus() -> list[int]:
    """Return sorted list of online Linux CPU IDs (supports 0-N and even-stride 0,2,4,...)."""
    online_path = Path("/sys/devices/system/cpu/online")
    if not online_path.exists():
        return list(range(os.cpu_count() or 1))
    spec = online_path.read_text(encoding="utf-8").strip()
    cpus: list[int] = []
    for part in spec.split(","):
        token = part.strip()
        if "-" in token:
            lo, hi = (int(x) for x in token.split("-", 1))
            cpus.extend(range(lo, hi + 1))
        elif token:
            cpus.append(int(token))
    return cpus


def _load_baseline_progress(
    progress_path: Path, valid_ids: set[str]
) -> tuple[dict[str, float], dict[str, str]]:
    if not progress_path.exists():
        return {}, {}
    try:
        raw = json.loads(progress_path.read_text(encoding="utf-8"))
        baselines = {
            k: float(v)
            for k, v in (raw.get("baselines") or {}).items()
            if k in valid_ids
        }
        excluded = {
            k: str(v)
            for k, v in (raw.get("excluded") or {}).items()
            if k in valid_ids and k not in baselines
        }
        return baselines, excluded
    except (OSError, ValueError, TypeError):
        return {}, {}


def _save_baseline_progress(
    progress_path: Path, baselines: dict[str, float], excluded: dict[str, str]
) -> None:
    tmp = progress_path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"baselines": baselines, "excluded": excluded}) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, progress_path)


def _measure_query_baselines_parallel(
    *,
    pgdata_dir: Path,
    pg_image: str,
    queries: list[BenchmarkQuery],
    workers: int,
    cores_per_worker: int = 4,
    timeout_ms: int = BASELINE_TIMEOUT_MS,
) -> tuple[dict[str, float], dict[str, str]]:
    """Measure baselines in parallel across N isolated XFS-reflink + cpuset PostgreSQL workers."""
    data_dir = pgdata_dir.parent
    data_scripts_dir = str(Path(__file__).resolve().parent)
    if data_scripts_dir not in sys.path:
        sys.path.insert(0, data_scripts_dir)
    from render_pool import provision_overlayfs_mounts, unmount_overlayfs_mounts

    online_cpus = _read_online_cpus()
    os_reserve = 4 if len(online_cpus) >= 4 + workers * cores_per_worker else 0
    if len(online_cpus) < os_reserve + workers * cores_per_worker:
        raise RuntimeError(
            f"Need at least {workers * cores_per_worker} online CPUs for "
            f"--baseline-workers={workers} x {cores_per_worker} cores; found {len(online_cpus)}."
        )

    containers: list[str] = []
    pid = os.getpid()

    try:
        worker_pgdatas = provision_overlayfs_mounts(data_dir, workers, dry_run=False)
        for idx, worker_pgdata in enumerate(worker_pgdatas, start=1):
            cpu_slice = online_cpus[
                os_reserve + (idx - 1) * cores_per_worker : os_reserve
                + idx * cores_per_worker
            ]
            cpuset = ",".join(str(c) for c in cpu_slice)
            cname = f"qorl-imdb-baseline-{pid}-{idx}"
            _run_cmd(
                [
                    "docker",
                    "run",
                    "-d",
                    "--name",
                    cname,
                    "--cpuset-cpus",
                    cpuset,
                    "--shm-size=2g",
                    "--tmpfs",
                    "/var/lib/postgresql/data/base/pgsql_tmp:rw,size=2g,uid=999,gid=999,mode=0700",
                    "-v",
                    f"{worker_pgdata}:/var/lib/postgresql/data:rw",
                    pg_image,
                    "postgres",
                    "-c",
                    "config_file=/etc/postgresql/postgresql.conf",
                    "-c",
                    "shared_buffers=1GB",
                    "-c",
                    "default_transaction_read_only=on",
                    "-c",
                    "autovacuum=off",
                ]
            )
            containers.append(cname)

        for cname in containers:
            _wait_for_pg_ready(cname)
        print(
            f"[baseline] {workers} isolated CoW workers ready "
            f"({cores_per_worker} CPUs/worker, shared_buffers=1GB); "
            f"measuring {len(queries)} queries..."
        )

        progress_path = data_dir / ".baseline_progress.json"
        valid_ids = {q.query_id for q in queries}
        baselines, excluded = _load_baseline_progress(progress_path, valid_ids)
        already_done = set(baselines.keys()) | set(excluded.keys())
        remaining = [q for q in queries if q.query_id not in already_done]
        if already_done:
            print(
                f"[baseline] Resuming from {progress_path}: "
                f"{len(already_done)}/{len(queries)} already measured, "
                f"{len(remaining)} remaining."
            )

        work_q: queue.Queue[BenchmarkQuery] = queue.Queue()
        for q in remaining:
            work_q.put(q)

        done_count = len(already_done)
        newly_done = 0
        lock = threading.Lock()
        t0 = time.monotonic()

        def _worker_loop(cname: str) -> None:
            nonlocal done_count, newly_done
            while True:
                try:
                    q = work_q.get_nowait()
                except queue.Empty:
                    return
                try:
                    median_ms, failed_reason = _measure_single_query_baseline(
                        cname, q, timeout_ms=timeout_ms
                    )
                    with lock:
                        if failed_reason is not None:
                            excluded[q.query_id] = failed_reason
                        elif median_ms is not None:
                            baselines[q.query_id] = median_ms
                        done_count += 1
                        newly_done += 1
                        if done_count % 50 == 0 or done_count == len(queries):
                            _save_baseline_progress(progress_path, baselines, excluded)
                            elapsed = max(0.001, time.monotonic() - t0)
                            rate = newly_done / (elapsed / 60.0)
                            print(
                                f"[baseline] Measured {done_count}/{len(queries)} queries "
                                f"(valid={len(baselines)}, excluded={len(excluded)}, "
                                f"rate={rate:.1f}/min)"
                            )
                finally:
                    work_q.task_done()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_worker_loop, cname) for cname in containers]
            for fut in futs:
                fut.result()

        _save_baseline_progress(progress_path, baselines, excluded)
        return baselines, excluded
    finally:
        for cname in containers:
            _run_cmd(["docker", "rm", "-f", cname], check=False)
        unmount_overlayfs_mounts(data_dir, workers)


def hydrate_imdb(
    *,
    data_dir: Path,
    profile: DatasetProfile,
    imdb_url: str,
    job_repo_url: str,
    ceb_repo_url: str,
    ceb_queries_url: str | None,
    ceb_sql_dir: Path | None,
    ceb_subdir: str | None = DEFAULT_CEB_SUBDIR,
    pg_image: str,
    min_free_gb: float,
    skip_checksum: bool,
    force: bool,
    dry_run: bool,
    reuse_pgdata: bool = False,
    baseline_workers: int = 1,
    cores_per_worker: int = 4,
) -> HydratedManifest | None:
    """Execute the full idempotent IMDb hydration, verification, and manifest generation."""
    data_dir = data_dir.resolve()
    manifest_path = data_dir / ".hydrated_manifest.json"
    if manifest_path.exists() and not force:
        existing = HydratedManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        print(
            f"[hydrate] Already hydrated at {manifest_path} "
            f"(manifest_sha256={existing.manifest_sha256[:12]}). Use --force to re-hydrate."
        )
        return existing

    free_gb = check_free_disk_gb(data_dir, min_gb=min_free_gb)
    print(f"[check] Free disk space OK: {free_gb:.1f} GiB >= {min_free_gb:.1f} GiB")

    if dry_run:
        print(
            "[dry-run] Would hydrate IMDb into "
            f"{data_dir} using image={pg_image}, imdb_url={imdb_url}"
        )
        return None

    data_dir.mkdir(parents=True, exist_ok=True)
    src_profiles = Path(__file__).resolve().parent / "profiles.yaml"
    dst_profiles = data_dir / "profiles.yaml"
    if src_profiles.exists() and src_profiles.resolve() != dst_profiles.resolve():
        shutil.copy2(src_profiles, dst_profiles)

    downloads_dir = data_dir / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)

    verified_sha256: dict[str, str] = {}
    imdb_tgz = downloads_dir / "imdb.tgz"
    job_tgz = downloads_dir / "job.tar.gz"
    ceb_tgz = downloads_dir / "ceb.tar.gz"

    verified_sha256["imdb_tgz"] = _ensure_archive(
        imdb_url,
        imdb_tgz,
        expected_sha256=profile.archive_sha256.get("imdb_tgz"),
        label="imdb.tgz",
        skip_checksum=skip_checksum,
    )
    verified_sha256["job_archive"] = _ensure_archive(
        job_repo_url,
        job_tgz,
        expected_sha256=profile.archive_sha256.get("job_archive"),
        label="job_archive",
        skip_checksum=skip_checksum,
    )
    verified_sha256["ceb_archive"] = _ensure_archive(
        ceb_repo_url,
        ceb_tgz,
        expected_sha256=profile.archive_sha256.get("ceb_archive"),
        label="ceb_archive",
        skip_checksum=skip_checksum,
    )

    schema_sql, fkindexes_sql = _extract_job_assets(job_tgz, data_dir)

    ceb_queries_archive: Path | None = None
    if ceb_sql_dir is None and ceb_queries_url:
        ceb_queries_archive = downloads_dir / "ceb_queries.tar.gz"
        verified_sha256["ceb_queries"] = _ensure_archive(
            ceb_queries_url,
            ceb_queries_archive,
            expected_sha256=profile.archive_sha256.get("ceb_queries"),
            label="ceb_queries",
            skip_checksum=skip_checksum,
        )

    ceb_count = _extract_ceb_queries(
        ceb_archive=ceb_queries_archive or ceb_tgz,
        ceb_sql_dir=ceb_sql_dir,
        data_dir=data_dir,
        ceb_subdir=ceb_subdir,
    )
    print(f"[queries] Extracted 113 JOB queries and {ceb_count} CEB queries")

    job_queries = load_benchmark_split("job", data_dir=data_dir, check_disjoint=False)
    ceb_queries: list[BenchmarkQuery] = []
    if ceb_count > 0:
        ceb_train = load_benchmark_split(
            "ceb_train", data_dir=data_dir, check_disjoint=False
        )
        ceb_val = load_benchmark_split(
            "ceb_val", data_dir=data_dir, check_disjoint=False
        )
        ceb_queries = [*ceb_train, *ceb_val]
        assert_ceb_job_disjoint(ceb_queries, job_queries)
        print("[queries] Verified zero CEB/JOB join-topology overlap")

    csv_dir = downloads_dir / "imdb_csv"
    if not (csv_dir / "title.csv").exists():
        print(f"[extract] Extracting {imdb_tgz} -> {csv_dir}")
        _safe_extract_tar(imdb_tgz, csv_dir)

    pgdata_dir = data_dir / "pgdata"
    reusing = reuse_pgdata and (pgdata_dir / "PG_VERSION").exists()
    if not reusing:
        if pgdata_dir.exists():
            shutil.rmtree(pgdata_dir)
        pgdata_dir.mkdir(parents=True, exist_ok=True)
    else:
        print(f"[postgres] Reusing existing PGDATA at {pgdata_dir}...")

    container_name = f"qorl-imdb-hydrate-{os.getpid()}"
    try:
        print(f"[postgres] Starting pinned bootstrap container ({pg_image})...")
        _run_cmd(
            [
                "docker",
                "run",
                "-d",
                "--shm-size=4g",
                "--name",
                container_name,
                "-e",
                "POSTGRES_DB=imdb",
                "-e",
                "POSTGRES_USER=postgres",
                "-e",
                "POSTGRES_PASSWORD=postgres",
                "-e",
                "PGOPTIONS=-c default_transaction_read_only=off",
                "-v",
                f"{pgdata_dir}:/var/lib/postgresql/data:rw",
                "-v",
                f"{csv_dir}:/csv:ro",
                "-v",
                f"{schema_sql}:/work/schema.sql:ro",
                "-v",
                f"{fkindexes_sql}:/work/fkindexes.sql:ro",
                pg_image,
                "postgres",
                "-c",
                "config_file=/etc/postgresql/postgresql.conf",
                "-c",
                "default_transaction_read_only=off",
                "-c",
                "shared_buffers=2GB",
                "-c",
                "maintenance_work_mem=2GB",
                "-c",
                "max_wal_size=4GB",
                "-c",
                f"default_statistics_target={DEFAULT_STATISTICS_TARGET}",
            ]
        )
        _wait_for_pg_ready(container_name)

        if not reusing:
            print(
                "[postgres] Creating schema, pg_hint_plan extension, and qorl_ro role..."
            )
            _psql_exec(
                container_name,
                "CREATE EXTENSION IF NOT EXISTS pg_hint_plan; "
                "DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'qorl_ro') "
                "THEN CREATE ROLE qorl_ro LOGIN PASSWORD 'qorl_ro'; END IF; END $$; "
                "ALTER ROLE qorl_ro SET default_transaction_read_only = on;",
            )
            _run_cmd(
                [
                    "docker",
                    "exec",
                    container_name,
                    "psql",
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-U",
                    "postgres",
                    "-d",
                    "imdb",
                    "-f",
                    "/work/schema.sql",
                ]
            )

            print("[postgres] Bulk loading 21 IMDb CSV tables...")
            for table in IMDB_TABLES:
                _psql_exec(
                    container_name,
                    f"COPY {table} FROM '/csv/{table}.csv' WITH (FORMAT csv, ESCAPE '\\');",
                )

            print(
                "[postgres] Creating deterministic FK indexes and granting read-only access..."
            )
            _run_cmd(
                [
                    "docker",
                    "exec",
                    container_name,
                    "psql",
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-U",
                    "postgres",
                    "-d",
                    "imdb",
                    "-f",
                    "/work/fkindexes.sql",
                ]
            )
            _psql_exec(
                container_name,
                "GRANT USAGE ON SCHEMA public TO qorl_ro; "
                "GRANT SELECT ON ALL TABLES IN SCHEMA public TO qorl_ro;",
            )

        print("[postgres] Verifying row counts across all 21 IMDb tables...")
        actual_counts: dict[str, int] = {}
        for table in IMDB_TABLES:
            raw_cnt = _psql_exec(
                container_name, f"SELECT count(*) FROM {table};", tuples_only=True
            )
            actual_counts[table] = int(raw_cnt)
        if profile.expected_row_counts:
            verify_expected_row_counts(actual_counts, profile.expected_row_counts)

        if not reusing:
            print("[postgres] Running VACUUM FREEZE ANALYZE and CHECKPOINT...")
            _psql_exec(
                container_name,
                f"ALTER DATABASE imdb SET default_statistics_target = {DEFAULT_STATISTICS_TARGET};",
            )
            _psql_exec(container_name, "VACUUM FREEZE ANALYZE;")
            _psql_exec(container_name, "CHECKPOINT;")

        pg_version = _psql_exec(
            container_name, "SHOW server_version;", tuples_only=True
        )
        pg_hint_ver = _psql_exec(
            container_name,
            "SELECT extversion FROM pg_extension WHERE extname = 'pg_hint_plan';",
            tuples_only=True,
        )

        all_queries = [*job_queries, *ceb_queries]
        baselines: dict[str, float] = {}
        excluded: dict[str, str] = {}
        if baseline_workers <= 1:
            print(
                f"[baseline] Measuring default_baseline_ms across {len(all_queries)} queries..."
            )
            baselines, excluded = _measure_query_baselines(container_name, all_queries)

        _psql_exec(container_name, "CHECKPOINT;")
        print("[postgres] Performing clean shutdown...")
        _run_cmd(["docker", "stop", "-t", "60", container_name])
    finally:
        _run_cmd(["docker", "rm", "-f", container_name], check=False)

    ctrl = _run_cmd(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{pgdata_dir}:/pgdata:ro",
            pg_image,
            "pg_controldata",
            "/pgdata",
        ]
    )
    verify_pg_controldata_clean_shutdown(ctrl.stdout)
    print("[check] pg_controldata confirmed: Database cluster state: shut down")

    if baseline_workers > 1:
        baselines, excluded = _measure_query_baselines_parallel(
            pgdata_dir=pgdata_dir,
            pg_image=pg_image,
            queries=all_queries,
            workers=baseline_workers,
            cores_per_worker=cores_per_worker,
        )

    manifest = build_hydrated_manifest(
        scale="imdb",
        pg_version=pg_version,
        pg_hint_plan_version=pg_hint_ver or profile.pg_hint_plan_tag,
        archive_sha256=verified_sha256,
        row_counts=actual_counts,
        default_baseline_ms=baselines,
        excluded_queries=excluded,
    )

    fd, tmp_name = tempfile.mkstemp(
        dir=data_dir, prefix=".hydrated_manifest.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(manifest.model_dump_json(indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, manifest_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    (data_dir / ".baseline_progress.json").unlink(missing_ok=True)

    print(
        f"[done] Wrote {manifest_path} "
        f"(manifest_sha256={manifest.manifest_sha256[:12]}, "
        f"baselines={len(baselines)}, excluded={len(excluded)})"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hydrate full 8.5 GB IMDb + CEB/JOB into a frozen PostgreSQL 16 PGDATA."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Target host directory for hydrated PGDATA, queries, and .hydrated_manifest.json.",
    )
    parser.add_argument(
        "--imdb-url", default=DEFAULT_IMDB_URL, help="Override IMDb imdb.tgz URL."
    )
    parser.add_argument(
        "--job-repo",
        default=DEFAULT_JOB_REPO,
        help="Override gregrahn/join-order-benchmark archive URL.",
    )
    parser.add_argument(
        "--ceb-repo",
        default=DEFAULT_CEB_REPO,
        help="Override learnedsystems/ceb repository archive URL.",
    )
    parser.add_argument(
        "--ceb-queries-url",
        default=DEFAULT_CEB_QUERIES_URL,
        help="Override CEB IMDb SQL/workload archive URL (pass empty string to skip).",
    )
    parser.add_argument(
        "--ceb-sql-dir",
        type=Path,
        default=None,
        help="Optional local directory of CEB .sql files (skips downloading --ceb-queries-url).",
    )
    parser.add_argument(
        "--ceb-subdir",
        default=DEFAULT_CEB_SUBDIR,
        help=(
            "Subdirectory inside the CEB queries archive to extract "
            f"(default: {DEFAULT_CEB_SUBDIR}; pass 'ceb-imdb-13k' for the full 13,646-query set)."
        ),
    )
    parser.add_argument(
        "--pg-image",
        default="qorl-postgres",
        help="Pinned PostgreSQL 16 + pg_hint_plan Docker image tag.",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=MIN_FREE_DISK_GB,
        help="Minimum free disk space in GiB required before hydration (default: 25).",
    )
    parser.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Skip SHA-256 verification against profiles.yaml (for custom mirrors).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-hydrate even if .hydrated_manifest.json already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate free disk space and profile config without downloading or loading.",
    )
    parser.add_argument(
        "--reuse-pgdata",
        action="store_true",
        help="Reuse an already loaded/vacuumed PGDATA directory (verifies row counts and runs baselines).",
    )
    parser.add_argument(
        "--baseline-workers",
        type=int,
        default=1,
        help="Number of isolated overlayfs PostgreSQL workers for parallel baseline measurement (default: 1).",
    )
    parser.add_argument(
        "--cores-per-worker",
        type=int,
        default=4,
        help="Physical CPU cores pinned per parallel baseline worker when --baseline-workers > 1 (default: 4).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    profiles = load_profiles()
    profile = profiles["imdb"]
    hydrate_imdb(
        data_dir=args.data_dir,
        profile=profile,
        imdb_url=args.imdb_url,
        job_repo_url=args.job_repo,
        ceb_repo_url=args.ceb_repo,
        ceb_queries_url=args.ceb_queries_url or None,
        ceb_sql_dir=args.ceb_sql_dir,
        ceb_subdir=args.ceb_subdir or None,
        pg_image=args.pg_image,
        min_free_gb=args.min_free_gb,
        skip_checksum=args.skip_checksum,
        force=args.force,
        dry_run=args.dry_run,
        reuse_pgdata=args.reuse_pgdata,
        baseline_workers=args.baseline_workers,
        cores_per_worker=args.cores_per_worker,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
