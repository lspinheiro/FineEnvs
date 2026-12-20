#!/usr/bin/env python3
"""Provision Linux overlayfs PGDATA mounts, pre-warm page cache, and render N-worker Compose."""

from __future__ import annotations

import argparse
import copy
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

_QORL_ROOT = str(Path(__file__).resolve().parents[1] / "envs" / "qorl")
if _QORL_ROOT not in sys.path:
    sys.path.append(_QORL_ROOT)

from core.schema import HydratedManifest  # noqa: E402

DATA_DIR_DEFAULT = Path(__file__).resolve().parent
TEMPLATE_COMPOSE_PATH = DATA_DIR_DEFAULT / "docker-compose.pool.yml"
POSTGRESQL_CONF_PATH = (
    Path(__file__).resolve().parents[1]
    / "envs"
    / "qorl"
    / "openenv"
    / "postgresql.conf"
)

MIN_RAM_HEADROOM_GB = 16.0
CORES_PER_WORKER = 4
POSTGRES_UID = 999
POSTGRES_GID = 999


def parse_mem_available_gb(meminfo_text: str) -> float:
    """Parse MemAvailable (or MemFree fallback) in GiB from /proc/meminfo text."""
    values_kb: dict[str, int] = {}
    for line in meminfo_text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if parts and parts[0].isdigit():
            values_kb[key.strip()] = int(parts[0])
    kb = values_kb.get("MemAvailable") or values_kb.get("MemFree")
    if kb is None:
        raise ValueError("Could not parse MemAvailable from /proc/meminfo")
    return kb / (1024.0 * 1024.0)


def check_ram_headroom_gb(
    min_gb: float = MIN_RAM_HEADROOM_GB,
    *,
    meminfo_path: Path = Path("/proc/meminfo"),
) -> float:
    """Verify host has at least `min_gb` GiB of available RAM headroom."""
    if not meminfo_path.exists():
        raise RuntimeError(
            f"Cannot verify RAM headroom: {meminfo_path} not found (Linux required)"
        )
    avail_gb = parse_mem_available_gb(meminfo_path.read_text(encoding="utf-8"))
    if avail_gb < min_gb:
        raise RuntimeError(
            f"Insufficient RAM headroom: {avail_gb:.1f} GiB available < {min_gb:.1f} GiB required"
        )
    return avail_gb


def check_smt_disabled(
    smt_path: Path = Path("/sys/devices/system/cpu/smt/active"),
) -> bool | None:
    """Return True if SMT is disabled, False if active, or None if unavailable."""
    if not smt_path.exists():
        return None
    val = smt_path.read_text(encoding="utf-8").strip()
    return val == "0"


def check_postgresql_conf_read_only(conf_path: Path = POSTGRESQL_CONF_PATH) -> None:
    """Verify locked postgresql.conf enforces default_transaction_read_only = on and autovacuum = off."""
    text = conf_path.read_text(encoding="utf-8")
    settings: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, val = line.split("=", 1)
        settings[key.strip().lower()] = val.strip().strip("'\"").lower()

    if settings.get("default_transaction_read_only") != "on":
        raise RuntimeError(
            f"{conf_path} must set default_transaction_read_only = on "
            f"(found: {settings.get('default_transaction_read_only')!r})"
        )
    if settings.get("autovacuum") != "off":
        raise RuntimeError(
            f"{conf_path} must set autovacuum = off (found: {settings.get('autovacuum')!r})"
        )


def compute_worker_cpusets(
    workers: int,
    *,
    cpuset_start: int = 4,
    cores_per_worker: int = CORES_PER_WORKER,
    total_cpus: int | None = None,
) -> list[str]:
    """Compute disjoint physical cpuset ranges (`start-end`) for N PostgreSQL workers."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if cpuset_start < 0:
        raise ValueError(f"cpuset_start must be >= 0, got {cpuset_start}")
    if cores_per_worker < 1:
        raise ValueError(f"cores_per_worker must be >= 1, got {cores_per_worker}")

    needed = cpuset_start + workers * cores_per_worker
    avail = total_cpus if total_cpus is not None else (os.cpu_count() or 0)
    if avail < needed:
        raise RuntimeError(
            f"Not enough CPU cores for {workers} workers x {cores_per_worker} cores "
            f"starting at core {cpuset_start}: need {needed} cores, host has {avail}"
        )

    cpusets: list[str] = []
    for idx in range(workers):
        lo = cpuset_start + idx * cores_per_worker
        hi = lo + cores_per_worker - 1
        cpusets.append(f"{lo}-{hi}" if lo != hi else str(lo))
    return cpusets


def _is_mountpoint(path: Path) -> bool:
    if not path.exists():
        return False
    res = subprocess.run(["mountpoint", "-q", str(path)], check=False)
    return res.returncode == 0


def _supports_reflink(directory: Path) -> bool:
    """Return True if `directory` resides on a filesystem supporting cp --reflink=always."""
    probe_src = directory / f".qorl_reflink_src_{os.getpid()}"
    probe_dst = directory / f".qorl_reflink_dst_{os.getpid()}"
    try:
        probe_src.write_bytes(b"qorl")
        res = subprocess.run(
            ["cp", "--reflink=always", str(probe_src), str(probe_dst)],
            check=False,
            capture_output=True,
        )
        return res.returncode == 0
    finally:
        probe_src.unlink(missing_ok=True)
        probe_dst.unlink(missing_ok=True)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _pgdata_stamp(pgdata_dir: Path) -> str:
    pg_ctrl = pgdata_dir / "global" / "pg_control"
    if pg_ctrl.exists():
        st = pg_ctrl.stat()
        return f"{st.st_mtime_ns}:{st.st_size}"
    return f"dir:{pgdata_dir.stat().st_mtime_ns}"


def _ensure_xfs_cow_base(data_dir: Path, pgdata_lower: Path) -> Path:
    """Ensure a reflink-capable XFS base directory exists for CoW PostgreSQL worker clones.

    PostgreSQL opens every relation segment file with O_RDWR even under read-only
    transactions; Linux overlayfs copies up entire 1 GB segments on open(O_RDWR),
    which overflows small tmpfs uppers and stalls cold queries. XFS reflinks share
    all extents at zero copy-up cost until an actual write() syscall occurs.
    """
    cow_root = (data_dir / "cow_pool").resolve()
    cow_root.mkdir(parents=True, exist_ok=True)

    if _supports_reflink(data_dir):
        return pgdata_lower

    cow_img = (data_dir / "pgdata_cow.xfs").resolve()
    if not _is_mountpoint(cow_root):
        if not cow_img.exists():
            mkfs_xfs = shutil.which("mkfs.xfs")
            if not mkfs_xfs:
                raise RuntimeError(
                    "mkfs.xfs not found and data_dir does not support reflinks. "
                    "Install xfsprogs or place data_dir on an XFS/Btrfs filesystem."
                )
            pg_bytes = _dir_size_bytes(pgdata_lower)
            img_gb = max(24, math.ceil((pg_bytes / (1024**3)) * 1.6) + 4)
            print(
                f"[cow] Creating {img_gb} GiB sparse XFS reflink image at {cow_img}..."
            )
            tmp_img = cow_img.with_suffix(".xfs.tmp")
            tmp_img.unlink(missing_ok=True)
            subprocess.run(["truncate", "-s", f"{img_gb}G", str(tmp_img)], check=True)
            subprocess.run(
                [mkfs_xfs, "-m", "reflink=1", "-f", str(tmp_img)],
                check=True,
                capture_output=True,
            )
            os.replace(tmp_img, cow_img)
        subprocess.run(["mount", "-o", "loop", str(cow_img), str(cow_root)], check=True)

    base_dir = cow_root / "base"
    stamp_file = cow_root / ".base_stamp"
    want_stamp = _pgdata_stamp(pgdata_lower)
    have_stamp = (
        stamp_file.read_text(encoding="utf-8").strip() if stamp_file.exists() else ""
    )
    if not base_dir.exists() or have_stamp != want_stamp:
        print(f"[cow] Syncing frozen PGDATA into XFS CoW base {base_dir}...")
        # Remove existing worker clones first so old reflinked extents are freed before re-copying base.
        for old_worker in sorted(cow_root.glob("worker-*")):
            if old_worker.is_dir():
                shutil.rmtree(old_worker)
        if base_dir.exists():
            shutil.rmtree(base_dir)
        subprocess.run(["cp", "-a", str(pgdata_lower), str(base_dir)], check=True)
        stamp_file.write_text(want_stamp + "\n", encoding="utf-8")

    return base_dir


def provision_overlayfs_mounts(
    data_dir: Path,
    workers: int,
    *,
    tmpfs_size: str = "1g",
    dry_run: bool = False,
) -> list[Path]:
    """Provision per-worker CoW PGDATA directories (XFS reflink clones over frozen PGDATA)."""
    del (
        tmpfs_size
    )  # Retained for CLI/API compatibility; XFS reflinks need no tmpfs upper.
    pgdata_lower = (data_dir / "pgdata").resolve()
    if not dry_run and not pgdata_lower.exists():
        raise FileNotFoundError(
            f"Hydrated frozen PGDATA not found at {pgdata_lower}. Run hydrate_imdb.py first."
        )

    if dry_run:
        overlays_root = (data_dir / "overlays").resolve()
        return [
            overlays_root / f"worker-{idx}" / "merged" for idx in range(1, workers + 1)
        ]

    base_dir = _ensure_xfs_cow_base(data_dir, pgdata_lower)
    cow_root = (data_dir / "cow_pool").resolve()
    worker_paths: list[Path] = []

    for idx in range(1, workers + 1):
        worker_pgdata = cow_root / f"worker-{idx}"
        if worker_pgdata.exists():
            shutil.rmtree(worker_pgdata)
        subprocess.run(
            ["cp", "-a", "--reflink=always", str(base_dir), str(worker_pgdata)],
            check=True,
        )
        worker_paths.append(worker_pgdata)

    return worker_paths


def unmount_overlayfs_mounts(data_dir: Path, workers: int) -> None:
    """Clean up per-worker CoW clones and unmount any cow_pool or legacy overlayfs mounts."""
    overlays_root = (data_dir / "overlays").resolve()
    for idx in range(1, workers + 1):
        worker_dir = overlays_root / f"worker-{idx}"
        for target in (worker_dir / "merged", worker_dir / "rw"):
            if _is_mountpoint(target):
                subprocess.run(["umount", str(target)], check=True)

    cow_root = (data_dir / "cow_pool").resolve()
    if cow_root.exists():
        for wdir in sorted(cow_root.glob("worker-*")):
            if wdir.is_dir():
                shutil.rmtree(wdir, ignore_errors=True)
        if _is_mountpoint(cow_root):
            subprocess.run(["umount", str(cow_root)], check=True)


def prewarm_page_cache(pgdata_dir: Path) -> str:
    """Pre-warm Linux OS page cache via `vmtouch -t`, falling back to full sequential read."""
    if not pgdata_dir.exists():
        raise FileNotFoundError(
            f"PGDATA directory not found for pre-warm: {pgdata_dir}"
        )

    vmtouch = shutil.which("vmtouch")
    if vmtouch:
        subprocess.run([vmtouch, "-t", "-q", str(pgdata_dir)], check=True)
        return "vmtouch"

    total_bytes = 0
    buf_size = 4 * 1024 * 1024
    for path in sorted(pgdata_dir.rglob("*")):
        if not path.is_file():
            continue
        with path.open("rb") as fh:
            while chunk := fh.read(buf_size):
                total_bytes += len(chunk)
    return f"seq_scan ({total_bytes / (1024**3):.2f} GiB)"


def render_pool_compose(
    *,
    data_dir: Path,
    workers: int,
    cpusets: list[str],
    merged_paths: list[Path],
    template_path: Path = TEMPLATE_COMPOSE_PATH,
    pg_image: str = "qorl-postgres",
    openenv_image: str = "qorl-openenv-server",
    bind_host: str = "0.0.0.0",
    port: int = 8003,
) -> dict[str, Any]:
    """Render a concrete docker-compose dict from docker-compose.pool.yml."""
    if len(cpusets) != workers or len(merged_paths) != workers:
        raise ValueError("cpusets and merged_paths lengths must equal workers")

    base = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    worker_template = dict(base.get("x-qorl-postgres-worker") or {})
    server_template = dict(
        (base.get("services") or {}).get("qorl-openenv-server") or {}
    )

    services: dict[str, Any] = {}
    pg_urls: list[str] = []
    depends_on: dict[str, dict[str, str]] = {}

    for idx in range(1, workers + 1):
        svc_name = f"qorl-postgres-{idx}"
        worker_cfg = {
            **copy.deepcopy(worker_template),
            "image": pg_image,
            "cpuset": cpusets[idx - 1],
            "volumes": [f"{merged_paths[idx - 1]}:/var/lib/postgresql/data:rw"],
        }
        services[svc_name] = worker_cfg
        pg_urls.append(f"postgresql://qorl_ro:qorl_ro@{svc_name}:5432/imdb")
        depends_on[svc_name] = {"condition": "service_healthy"}

    server_env = dict(server_template.get("environment") or {})
    server_env["QORL_SCALE"] = "imdb"
    server_env["QORL_DATA_DIR"] = "/app/data"
    server_env["QORL_MANIFEST_PATH"] = "/app/data/.hydrated_manifest.json"
    server_env["QORL_PG_URLS"] = ",".join(pg_urls)
    server_env["ENABLE_WEB_INTERFACE"] = "false"

    server_cfg = {
        **copy.deepcopy(server_template),
        "image": openenv_image,
        "depends_on": depends_on,
        "environment": server_env,
        "volumes": [f"{data_dir.resolve()}:/app/data:ro"],
        "ports": [f"{bind_host}:{port}:8003"],
    }
    services["qorl-openenv-server"] = server_cfg

    return {"services": services}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Provision overlayfs mounts and render N-worker PostgreSQL Compose pool."
    )
    parser.add_argument(
        "--workers",
        type=int,
        choices=(8, 16, 32),
        required=True,
        help="Number of disjoint core-pinned PostgreSQL 16 workers (8, 16, or 32).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory populated by hydrate_imdb.py (contains pgdata/ and .hydrated_manifest.json).",
    )
    parser.add_argument(
        "--cpuset-start",
        type=int,
        default=4,
        help="First physical CPU core index for worker 1 (reserves 0..start-1 for OS + OpenEnv).",
    )
    parser.add_argument(
        "--cores-per-worker",
        type=int,
        default=CORES_PER_WORKER,
        help="Disjoint physical cores per PostgreSQL worker (default: 4).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output Compose YAML path (default: <data-dir>/docker-compose.rendered.yml).",
    )
    parser.add_argument(
        "--pg-image", default="qorl-postgres", help="Pinned qorl-postgres image."
    )
    parser.add_argument(
        "--openenv-image",
        default="qorl-openenv-server",
        help="Pinned qorl-openenv-server image.",
    )
    parser.add_argument(
        "--bind-host", default="127.0.0.1", help="Host IP for OpenEnv port 8003."
    )
    parser.add_argument(
        "--port", type=int, default=8003, help="Host port for OpenEnv server."
    )
    parser.add_argument(
        "--allow-smt",
        action="store_true",
        help="Allow rendering when SMT/Hyper-Threading is active (prints warning).",
    )
    parser.add_argument(
        "--skip-mount",
        action="store_true",
        help="Skip Linux overlayfs mounting (render Compose YAML only).",
    )
    parser.add_argument(
        "--skip-prewarm",
        action="store_true",
        help="Skip OS page-cache pre-warming of PGDATA.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print rendered Compose YAML without mounting or writing.",
    )
    parser.add_argument(
        "--unmount",
        action="store_true",
        help="Unmount all provisioned worker overlayfs and tmpfs mounts and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = args.data_dir.resolve()

    if args.unmount:
        unmount_overlayfs_mounts(data_dir, args.workers)
        print(
            f"Unmounted {args.workers} overlayfs worker mount(s) under {data_dir / 'overlays'}"
        )
        return 0

    check_postgresql_conf_read_only()

    manifest_path = data_dir / ".hydrated_manifest.json"
    if not args.dry_run:
        if not manifest_path.exists():
            raise SystemExit(
                f"Hydrated manifest not found: {manifest_path}. Run hydrate_imdb.py first."
            )
        HydratedManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

        src_profiles = DATA_DIR_DEFAULT / "profiles.yaml"
        dst_profiles = data_dir / "profiles.yaml"
        if (
            src_profiles.exists()
            and not dst_profiles.exists()
            and src_profiles.resolve() != dst_profiles.resolve()
        ):
            shutil.copy2(src_profiles, dst_profiles)

        avail_ram = check_ram_headroom_gb(MIN_RAM_HEADROOM_GB)
        print(f"[check] RAM headroom OK: {avail_ram:.1f} GiB available")

        smt_disabled = check_smt_disabled()
        if smt_disabled is False:
            msg = (
                "SMT/Hyper-Threading is active (/sys/devices/system/cpu/smt/active == 1). "
                "Disable SMT before running calibration to avoid timing jitter."
            )
            if not args.allow_smt:
                raise SystemExit(f"ERROR: {msg} (pass --allow-smt to override)")
            print(f"WARNING: {msg}", file=sys.stderr)

    cpusets = compute_worker_cpusets(
        args.workers,
        cpuset_start=args.cpuset_start,
        cores_per_worker=args.cores_per_worker,
        total_cpus=(
            args.cpuset_start + args.workers * args.cores_per_worker
            if args.dry_run
            else None
        ),
    )

    merged_paths = provision_overlayfs_mounts(
        data_dir,
        args.workers,
        dry_run=args.dry_run or args.skip_mount,
    )

    if not args.dry_run and not args.skip_prewarm:
        cow_base = data_dir / "cow_pool" / "base"
        prewarm_target = cow_base if cow_base.exists() else (data_dir / "pgdata")
        method = prewarm_page_cache(prewarm_target)
        print(f"[prewarm] OS page cache warmed via {method} ({prewarm_target})")

    rendered = render_pool_compose(
        data_dir=data_dir,
        workers=args.workers,
        cpusets=cpusets,
        merged_paths=merged_paths,
        pg_image=args.pg_image,
        openenv_image=args.openenv_image,
        bind_host=args.bind_host,
        port=args.port,
    )
    yaml_text = yaml.safe_dump(rendered, sort_keys=False)

    if args.dry_run:
        print(yaml_text)
        return 0

    output_path = args.output or (data_dir / "docker-compose.rendered.yml")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml_text, encoding="utf-8")
    print(
        f"[rendered] Wrote {output_path} ({args.workers} workers, "
        f"cpusets={cpusets[0]}..{cpusets[-1]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
