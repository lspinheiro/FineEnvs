"""Shared opt-in experiment tracking helpers (`wandb`, `tensorboard`, `mlflow`, `trackio`).

All tracking SDK imports are lazy so default (`--tracker none`) runs require zero
experiment-tracking dependencies.
"""

from __future__ import annotations

import argparse
import atexit
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

VALID_TRACKERS: tuple[str, ...] = ("wandb", "tensorboard", "mlflow", "trackio")
MILES_NATIVE_TRACKERS: tuple[str, ...] = ("wandb", "tensorboard", "mlflow")
_SENSITIVE_ENV_TOKENS: tuple[str, ...] = ("TOKEN", "KEY", "SECRET", "PASSWORD")


def redact_env_vars(env_vars: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of `env_vars` with secret-like values masked for safe logging/dry-run."""
    redacted: dict[str, str] = {}
    for key, val in env_vars.items():
        upper = key.upper()
        if val and any(tok in upper for tok in _SENSITIVE_ENV_TOKENS):
            redacted[key] = "***REDACTED***"
        else:
            redacted[key] = val
    return redacted


def parse_trackers(raw: str | None) -> tuple[str, ...]:
    """Parse a comma-separated `--tracker` value (`none` or subset of VALID_TRACKERS)."""
    if raw is None:
        return ()
    tokens = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if not tokens or tokens == ["none"]:
        return ()
    result: list[str] = []
    for tok in tokens:
        if tok == "none":
            continue
        if tok not in VALID_TRACKERS:
            raise ValueError(
                f"Unknown tracker {tok!r}. Choose 'none' or comma-separated values from {VALID_TRACKERS}."
            )
        if tok not in result:
            result.append(tok)
    return tuple(result)


def add_tracker_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_project: str = "qorl",
    include_step: bool = False,
) -> None:
    """Attach uniform opt-in experiment-tracking CLI flags to an ArgumentParser."""
    group = parser.add_argument_group("experiment tracking (optional)")
    group.add_argument(
        "--tracker",
        default=os.getenv("QORL_TRACKER", "none"),
        help=(
            "Opt-in experiment tracker(s): 'none' (default) or comma-separated "
            "values from wandb, tensorboard, mlflow, trackio (e.g. 'wandb' or 'wandb,trackio')."
        ),
    )
    group.add_argument(
        "--tracker-project",
        default=os.getenv("QORL_TRACKER_PROJECT", default_project),
        help=f"Project / experiment name for enabled tracker(s) (default: {default_project}).",
    )
    group.add_argument(
        "--tracker-run-name",
        default=os.getenv("QORL_TRACKER_RUN_NAME", ""),
        help="Optional run / experiment name (defaults to an auto-generated run ID).",
    )
    group.add_argument(
        "--tracker-dir",
        type=Path,
        default=None,
        help="Local directory for offline tracker artifacts (W&B, TensorBoard, Trackio SQLite).",
    )
    group.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default=os.getenv("WANDB_MODE") or None,
        help="Optional W&B mode override (`online`, `offline`, or `disabled`).",
    )
    group.add_argument(
        "--wandb-entity",
        default=os.getenv("WANDB_ENTITY", ""),
        help="Optional W&B entity / team name.",
    )
    group.add_argument(
        "--mlflow-tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", ""),
        help="Optional MLflow tracking URI (defaults to MLFLOW_TRACKING_URI or local mlruns/).",
    )
    group.add_argument(
        "--trackio-space",
        default=os.getenv("TRACKIO_SPACE", ""),
        help="Optional Hugging Face Space ID for syncing Trackio dashboards (e.g. 'org/qorl-trackio').",
    )
    group.add_argument(
        "--trackio-bucket",
        default=os.getenv("TRACKIO_BUCKET", ""),
        help="Optional Hugging Face bucket ID for Trackio Space storage.",
    )
    if include_step:
        group.add_argument(
            "--tracker-step",
            type=int,
            default=None,
            help="Optional integer step index when logging eval/calibration snapshots (e.g. 0, 400, 800).",
        )


def build_sft_tracking_kwargs(
    *,
    trackers: tuple[str, ...],
    project: str,
    run_name: str,
    output_dir: Path,
    tracker_dir: Path | None = None,
    wandb_mode: str | None = None,
    wandb_entity: str = "",
    mlflow_tracking_uri: str = "",
    trackio_space: str = "",
    trackio_bucket: str = "",
) -> tuple[dict[str, Any], dict[str, str]]:
    """Return `(sft_config_kwargs, env_updates)` for TRL `SFTConfig`."""
    if not trackers:
        return {"report_to": "none"}, {}

    base_dir = (tracker_dir or output_dir).resolve()
    env_updates: dict[str, str] = {}
    sft_kwargs: dict[str, Any] = {
        "report_to": list(trackers) if len(trackers) > 1 else trackers[0],
        "run_name": run_name,
    }

    if "wandb" in trackers:
        env_updates["WANDB_PROJECT"] = project
        env_updates["WANDB_DIR"] = str(base_dir / "wandb")
        if wandb_mode:
            env_updates["WANDB_MODE"] = wandb_mode
        if wandb_entity:
            env_updates["WANDB_ENTITY"] = wandb_entity

    if "tensorboard" in trackers:
        sft_kwargs["logging_dir"] = str(base_dir / "tensorboard" / run_name)

    if "mlflow" in trackers:
        env_updates["MLFLOW_EXPERIMENT_NAME"] = project
        if mlflow_tracking_uri:
            env_updates["MLFLOW_TRACKING_URI"] = mlflow_tracking_uri

    if "trackio" in trackers:
        env_updates["TRACKIO_DIR"] = str(base_dir / "trackio")
        sft_kwargs["project"] = project
        if trackio_space:
            sft_kwargs["trackio_space_id"] = trackio_space
        if trackio_bucket:
            sft_kwargs["trackio_bucket_id"] = trackio_bucket

    return sft_kwargs, env_updates


def build_miles_tracking_args(
    *,
    trackers: tuple[str, ...],
    project: str,
    run_name: str,
    output_dir: Path,
    tracker_dir: Path | None = None,
    wandb_mode: str | None = None,
    wandb_entity: str = "",
    mlflow_tracking_uri: str = "",
    trackio_space: str = "",
    trackio_bucket: str = "",
) -> tuple[list[str], dict[str, str]]:
    """Return `(miles_cli_flags, extra_env_vars)` for Miles `train.py` + `rollout_logger.py`."""
    if not trackers:
        return [], {}

    base_dir = (tracker_dir or output_dir).resolve()
    flags: list[str] = []
    env_vars: dict[str, str] = {}

    if "wandb" in trackers:
        flags.extend(
            [
                "--use-wandb",
                "--wandb-project",
                project,
                "--wandb-group",
                run_name,
                "--wandb-exp-name",
                run_name,
                "--wandb-dir",
                str(base_dir / "wandb"),
            ]
        )
        if wandb_mode:
            flags.extend(["--wandb-mode", wandb_mode])
        if wandb_entity:
            flags.extend(["--wandb-team", wandb_entity])
        wandb_api_key = os.getenv("WANDB_API_KEY", "").strip()
        if wandb_api_key:
            # Forward via Ray runtime_env (`extra_env_vars`), never CLI argv (`--wandb-key`).
            env_vars["WANDB_API_KEY"] = wandb_api_key

    if "tensorboard" in trackers:
        flags.extend(
            [
                "--use-tensorboard",
                "--tb-project-name",
                project,
                "--tb-experiment-name",
                run_name,
            ]
        )
        env_vars["TENSORBOARD_DIR"] = str(base_dir / "tensorboard" / run_name)

    if "mlflow" in trackers:
        flags.extend(
            [
                "--use-mlflow",
                "--mlflow-experiment-name",
                project,
                "--mlflow-run-name",
                run_name,
            ]
        )
        if mlflow_tracking_uri:
            flags.extend(["--mlflow-tracking-uri", mlflow_tracking_uri])

    if "trackio" in trackers:
        # Miles PR #3201 (--use-trackio) is pending upstream; forward env vars so
        # rollout_logger.py writes qorl/* rollout metrics safely from a single process.
        env_vars["QORL_TRACKIO_ENABLED"] = "1"
        env_vars["QORL_TRACKIO_PROJECT"] = project
        env_vars["QORL_TRACKIO_RUN_NAME"] = run_name
        env_vars["TRACKIO_DIR"] = str(base_dir / "trackio")
        if trackio_space:
            env_vars["QORL_TRACKIO_SPACE_ID"] = trackio_space
        if trackio_bucket:
            env_vars["QORL_TRACKIO_BUCKET_ID"] = trackio_bucket
        hf_token = os.getenv("HF_TOKEN", "").strip()
        if hf_token:
            env_vars["HF_TOKEN"] = hf_token

    return flags, env_vars


def _numeric_scalars(metrics: Mapping[str, Any]) -> dict[str, float]:
    scalars: dict[str, float] = {}
    for key, val in metrics.items():
        if isinstance(val, bool):
            scalars[key] = 1.0 if val else 0.0
        elif isinstance(val, (int, float)):
            scalars[key] = float(val)
    return scalars


def log_scalars_once(
    *,
    trackers: tuple[str, ...],
    metrics: Mapping[str, Any],
    project: str,
    run_name: str,
    step: int | None = None,
    config: Mapping[str, Any] | None = None,
    tracker_dir: Path | None = None,
    wandb_mode: str | None = None,
    wandb_entity: str = "",
    mlflow_tracking_uri: str = "",
    trackio_space: str = "",
    trackio_bucket: str = "",
) -> list[str]:
    """Log one scalar summary dict to each enabled tracker; returns list of logged backends."""
    if not trackers:
        return []

    scalars = _numeric_scalars(metrics)
    cfg = dict(config or {})
    base_dir = (tracker_dir or Path.cwd() / ".qorl-tracking").resolve()
    logged: list[str] = []

    if "wandb" in trackers:
        import wandb

        wb_dir = base_dir / "wandb"
        wb_dir.mkdir(parents=True, exist_ok=True)
        init_kw: dict[str, Any] = {
            "project": project,
            "name": run_name,
            "config": cfg,
            "dir": str(wb_dir),
        }
        if wandb_entity:
            init_kw["entity"] = wandb_entity
        if wandb_mode:
            init_kw["mode"] = wandb_mode
        wandb.init(**init_kw)
        try:
            wandb.log(scalars, step=step)
        finally:
            wandb.finish()
        logged.append("wandb")

    if "tensorboard" in trackers:
        from torch.utils.tensorboard import SummaryWriter

        tb_dir = base_dir / "tensorboard" / run_name
        tb_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(tb_dir))
        try:
            tb_step = 0 if step is None else int(step)
            for k, v in scalars.items():
                writer.add_scalar(k, v, tb_step)
            writer.flush()
        finally:
            writer.close()
        logged.append("tensorboard")

    if "mlflow" in trackers:
        import mlflow

        if mlflow_tracking_uri:
            mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(project)
        with mlflow.start_run(run_name=run_name):
            if cfg:
                mlflow.log_params({k: str(v) for k, v in cfg.items()})
            mlflow.log_metrics(scalars, step=step)
        logged.append("mlflow")

    if "trackio" in trackers:
        import trackio

        os.environ.setdefault("TRACKIO_DIR", str(base_dir / "trackio"))
        init_kw = {"project": project, "name": run_name, "config": cfg}
        if trackio_space:
            init_kw["space_id"] = trackio_space
        if trackio_bucket:
            init_kw["bucket_id"] = trackio_bucket
        trackio.init(**init_kw)
        try:
            if step is not None:
                trackio.log(scalars, step=step)
            else:
                trackio.log(scalars)
        finally:
            trackio.finish()
        logged.append("trackio")

    return logged


class TrackioRolloutSink:
    """Single-process lazy Trackio sink for `rollout_logger.py` during Miles RL."""

    def __init__(self) -> None:
        self._initialized = False
        self._disabled = False

    def reset(self) -> None:
        self._initialized = False
        self._disabled = False

    def log(self, metrics: Mapping[str, Any], *, step: int | None = None) -> bool:
        if os.getenv("QORL_TRACKIO_ENABLED", "0") != "1" or self._disabled:
            return False

        try:
            import trackio
        except ImportError:
            LOGGER.warning(
                "QORL_TRACKIO_ENABLED=1 but `trackio` is not installed; disabling Trackio rollout sink."
            )
            self._disabled = True
            return False

        try:
            if not self._initialized:
                init_kw: dict[str, Any] = {
                    "project": os.getenv("QORL_TRACKIO_PROJECT", "qorl"),
                    "name": os.getenv(
                        "QORL_TRACKIO_RUN_NAME", os.getenv("QORL_RUN_ID", "qorl-rl")
                    ),
                }
                space_id = os.getenv("QORL_TRACKIO_SPACE_ID", "")
                if space_id:
                    init_kw["space_id"] = space_id
                bucket_id = os.getenv("QORL_TRACKIO_BUCKET_ID", "")
                if bucket_id:
                    init_kw["bucket_id"] = bucket_id
                trackio.init(**init_kw)
                atexit.register(self.finish)
                self._initialized = True

            scalars = _numeric_scalars(metrics)
            if step is not None:
                trackio.log(scalars, step=step)
            else:
                trackio.log(scalars)
            return True
        except Exception as exc:
            LOGGER.warning("Trackio rollout log failed (continuing run): %s", exc)
            return False

    def finish(self) -> None:
        if not self._initialized:
            return
        try:
            import trackio

            trackio.finish()
        except Exception:
            pass
        finally:
            self._initialized = False
