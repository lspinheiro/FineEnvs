#!/usr/bin/env python3
"""Launch synchronous Miles Megatron RL (`train.py --colocate`) for QORL `dev` or `full` presets."""

from __future__ import annotations

import argparse
import dataclasses
import os
import shlex
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

TRAIN_DIR = Path(__file__).resolve().parent
QORL_ENV_DIR = TRAIN_DIR.parent / "envs" / "qorl"
OPENENV_DIR = QORL_ENV_DIR / "openenv"

if str(TRAIN_DIR) not in sys.path:
    sys.path.append(str(TRAIN_DIR))

from tracking import (  # noqa: E402
    add_tracker_arguments,
    build_miles_tracking_args,
    parse_trackers,
    redact_env_vars,
)

DEFAULT_MODEL_TYPE = "qwen3.5-4B"
DEFAULT_MAX_TURNS = 15
DEFAULT_MAX_ROLLOUT_TIME_S = 1200


@dataclasses.dataclass(frozen=True)
class PresetConfig:
    name: str
    num_gpus: int
    rollout_batch_size: int
    n_samples_per_prompt: int
    global_batch_size: int
    num_rollout: int
    lr_warmup_iters: int
    save_interval: int
    max_rollout_time_s: int = DEFAULT_MAX_ROLLOUT_TIME_S
    max_concurrent_rollouts: int = 16


PRESETS: dict[str, PresetConfig] = {
    "dev": PresetConfig(
        name="dev",
        num_gpus=2,
        rollout_batch_size=4,
        n_samples_per_prompt=4,
        global_batch_size=16,
        num_rollout=150,
        lr_warmup_iters=10,
        save_interval=50,
        max_rollout_time_s=1200,
        max_concurrent_rollouts=16,
    ),
    "full": PresetConfig(
        name="full",
        num_gpus=4,
        rollout_batch_size=8,
        n_samples_per_prompt=8,
        global_batch_size=64,
        num_rollout=800,
        lr_warmup_iters=20,
        save_interval=25,
        max_rollout_time_s=1800,
        max_concurrent_rollouts=32,
    ),
}


def build_pythonpath(
    *,
    miles_root: Path,
    megatron_path: Path,
    existing: str | None = None,
) -> str:
    """Assemble PYTHONPATH exposing bare QORL hooks alongside Megatron and Miles.

    Intentionally excludes `QORL_ENV_DIR` (`11-qorl/envs/qorl`): putting it ahead of
    `site-packages` causes `11-qorl/envs/qorl/openenv/__init__.py` to shadow the
    installed `openenv` PyPI package (`openenv.core`). `qorl_agent_function.py` and
    `client.py` append `QORL_ENV_DIR` to the end of `sys.path` after `site-packages`.
    """
    excluded = QORL_ENV_DIR.resolve()
    entries = [
        str(TRAIN_DIR),
        str(OPENENV_DIR),
        str(megatron_path.resolve()),
        str(miles_root.resolve()),
    ]
    if existing:
        for item in existing.split(os.pathsep):
            if not item or item in entries:
                continue
            try:
                if Path(item).resolve() == excluded:
                    continue
            except OSError:
                pass
            entries.append(item)
    return os.pathsep.join(entries)


def build_extra_env_vars(
    *,
    openenv_env_url: str,
    run_id: str,
    api_token: str | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_rollout_time_s: int = DEFAULT_MAX_ROLLOUT_TIME_S,
    drift_abort_steps: int = 3,
    agent_model_name: str = "default",
) -> dict[str, str]:
    """Build runtime env vars forwarded to Miles driver and subproc agent workers."""
    env_vars = {
        "OPENENV_ENV_URL": openenv_env_url,
        "QORL_RUN_ID": run_id,
        "OPENENV_MAX_TURNS": str(max_turns),
        "OPENENV_MAX_ROLLOUT_TIME_SECONDS": str(max_rollout_time_s),
        "QORL_DRIFT_ABORT_STEPS": str(drift_abort_steps),
        "QORL_AGENT_MODEL_NAME": agent_model_name,
    }
    if api_token:
        env_vars["QORL_API_TOKEN"] = api_token
    return env_vars


def is_torch_dist_checkpoint(path: Path) -> bool:
    """Heuristic check for an already-converted Megatron `torch_dist` directory."""
    return (path / "latest_checkpointed_iteration.txt").exists() or any(
        path.glob("iter_*")
    )


def resolve_model_args(
    miles_root: Path, model_type: str = DEFAULT_MODEL_TYPE
) -> list[str]:
    """Query Miles' `model_args_utils.py <model_type>` for Megatron architecture flags."""
    script = miles_root / "miles" / "utils" / "external_utils" / "model_args_utils.py"
    if not script.exists():
        raise FileNotFoundError(f"Miles model_args_utils.py not found at {script}")
    res = subprocess.run(
        [sys.executable, str(script), model_type],
        capture_output=True,
        text=True,
        check=True,
    )
    return shlex.split(res.stdout.strip())


def build_conversion_command(
    *,
    miles_root: Path,
    hf_checkpoint: Path,
    torch_dist_dir: Path,
    model_args: list[str],
    num_gpus: int,
    megatron_to_hf_mode: str | None = None,
) -> list[str]:
    """Construct the one-time `HF -> torch_dist` conversion command."""
    cmd = [
        "torchrun",
        "--nproc-per-node",
        str(num_gpus),
        str(miles_root / "tools" / "convert_hf_to_torch_dist.py"),
        *model_args,
        "--hf-checkpoint",
        str(hf_checkpoint),
        "--save",
        str(torch_dist_dir),
    ]
    if megatron_to_hf_mode:
        cmd.extend(["--megatron-to-hf-mode", megatron_to_hf_mode])
    return cmd


_TE_ATTN_PROBE = """\
import torch
from transformer_engine.pytorch import DotProductAttention

dpa = DotProductAttention(
    num_attention_heads=8,
    kv_channels=256,
    num_gqa_groups=2,
    attention_dropout=0.0,
    qkv_format="thd",
    attn_mask_type="padding_causal",
).cuda()
q = torch.randn(32, 8, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
cu = torch.tensor([0, 16, 32], device="cuda", dtype=torch.int32)
out = dpa(
    q,
    k,
    v,
    qkv_format="thd",
    cu_seqlens_q=cu,
    cu_seqlens_kv=cu,
    max_seqlen_q=16,
    max_seqlen_kv=16,
    attn_mask_type="padding_causal",
)
out.sum().backward()
torch.cuda.synchronize()
"""


def _detect_cuda_capability() -> tuple[int, int] | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return int(major), int(minor)
    except Exception:
        return None


_SM80_FA2_SHIM_CODE = """\
# Hide `flash-attn-4` from `importlib.metadata.version()` on pre-Hopper GPUs
# (SM < 90) so Transformer Engine's `try: get_pkg_version("flash-attn-4")
# except PackageNotFoundError:` cleanly skips FA4 CuTe and uses FlashAttention-2
# (`flash_attn_2_cuda`, O(N) memory, SM80 forward + backward).
import importlib.metadata as _im

_orig_version = _im.version


def _version_without_fa4(distribution_name: str) -> str:
    if distribution_name.lower().replace("_", "-") == "flash-attn-4":
        raise _im.PackageNotFoundError(distribution_name)
    return _orig_version(distribution_name)


_im.version = _version_without_fa4
"""


def _ensure_sm80_fa2_shim(shim_dir: Path) -> Path:
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim_file = shim_dir / "sitecustomize.py"
    shim_file.write_text(_SM80_FA2_SHIM_CODE, encoding="utf-8")
    return shim_dir


def _probe_te_attention(
    env_overrides: dict[str, str],
    *,
    leading_pythonpath: Path | None = None,
) -> tuple[bool, str]:
    proc_env = {**os.environ, **env_overrides}
    if leading_pythonpath is not None:
        existing_pp = proc_env.get("PYTHONPATH", "")
        proc_env["PYTHONPATH"] = (
            f"{leading_pythonpath}{os.pathsep}{existing_pp}"
            if existing_pp
            else str(leading_pythonpath)
        )
    try:
        res = subprocess.run(
            [sys.executable, "-c", _TE_ATTN_PROBE],
            env=proc_env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except Exception as exc:
        return False, str(exc)
    if res.returncode == 0:
        return True, ""
    detail = (res.stderr or res.stdout or "").strip().splitlines()
    return False, detail[-1] if detail else f"exit code {res.returncode}"


def resolve_attention_backend(
    requested: str = "auto",
    *,
    output_dir: Path | None = None,
    dry_run: bool = False,
) -> tuple[str, tuple[str, ...], dict[str, str]]:
    """Pick a Megatron attention backend whose forward+backward works on this GPU.

    On pre-Hopper GPUs (e.g. A100 SM80), Transformer Engine's FlashAttention-4 CuTe
    path can run forward (`FlashAttentionForwardSm80`) and then crash during backward
    with `Unsupported compute capability. Supported: 9.x, 10.x, 11.x, 12.x`.
    Returns `(backend, extra_python_paths, extra_env_vars)`.
    """
    if requested != "auto":
        return requested, (), {}
    if dry_run:
        return "flash", (), {}

    cap = _detect_cuda_capability()
    if cap is None or cap[0] >= 9:
        return "flash", (), {}

    shim_dir = (
        _ensure_sm80_fa2_shim(output_dir / "_sm80_fa2_shim")
        if output_dir is not None
        else None
    )

    candidates: list[tuple[str, dict[str, str], dict[str, str], Path | None, str]] = [
        (
            "flash",
            {
                "NVTE_FLASH_ATTN": "1",
                "NVTE_FUSED_ATTN": "0",
                "NVTE_UNFUSED_ATTN": "0",
                "NVTE_FLASH_ATTN_V2": "1",
                "NVTE_FLASH_ATTN_V3": "0",
                "NVTE_FLASH_ATTN_V4": "0",
            },
            {
                "NVTE_FLASH_ATTN_V2": "1",
                "NVTE_FLASH_ATTN_V3": "0",
                "NVTE_FLASH_ATTN_V4": "0",
            },
            None,
            "flash (FA2, NVTE_FLASH_ATTN_V4=0)",
        ),
    ]
    if shim_dir is not None:
        candidates.append(
            (
                "flash",
                {
                    "NVTE_FLASH_ATTN": "1",
                    "NVTE_FUSED_ATTN": "0",
                    "NVTE_UNFUSED_ATTN": "0",
                },
                {},
                shim_dir,
                "flash (FA2 via SM80 flash_attn.cute blocker)",
            )
        )
    candidates.extend(
        [
            (
                "fused",
                {
                    "NVTE_FUSED_ATTN": "1",
                    "NVTE_FLASH_ATTN": "0",
                    "NVTE_UNFUSED_ATTN": "0",
                },
                {},
                None,
                "fused (cuDNN SDPA)",
            ),
            (
                "unfused",
                {
                    "NVTE_UNFUSED_ATTN": "1",
                    "NVTE_FUSED_ATTN": "0",
                    "NVTE_FLASH_ATTN": "0",
                },
                {},
                None,
                "unfused (PyTorch fallback)",
            ),
        ]
    )
    for backend, probe_env, runtime_env, lead_path, label in candidates:
        ok, err = _probe_te_attention(probe_env, leading_pythonpath=lead_path)
        if ok:
            print(
                f"[attn] Selected Megatron --attention-backend {backend} ({label}) "
                f"for GPU SM{cap[0]}{cap[1]}",
                flush=True,
            )
            extra_paths = (str(lead_path.resolve()),) if lead_path is not None else ()
            return backend, extra_paths, runtime_env
        print(
            f"[attn] Rejected {label} on SM{cap[0]}{cap[1]}: {err}",
            flush=True,
        )

    print(
        f"[attn] Falling back to --attention-backend unfused on SM{cap[0]}{cap[1]}",
        flush=True,
    )
    return "unfused", (), {}


def build_train_args(
    *,
    preset: PresetConfig,
    prompt_data: Path,
    hf_checkpoint: Path,
    torch_dist_checkpoint: Path,
    save_dir: Path,
    save_hf_dir: Path,
    tito_model: str,
    model_args: list[str],
    load_checkpoint: Path | None = None,
    num_rollout_override: int | None = None,
    megatron_to_hf_mode: str | None = None,
    drift_abort_steps: int = 3,
    attention_backend: str = "flash",
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build exact Miles `train.py --colocate` CLI arguments per design spec."""
    num_rollout = (
        num_rollout_override if num_rollout_override is not None else preset.num_rollout
    )
    # Fresh runs point `--load` at `save_dir` (empty) so Miles initializes weights from
    # `--ref-load` with `finetune=True` and `start_rollout_id=0` instead of trying to
    # resume rollout state from the freshly converted SFT `torch_dist` directory.
    resolved_load = load_checkpoint or save_dir

    save_hf_template = (
        str(save_hf_dir)
        if "{rollout_id}" in str(save_hf_dir)
        else str(save_hf_dir / "step_{rollout_id}")
    )

    args: list[str] = [
        *model_args,
        # Checkpoints (immutable post-SFT torch_dist ref + periodic HF export for offline JOB eval)
        "--hf-checkpoint",
        str(hf_checkpoint),
        "--load",
        str(resolved_load),
        "--ref-load",
        str(torch_dist_checkpoint),
        "--save",
        str(save_dir),
        "--save-hf",
        save_hf_template,
        "--save-interval",
        str(preset.save_interval),
        # Prompt dataset & rollout sizing
        "--prompt-data",
        str(prompt_data),
        "--input-key",
        "prompt",
        "--metadata-key",
        "metadata",
        "--rollout-shuffle",
        "--num-rollout",
        str(num_rollout),
        "--rollout-batch-size",
        str(preset.rollout_batch_size),
        "--n-samples-per-prompt",
        str(preset.n_samples_per_prompt),
        "--global-batch-size",
        str(preset.global_batch_size),
        "--max-seq-len",
        "32768",
        "--rollout-max-response-len",
        "16384",
        "--rollout-temperature",
        "1.0",
        "--rollout-top-p",
        "1.0",
        "--rollout-top-k",
        "-1",
        # Agentic Session Server v2 + TITO + QORL bare dotted hooks
        "--use-session-server",
        "v2",
        "--session-fit-max-seq-len",
        "--tito-model",
        tito_model,
        "--sglang-reasoning-parser",
        "qwen3",
        "--sglang-tool-call-parser",
        "qwen3_coder",
        "--custom-generate-function-path",
        "miles.rollout.generate_hub.agentic_tool_call.generate",
        "--custom-agent-function-path",
        "qorl_agent_function.run",
        "--custom-rm-path",
        "qorl_agent_function.fallback_rm",
        "--custom-reward-post-process-path",
        "anchored_grpo.post_process_rewards",
        "--custom-rollout-log-function-path",
        "rollout_logger.log_rollout",
        "--drift-abort-steps",
        str(drift_abort_steps),
        # Baseline-anchored GRPO + KL regularization
        # Intentionally OMIT: --normalize-advantages, --calculate-per-token-loss,
        # and --dynamic-sampling-filter-path.
        "--advantage-estimator",
        "grpo",
        "--eps-clip",
        "0.2",
        "--eps-clip-high",
        "0.28",
        "--use-kl-loss",
        "--kl-loss-coef",
        "0.01",
        "--kl-loss-type",
        "low_var_kl",
        "--length-penalty-coeff",
        "0",
        "--entropy-coef",
        "0.0",
        # Optimizer & LR schedule
        "--optimizer",
        "adam",
        "--lr",
        "1e-6",
        "--lr-decay-style",
        "constant",
        "--lr-warmup-iters",
        str(preset.lr_warmup_iters),
        "--weight-decay",
        "0.01",
        "--adam-beta1",
        "0.9",
        "--adam-beta2",
        "0.98",
        # Megatron parallelism & dynamic batching
        "--tensor-model-parallel-size",
        "2",
        "--sequence-parallel",
        "--pipeline-model-parallel-size",
        "1",
        "--context-parallel-size",
        "1",
        "--recompute-granularity",
        "full",
        "--recompute-method",
        "uniform",
        "--recompute-num-layers",
        "1",
        "--recompute-loss-function",
        "--log-probs-backend",
        "fused_lm_head",
        "--log-probs-chunk-size",
        "2048",
        "--empty-unused-memory-level",
        "1",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu",
        "9216",
        # SGLang serving (TP=1 avoids multi-GPU DeltaNet tool-parsing bug;
        # cap concurrent rollouts to ~2x DB worker pool so 64-trajectory steps
        # pipeline cleanly without tripping DB worker lease timeouts)
        "--rollout-num-gpus-per-engine",
        "1",
        "--sglang-server-concurrency",
        str(max(preset.max_concurrent_rollouts // preset.num_gpus, 1)),
        "--sglang-mem-fraction-static",
        "0.70",
        # Synchronous colocated driver layout
        "--attention-dropout",
        "0.0",
        "--hidden-dropout",
        "0.0",
        "--accumulate-allreduce-grads-in-fp32",
        "--attention-softmax-in-fp32",
        "--attention-backend",
        attention_backend,
        "--colocate",
        "--actor-num-nodes",
        "1",
        "--actor-num-gpus-per-node",
        str(preset.num_gpus),
        "--num-gpus-per-node",
        str(preset.num_gpus),
    ]

    if megatron_to_hf_mode:
        args.extend(["--megatron-to-hf-mode", megatron_to_hf_mode])
    if extra_args:
        args.extend(extra_args)
    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert SFT HF checkpoint to torch_dist and launch Miles QORL RL."
    )
    parser.add_argument(
        "--preset",
        choices=("dev", "full"),
        required=True,
        help="RL training preset (`dev`: 2 GPUs, 150 steps; `full`: 4 GPUs, 800 steps).",
    )
    parser.add_argument(
        "--openenv-env-url",
        required=True,
        help="Remote CPU-host QORL OpenEnv server URL (e.g. http://<cpu-host>:8003).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Post-SFT HF checkpoint directory (or already-converted torch_dist dir).",
    )
    parser.add_argument(
        "--hf-checkpoint",
        type=Path,
        default=None,
        help="HF checkpoint directory when --checkpoint points directly to a torch_dist dir.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional Megatron torch_dist checkpoint dir to resume `--load` from while keeping `--ref-load` anchored to `--checkpoint`.",
    )
    parser.add_argument(
        "--prompt-data",
        type=Path,
        required=True,
        help="Path to Miles RL --prompt-data JSONL produced by build_rl_prompts.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for converted torch_dist, Megatron checkpoints, and HF exports.",
    )
    parser.add_argument(
        "--tito-model",
        choices=("qwen35", "qwen38small"),
        default="qwen35",
        help="Verified Miles TITO tokenizer family (locked at Milestone 3 gate).",
    )
    parser.add_argument(
        "--model-type",
        default=DEFAULT_MODEL_TYPE,
        help=f"Miles scripts/models/<name>.py identifier (default: {DEFAULT_MODEL_TYPE}).",
    )
    parser.add_argument(
        "--miles-root",
        type=Path,
        default=Path(os.getenv("MILES_ROOT", "/root/miles")),
        help="Path to radixark/miles checkout inside the GPU container.",
    )
    parser.add_argument(
        "--megatron-path",
        type=Path,
        default=Path(os.getenv("MEGATRON_PATH", "/root/Megatron-LM")),
        help="Path to Megatron-LM checkout inside the GPU container.",
    )
    parser.add_argument(
        "--megatron-to-hf-mode",
        choices=("raw", "bridge"),
        default=None,
        help="Optional Miles adapter mode (pass `bridge` if static qwen3.5-4B geometry diverges).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Unique QORL_RUN_ID for cross-host log/pg_stat_activity correlation.",
    )
    parser.add_argument(
        "--api-token",
        default=os.getenv("QORL_API_TOKEN", ""),
        help="Optional QORL_API_TOKEN bearer secret.",
    )
    parser.add_argument(
        "--num-rollout",
        type=int,
        default=None,
        help="Optional override for preset --num-rollout.",
    )
    parser.add_argument(
        "--max-concurrent-rollouts",
        type=int,
        default=None,
        help=(
            "Optional override for total concurrent rollouts across SGLang engines "
            "(defaults to preset: 16 for dev, 32 for full to match 16-worker IMDb pool at 2:1)."
        ),
    )
    parser.add_argument(
        "--drift-abort-steps",
        type=int,
        default=3,
        help="Consecutive drift steps before aborting (default: 3; 0 = warn-only).",
    )
    parser.add_argument(
        "--skip-sft",
        action="store_true",
        help="Ablation flag acknowledging --checkpoint is a base model rather than SFT warm-start.",
    )
    parser.add_argument(
        "--attention-backend",
        choices=("auto", "flash", "fused", "unfused"),
        default="auto",
        help=(
            "Megatron attention backend (`auto` uses `flash` on SM90+ and probes "
            "FA2 -> cuDNN fused -> unfused on pre-Hopper GPUs such as A100 SM80)."
        ),
    )
    parser.add_argument(
        "--extra-args",
        default="",
        help="Optional additional CLI flags appended verbatim to Miles train.py.",
    )
    parser.add_argument(
        "--launcher",
        choices=("auto", "ray", "direct"),
        default="auto",
        help="Execution launcher (`ray` via Miles command_utils.execute_train, `direct` python train.py, or `auto`).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print PYTHONPATH, extra_env_vars, conversion command, and train.py args without launching.",
    )
    add_tracker_arguments(parser, default_project="qorl-rl")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    preset = PRESETS[args.preset]
    if args.max_concurrent_rollouts is not None:
        if args.max_concurrent_rollouts < 1:
            raise SystemExit("--max-concurrent-rollouts must be >= 1")
        preset = dataclasses.replace(
            preset, max_concurrent_rollouts=args.max_concurrent_rollouts
        )
    run_id = args.run_id or f"qorl-{preset.name}-{uuid4().hex[:8]}"

    checkpoint = args.checkpoint.resolve()
    output_dir = args.output_dir.resolve()
    prompt_data = args.prompt_data.resolve()
    miles_root = args.miles_root.resolve()
    megatron_path = args.megatron_path.resolve()

    if args.skip_sft:
        print(
            "[warn] --skip-sft enabled: starting RL directly from base checkpoint "
            f"{checkpoint} (ablation mode)."
        )

    already_torch_dist = is_torch_dist_checkpoint(checkpoint)
    if already_torch_dist:
        torch_dist_dir = checkpoint
        hf_checkpoint = (
            args.hf_checkpoint.resolve() if args.hf_checkpoint else checkpoint
        )
    else:
        hf_checkpoint = checkpoint
        torch_dist_dir = output_dir / f"{checkpoint.name}_torch_dist"

    model_args = (
        resolve_model_args(miles_root, args.model_type)
        if not args.dry_run
        or (
            miles_root / "miles" / "utils" / "external_utils" / "model_args_utils.py"
        ).exists()
        else []
    )

    conv_cmd: list[str] | None = None
    if not already_torch_dist and not is_torch_dist_checkpoint(torch_dist_dir):
        conv_cmd = build_conversion_command(
            miles_root=miles_root,
            hf_checkpoint=hf_checkpoint,
            torch_dist_dir=torch_dist_dir,
            model_args=model_args,
            num_gpus=preset.num_gpus,
            megatron_to_hf_mode=args.megatron_to_hf_mode,
        )

    trackers = parse_trackers(args.tracker)
    tracker_run_name = args.tracker_run_name or run_id
    tracking_flags, tracking_env = build_miles_tracking_args(
        trackers=trackers,
        project=args.tracker_project,
        run_name=tracker_run_name,
        output_dir=output_dir,
        tracker_dir=args.tracker_dir,
        wandb_mode=args.wandb_mode,
        wandb_entity=args.wandb_entity,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        trackio_space=args.trackio_space,
        trackio_bucket=args.trackio_bucket,
    )

    combined_extra_args = [
        *tracking_flags,
        *(shlex.split(args.extra_args) if args.extra_args else []),
    ]

    resolved_attn_backend, attn_python_paths, attn_env = resolve_attention_backend(
        args.attention_backend,
        output_dir=output_dir,
        dry_run=args.dry_run,
    )

    train_args = build_train_args(
        preset=preset,
        prompt_data=prompt_data,
        hf_checkpoint=hf_checkpoint,
        torch_dist_checkpoint=torch_dist_dir,
        save_dir=output_dir / "checkpoints",
        save_hf_dir=output_dir / "checkpoints_hf",
        tito_model=args.tito_model,
        model_args=model_args,
        load_checkpoint=args.resume_from.resolve() if args.resume_from else None,
        num_rollout_override=args.num_rollout,
        megatron_to_hf_mode=args.megatron_to_hf_mode,
        drift_abort_steps=args.drift_abort_steps,
        attention_backend=resolved_attn_backend,
        extra_args=combined_extra_args or None,
    )

    pythonpath = build_pythonpath(
        miles_root=miles_root,
        megatron_path=megatron_path,
        existing=os.getenv("PYTHONPATH"),
    )
    if attn_python_paths:
        pythonpath = os.pathsep.join((*attn_python_paths, pythonpath))
    forwarded_env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "VIRTUAL_ENV",
            "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
            "HF_HOME",
            "HF_TOKEN",
            "NVTE_FLASH_ATTN_V2",
            "NVTE_FLASH_ATTN_V3",
            "NVTE_FLASH_ATTN_V4",
        )
        if os.environ.get(key)
    }
    extra_env = {
        **forwarded_env,
        **attn_env,
        **build_extra_env_vars(
            openenv_env_url=args.openenv_env_url,
            run_id=run_id,
            api_token=args.api_token or None,
            max_rollout_time_s=preset.max_rollout_time_s,
            drift_abort_steps=args.drift_abort_steps,
        ),
        **tracking_env,
    }

    train_cmd = [sys.executable, str(miles_root / "train.py"), *train_args]

    if args.dry_run:
        print(f"PYTHONPATH={pythonpath}")
        print(f"EXTRA_ENV_VARS={redact_env_vars(extra_env)}")
        if conv_cmd is not None:
            print("CONVERT_CMD:", " ".join(shlex.quote(c) for c in conv_cmd))
        print("TRAIN_CMD:", " ".join(shlex.quote(c) for c in train_cmd))
        return 0

    proc_env = {**os.environ, "PYTHONPATH": pythonpath, **extra_env}

    if conv_cmd is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[convert] Converting HF checkpoint {hf_checkpoint} -> {torch_dist_dir}")
        subprocess.run(conv_cmd, env=proc_env, check=True)

    use_ray = args.launcher == "ray"
    if args.launcher == "auto":
        try:
            import miles.utils.external_utils.command_utils as _  # noqa: F401

            use_ray = True
        except ImportError:
            use_ray = False

    if use_ray:
        from miles.utils.external_utils import command_utils

        print(
            f"[train] Submitting Miles Ray job (preset={preset.name}, "
            f"gpus={preset.num_gpus}, run_id={run_id})"
        )
        backend = command_utils.ExecuteTrainConfig().create_backend()
        # Model args are injected by Miles execute_train via megatron_model_type
        train_args_without_model = train_args[len(model_args) :]
        backend.execute_train(
            train_args=" ".join(shlex.quote(tok) for tok in train_args_without_model),
            num_gpus_per_node=preset.num_gpus,
            megatron_model_type=args.model_type,
            megatron_path=str(megatron_path),
            extra_env_vars=extra_env,
            extra_python_paths=(
                *attn_python_paths,
                str(TRAIN_DIR),
                str(OPENENV_DIR),
            ),
            job_lifetime="launcher",
        )
        return 0

    print(
        f"[train] Launching Miles train.py --colocate (preset={preset.name}, "
        f"gpus={preset.num_gpus}, run_id={run_id})"
    )
    subprocess.run(train_cmd, env=proc_env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
