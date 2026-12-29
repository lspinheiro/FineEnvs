"""Offline CPU unit tests + optional real-Miles checks for QORL RL hooks."""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

_TRAIN_DIR = str(Path(__file__).resolve().parents[1])
_QORL_ROOT = str(Path(__file__).resolve().parents[2] / "envs" / "qorl")
for _p in (_TRAIN_DIR, _QORL_ROOT):
    if _p not in sys.path:
        sys.path.append(_p)

import anchored_grpo  # noqa: E402
import generate_trajectories  # noqa: E402
import qorl_agent_function  # noqa: E402
import rollout_logger  # noqa: E402
import run_qorl_rl  # noqa: E402
import tracking  # noqa: E402


class _FakeStatus(enum.Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    ABORTED = "aborted"


@dataclasses.dataclass
class _FakeSample:
    Status = _FakeStatus

    reward: float | dict[str, Any] | None = None
    group_index: int | None = 0
    rollout_id: int | None = None
    index: int | None = None
    status: _FakeStatus = _FakeStatus.COMPLETED
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def get_reward_value(self, _args: Any) -> float:
        if isinstance(self.reward, dict):
            return float(self.reward.get("reward", 0.0))
        return 0.0 if self.reward is None else float(self.reward)


# ---------------------------------------------------------------------------
# fallback_rm
# ---------------------------------------------------------------------------


def test_fallback_rm_dual_mode_and_aborted_marking() -> None:
    # Empty list
    assert asyncio.run(qorl_agent_function.fallback_rm(None, [])) == []

    # List containing a reward=None sample -> marked ABORTED, returns 0.0
    s_none = _FakeSample(reward=None, status=_FakeStatus.COMPLETED)
    s_ok = _FakeSample(reward=0.42, status=_FakeStatus.COMPLETED)
    out_list = asyncio.run(qorl_agent_function.fallback_rm(None, [s_none, s_ok]))
    assert out_list == [0.0, pytest.approx(0.42)]
    assert s_none.status == _FakeStatus.ABORTED
    assert s_ok.status == _FakeStatus.COMPLETED

    # Single sample (reward from metadata fallback)
    s_meta = _FakeSample(reward=None, metadata={"reward": -0.5})
    assert asyncio.run(qorl_agent_function.fallback_rm(None, s_meta)) == pytest.approx(
        -0.5
    )
    assert s_meta.status == _FakeStatus.COMPLETED

    # Single sample with no reward anywhere -> ABORTED
    s_single_none = _FakeSample(reward=None, metadata={})
    assert asyncio.run(qorl_agent_function.fallback_rm(None, s_single_none)) == 0.0
    assert s_single_none.status == _FakeStatus.ABORTED


# ---------------------------------------------------------------------------
# anchored_grpo
# ---------------------------------------------------------------------------


def test_anchored_grpo_mixed_group_unscaled() -> None:
    # Group with positive mean: [0.6, 0.2, 0.0, -0.4] -> mean = 0.1 -> anchor = 0.1
    samples = [
        _FakeSample(reward=0.6, group_index=0, rollout_id=0),
        _FakeSample(reward=0.2, group_index=0, rollout_id=1),
        _FakeSample(reward=0.0, group_index=0, rollout_id=2),
        _FakeSample(reward=-0.4, group_index=0, rollout_id=3),
    ]
    raw, adv = anchored_grpo.post_process_rewards(SimpleNamespace(), samples)
    assert raw == pytest.approx([0.6, 0.2, 0.0, -0.4])
    assert adv == pytest.approx([0.5, 0.1, -0.1, -0.5])

    # Group with positive max but negative mean: [0.2, -0.5, -0.5, -0.5] -> anchor = max(0, -0.325) = 0.0
    samples_neg_mean = [
        _FakeSample(reward=0.2, group_index=1, rollout_id=0),
        _FakeSample(reward=-0.5, group_index=1, rollout_id=1),
        _FakeSample(reward=-0.5, group_index=1, rollout_id=2),
        _FakeSample(reward=-0.5, group_index=1, rollout_id=3),
    ]
    _, adv_nm = anchored_grpo.post_process_rewards(SimpleNamespace(), samples_neg_mean)
    assert adv_nm == pytest.approx([0.2, -0.5, -0.5, -0.5])


def test_anchored_grpo_all_nonpositive_effort_conditioned() -> None:
    # max(r) <= 0:
    # - passive keep_default (timed_candidates_used == 0, r=0.0) -> -0.10
    # - passive truncation (timed_candidates_used == 0, r=-0.50) -> min(-0.50, -0.10) = -0.50
    # - explored keep_default (timed_candidates_used == 2, r=0.0) -> 0.0
    # - explored regression (timed_candidates_used == 1, r=-0.30) -> -0.30
    samples = [
        _FakeSample(
            reward=0.0,
            group_index=7,
            rollout_id=0,
            metadata={"agent_metrics": {"timed_candidates_used": 0}},
        ),
        _FakeSample(
            reward=-0.5,
            group_index=7,
            rollout_id=1,
            metadata={"agent_metrics": {"timed_candidates_used": 0}},
        ),
        _FakeSample(
            reward=0.0,
            group_index=7,
            rollout_id=2,
            metadata={"agent_metrics": {"timed_candidates_used": 2}},
        ),
        _FakeSample(
            reward=-0.3,
            group_index=7,
            rollout_id=3,
            metadata={"agent_metrics": {"timed_candidates_used": 1}},
        ),
    ]
    raw, adv = anchored_grpo.post_process_rewards(SimpleNamespace(), samples)
    assert raw == pytest.approx([0.0, -0.5, 0.0, -0.3])
    assert adv == pytest.approx([-0.10, -0.50, 0.0, -0.30])


def test_anchored_grpo_multi_segment_and_missing_group_index() -> None:
    # Rollout 0 has 2 sibling segments (reward=0.4), rollout 1 has 1 segment (reward=0.0).
    # Mean across the 2 rollouts (NOT 3 segments!) is 0.2 -> advantages: +0.2, +0.2, -0.2
    samples = [
        _FakeSample(reward=0.4, group_index=3, rollout_id=100),
        _FakeSample(reward=0.4, group_index=3, rollout_id=100),
        _FakeSample(reward=0.0, group_index=3, rollout_id=101),
    ]
    _, adv = anchored_grpo.post_process_rewards(SimpleNamespace(), samples)
    assert adv == pytest.approx([0.2, 0.2, -0.2])

    # Missing group_index must assert
    with pytest.raises(AssertionError, match="group_index"):
        anchored_grpo.post_process_rewards(
            SimpleNamespace(), [_FakeSample(reward=0.1, group_index=None)]
        )


# ---------------------------------------------------------------------------
# rollout_logger
# ---------------------------------------------------------------------------


def test_rollout_logger_none_guard_metrics_and_3step_drift_abort() -> None:
    rollout_logger.reset_drift_state()
    args = SimpleNamespace(drift_abort_steps=3)

    # None guard returns False immediately
    assert rollout_logger.log_rollout(0, args, [], None, 1.0) is False

    # Normal step mutates dict in place and returns False
    clean_samples = [
        _FakeSample(
            reward=0.4,
            group_index=0,
            rollout_id=0,
            metadata={
                "agent_metrics": {
                    "timed_candidates_used": 2,
                    "hint_applied_count": 2,
                    "hint_ignored_count": 0,
                    "default_equiv_count": 0,
                    "timeout_count": 0,
                    "tie_band_hit": False,
                    "keep_default": False,
                    "selected_speedup": 1.5,
                    "default_median_ms": 120.0,
                    "default_disp_ratio": 1.02,
                    "default_adj_gt5pct": False,
                }
            },
        ),
        _FakeSample(
            reward=0.0,
            group_index=0,
            rollout_id=1,
            metadata={
                "agent_metrics": {
                    "timed_candidates_used": 2,
                    "hint_applied_count": 1,
                    "hint_ignored_count": 1,
                    "default_equiv_count": 1,
                    "timeout_count": 0,
                    "tie_band_hit": True,
                    "keep_default": True,
                    "selected_speedup": 1.0,
                    "default_median_ms": 10.0,  # < 20ms: excluded from drift guard!
                    "default_disp_ratio": 1.40,
                    "default_adj_gt5pct": True,
                }
            },
        ),
    ]
    extra: dict[str, Any] = {}
    ret = rollout_logger.log_rollout(1, args, clean_samples, extra, 12.5)
    assert ret is False
    assert extra["qorl/hint_applied_rate"] == pytest.approx(0.75)
    assert extra["qorl/hint_ignored_rate"] == pytest.approx(0.25)
    assert extra["qorl/keep_default_rate"] == pytest.approx(0.5)
    assert extra["qorl/tie_band_rate"] == pytest.approx(0.5)
    assert extra["qorl/nonzero_adv_group_frac"] == pytest.approx(1.0)
    # 10 ms query is ignored by drift guard -> drift rate is 0.0
    assert extra["qorl/default_adj_gt5pct_rate"] == pytest.approx(0.0)

    # 3 consecutive drift steps (> 5% on >= 20ms queries) trigger RuntimeError on step 3
    drifting_sample = [
        _FakeSample(
            reward=0.0,
            group_index=0,
            rollout_id=0,
            metadata={
                "agent_metrics": {
                    "timed_candidates_used": 1,
                    "default_median_ms": 80.0,
                    "default_disp_ratio": 1.15,
                    "default_adj_gt5pct": True,
                }
            },
        )
    ]
    assert rollout_logger.log_rollout(2, args, drifting_sample, {}, 5.0) is False
    assert rollout_logger.log_rollout(3, args, drifting_sample, {}, 5.0) is False
    with pytest.raises(RuntimeError, match="drift guard"):
        rollout_logger.log_rollout(4, args, drifting_sample, {}, 5.0)

    # Clean step resets streak; drift_abort_steps=0 is warn-only
    rollout_logger.reset_drift_state()
    warn_only = SimpleNamespace(drift_abort_steps=0)
    for step in range(5):
        assert (
            rollout_logger.log_rollout(step, warn_only, drifting_sample, {}, 1.0)
            is False
        )
    rollout_logger.reset_drift_state()


# ---------------------------------------------------------------------------
# qorl_agent_function (base_url parsing, openai_session_url, extra_body, preflight, abort)
# ---------------------------------------------------------------------------


def test_agent_function_url_parsing_and_run_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        qorl_agent_function.parse_session_id("http://127.0.0.1:9000/sessions/sess-42")
        == "sess-42"
    )
    assert (
        qorl_agent_function.parse_session_id("http://127.0.0.1:9000/sessions/abc_1/v1")
        == "abc_1"
    )
    assert qorl_agent_function.parse_session_id("http://127.0.0.1:9000/v1") is None

    # Inject fake miles.rollout.agentic.session.openai_session_url
    called_session_urls: list[str] = []
    fake_miles = types.ModuleType("miles")
    fake_rollout = types.ModuleType("miles.rollout")
    fake_agentic = types.ModuleType("miles.rollout.agentic")
    fake_session = types.ModuleType("miles.rollout.agentic.session")

    def _fake_openai_session_url(url: str) -> str:
        called_session_urls.append(url)
        return f"{url}/v1"

    fake_session.openai_session_url = _fake_openai_session_url  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "miles", fake_miles)
    monkeypatch.setitem(sys.modules, "miles.rollout", fake_rollout)
    monkeypatch.setitem(sys.modules, "miles.rollout.agentic", fake_agentic)
    monkeypatch.setitem(sys.modules, "miles.rollout.agentic.session", fake_session)

    # Inject fake client.run_llm_episode capturing kwargs
    captured: dict[str, Any] = {}
    fake_client_mod = types.ModuleType("client")

    async def _fake_run_llm_episode(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return SimpleNamespace(
            query_id="1a",
            split="ceb_train",
            episode_id=kwargs["episode_id"],
            run_id=kwargs["run_id"],
            reward=0.35,
            done=True,
            terminal_reason="finish",
            turns=[],
            telemetry={"timed_candidates_used": 2, "default_median_ms": 110.0},
            total_tool_time_s=4.25,
            infra_error=None,
        )

    fake_client_mod.run_llm_episode = _fake_run_llm_episode  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "client", fake_client_mod)
    monkeypatch.setenv("OPENENV_ENV_URL", "http://cpu-host:8003")
    monkeypatch.setenv("QORL_RUN_ID", "run-xyz")

    prompt = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "optimize"},
    ]
    req_kwargs = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
    out = asyncio.run(
        qorl_agent_function.run(
            base_url="http://127.0.0.1:9001/sessions/ep-99",
            prompt=prompt,
            request_kwargs=req_kwargs,
            metadata={"query_id": "1a", "split": "ceb_train"},
        )
    )

    assert called_session_urls == ["http://127.0.0.1:9001/sessions/ep-99"]
    assert captured["episode_id"] == "ep-99"
    assert captured["run_id"] == "run-xyz"
    assert captured["initial_messages"] == prompt
    assert captured["extra_body"] == req_kwargs
    assert (
        str(captured["llm_client"].base_url).rstrip("/")
        == "http://127.0.0.1:9001/sessions/ep-99/v1"
    )
    assert out["reward"] == pytest.approx(0.35)
    assert "raw_reward" not in out
    assert out["agent_metrics"]["total_tool_time"] == pytest.approx(4.25)
    assert out["agent_metrics"]["timed_candidates_used"] == 2


def test_agent_function_preflight_and_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    max_envs_box = {"val": 128}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/metrics":
            return httpx.Response(
                200,
                json={
                    "schema_version": "1.0",
                    "pg_version": "16.8",
                    "pg_hint_plan_version": "1.6.1",
                    "db_profile": "imdb",
                    "manifest_sha256": "deadbeef",
                    "pool_size": 8,
                    "max_concurrent_envs": max_envs_box["val"],
                },
            )
        if request.url.path == "/sessions/cancel_all":
            return httpx.Response(200, json={"cancelled_sessions": 2})
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_async_client(transport=transport, **kw),
    )
    monkeypatch.setenv("OPENENV_ENV_URL", "http://cpu-host:8003")
    monkeypatch.setenv("QORL_RUN_ID", "run-abort-test")

    full_args = SimpleNamespace(
        rollout_batch_size=8,
        n_samples_per_prompt=8,
        sglang_server_concurrency=16,
        actor_num_gpus_per_node=4,
        rollout_num_gpus_per_engine=1,
    )
    asyncio.run(qorl_agent_function.preflight(full_args))
    asyncio.run(qorl_agent_function.abort(SimpleNamespace()))

    max_envs_box["val"] = 32
    with pytest.raises(RuntimeError, match="exceeds OpenEnv server max_concurrent_envs"):
        asyncio.run(qorl_agent_function.preflight(full_args))

    assert ("GET", "http://cpu-host:8003/health") in calls
    assert ("GET", "http://cpu-host:8003/metrics") in calls
    assert (
        "POST",
        "http://cpu-host:8003/sessions/cancel_all?run_id=run-abort-test",
    ) in calls


# ---------------------------------------------------------------------------
# generate_trajectories filtering contract (Milestone 4 explicit check)
# ---------------------------------------------------------------------------


def test_generate_trajectories_rejects_partial_ignored_and_infra_errors() -> None:
    partial_ep = {
        "done": True,
        "reward": 0.5,
        "infra_error": None,
        "messages": [{"role": "user", "content": "q"}],
        "turns": [
            {
                "tool_name": "evaluate_candidate",
                "payload": {
                    "candidate_id": "cand_1",
                    "hint_status": "PARTIAL_IGNORED",
                    "eval_status": "MEASURED",
                    "speedup": 1.8,
                },
                "hint_status": "PARTIAL_IGNORED",
                "eval_status": "MEASURED",
                "speedup": 1.8,
                "done": False,
            },
            {
                "tool_name": "finish",
                "arguments": {"candidate_id": "cand_1"},
                "payload": {"ok": True, "selected_candidate_id": "cand_1"},
                "done": True,
                "reward": 0.5,
            },
        ],
    }
    cat, _ = generate_trajectories.classify_trajectory(partial_ep)
    assert cat == "reject"

    infra_ep = {**partial_ep, "infra_error": "SESSION_CANCELLED"}
    cat, _ = generate_trajectories.classify_trajectory(infra_ep)
    assert cat == "reject"


# ---------------------------------------------------------------------------
# run_qorl_rl launcher flag contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "preset_name,expected_gpus,expected_steps", [("dev", 2, 150), ("full", 4, 800)]
)
def test_run_qorl_rl_flag_contract(
    tmp_path: Path, preset_name: str, expected_gpus: int, expected_steps: int
) -> None:
    preset = run_qorl_rl.PRESETS[preset_name]
    assert preset.num_gpus == expected_gpus
    assert preset.num_rollout == expected_steps

    args_list = run_qorl_rl.build_train_args(
        preset=preset,
        prompt_data=tmp_path / "ceb_train.jsonl",
        hf_checkpoint=tmp_path / "sft_hf",
        torch_dist_checkpoint=tmp_path / "sft_torch_dist",
        save_dir=tmp_path / "ckpt",
        save_hf_dir=tmp_path / "ckpt_hf",
        tito_model="qwen35",
        model_args=["--num-layers", "32"],
    )

    # Mandatory flags present
    joined = " ".join(args_list)
    for required in (
        "--colocate",
        "--use-session-server v2",
        "--session-fit-max-seq-len",
        "--tito-model qwen35",
        "--sglang-reasoning-parser qwen3",
        "--sglang-tool-call-parser qwen3_coder",
        "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate",
        "--custom-agent-function-path qorl_agent_function.run",
        "--custom-rm-path qorl_agent_function.fallback_rm",
        "--custom-reward-post-process-path anchored_grpo.post_process_rewards",
        "--custom-rollout-log-function-path rollout_logger.log_rollout",
        "--input-key prompt",
        "--metadata-key metadata",
        "--use-kl-loss",
        "--kl-loss-coef 0.01",
        "--rollout-top-p 1.0",
        "--rollout-top-k -1",
        "--length-penalty-coeff 0",
        "--rollout-num-gpus-per-engine 1",
        "--sglang-server-concurrency",
        "--sglang-mem-fraction-static 0.70",
        "--save-hf",
    ):
        assert required in joined, f"Missing required Miles flag: {required}"
    save_hf_val = args_list[args_list.index("--save-hf") + 1]
    assert save_hf_val.endswith("step_{rollout_id}"), save_hf_val
    conc_val = int(args_list[args_list.index("--sglang-server-concurrency") + 1])
    assert conc_val == (preset.rollout_batch_size * preset.n_samples_per_prompt) // preset.num_gpus

    # Forbidden flags MUST be omitted
    for forbidden in (
        "--normalize-advantages",
        "--calculate-per-token-loss",
        "--dynamic-sampling-filter-path",
    ):
        assert forbidden not in args_list, f"Forbidden Miles flag present: {forbidden}"


# ---------------------------------------------------------------------------
# GPU-container real-Miles contract checks
# ---------------------------------------------------------------------------


def test_real_miles_reward_shaping_parity() -> None:
    """Verify anchored_grpo directly against real Miles Sample & reward_shaping."""
    types_mod = pytest.importorskip("miles.utils.types")
    pytest.importorskip("miles.rollout.reward_shaping")

    Sample = types_mod.Sample
    samples = [
        Sample(reward=0.6, group_index=0, rollout_id=0),
        Sample(reward=0.0, group_index=0, rollout_id=1),
        Sample(
            reward=0.0,
            group_index=1,
            rollout_id=2,
            metadata={"agent_metrics": {"timed_candidates_used": 0}},
        ),
        Sample(
            reward=0.0,
            group_index=1,
            rollout_id=3,
            metadata={"agent_metrics": {"timed_candidates_used": 2}},
        ),
    ]
    raw, adv = anchored_grpo.post_process_rewards(SimpleNamespace(), samples)
    assert raw == pytest.approx([0.6, 0.0, 0.0, 0.0])
    assert adv == pytest.approx([0.3, -0.3, -0.1, 0.0])


# ---------------------------------------------------------------------------
# Opt-in experiment tracking (`tracking.py`, SFT, RL, rollout_logger, eval)
# ---------------------------------------------------------------------------


def test_parse_trackers_and_sft_miles_flag_builders(tmp_path: Path) -> None:
    assert tracking.parse_trackers("none") == ()
    assert tracking.parse_trackers("") == ()
    assert tracking.parse_trackers("wandb, trackio, wandb") == ("wandb", "trackio")
    with pytest.raises(ValueError, match="Unknown tracker"):
        tracking.parse_trackers("unknown_tool")

    # Default none -> no flags, report_to="none"
    sft_kw, sft_env = tracking.build_sft_tracking_kwargs(
        trackers=(), project="qorl", run_name="r0", output_dir=tmp_path
    )
    assert sft_kw == {"report_to": "none"}
    assert sft_env == {}

    miles_flags, miles_env = tracking.build_miles_tracking_args(
        trackers=(), project="qorl", run_name="r0", output_dir=tmp_path
    )
    assert miles_flags == []
    assert miles_env == {}

    # Combined wandb + trackio for SFT
    sft_kw2, sft_env2 = tracking.build_sft_tracking_kwargs(
        trackers=("wandb", "trackio"),
        project="qorl-sft",
        run_name="sft-run1",
        output_dir=tmp_path,
        wandb_mode="offline",
        wandb_entity="my-team",
        trackio_space="my-org/qorl-trackio",
    )
    assert sft_kw2["report_to"] == ["wandb", "trackio"]
    assert sft_kw2["project"] == "qorl-sft"
    assert sft_kw2["trackio_space_id"] == "my-org/qorl-trackio"
    assert sft_env2["WANDB_MODE"] == "offline"
    assert sft_env2["WANDB_ENTITY"] == "my-team"
    assert sft_env2["TRACKIO_DIR"].endswith("/trackio")

    # Combined wandb + tensorboard + mlflow + trackio for Miles RL
    miles_flags2, miles_env2 = tracking.build_miles_tracking_args(
        trackers=("wandb", "tensorboard", "mlflow", "trackio"),
        project="qorl-rl",
        run_name="rl-dev-1",
        output_dir=tmp_path,
        wandb_mode="offline",
        mlflow_tracking_uri="http://mlflow:5000",
        trackio_space="my-org/qorl-trackio",
    )
    joined = " ".join(miles_flags2)
    assert "--use-wandb --wandb-project qorl-rl" in joined
    assert "--wandb-mode offline" in joined
    assert (
        "--use-tensorboard --tb-project-name qorl-rl --tb-experiment-name rl-dev-1"
        in joined
    )
    assert (
        "--use-mlflow --mlflow-experiment-name qorl-rl --mlflow-run-name rl-dev-1"
        in joined
    )
    assert "--mlflow-tracking-uri http://mlflow:5000" in joined
    assert miles_env2["TENSORBOARD_DIR"].endswith("/tensorboard/rl-dev-1")
    assert miles_env2["QORL_TRACKIO_ENABLED"] == "1"
    assert miles_env2["QORL_TRACKIO_SPACE_ID"] == "my-org/qorl-trackio"


def test_log_scalars_once_and_rollout_trackio_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[tuple[str, Any]] = []

    fake_wandb = types.ModuleType("wandb")
    fake_wandb.init = lambda **kw: events.append(("wandb.init", kw))  # type: ignore[attr-defined]
    fake_wandb.log = lambda data, step=None: events.append(("wandb.log", (data, step)))  # type: ignore[attr-defined]
    fake_wandb.finish = lambda: events.append(("wandb.finish", None))  # type: ignore[attr-defined]

    fake_trackio = types.ModuleType("trackio")
    fake_trackio.init = lambda **kw: events.append(("trackio.init", kw))  # type: ignore[attr-defined]
    fake_trackio.log = lambda data, step=None: events.append(
        ("trackio.log", (data, step))
    )  # type: ignore[attr-defined]
    fake_trackio.finish = lambda: events.append(("trackio.finish", None))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setitem(sys.modules, "trackio", fake_trackio)

    logged = tracking.log_scalars_once(
        trackers=("wandb", "trackio"),
        metrics={
            "eval/single/geomean_speedup": 1.45,
            "calibration/passed": True,
            "label": "ignored",
        },
        project="qorl-eval",
        run_name="job-step-800",
        step=800,
        config={"split": "job"},
        tracker_dir=tmp_path,
        wandb_mode="offline",
        trackio_space="org/space",
    )
    assert logged == ["wandb", "trackio"]
    assert (
        "wandb.log",
        ({"eval/single/geomean_speedup": 1.45, "calibration/passed": 1.0}, 800),
    ) in events
    assert (
        "trackio.log",
        ({"eval/single/geomean_speedup": 1.45, "calibration/passed": 1.0}, 800),
    ) in events

    # Verify rollout_logger mirrors qorl/* into Trackio when QORL_TRACKIO_ENABLED=1
    events.clear()
    rollout_logger.reset_drift_state()
    monkeypatch.setenv("QORL_TRACKIO_ENABLED", "1")
    monkeypatch.setenv("QORL_TRACKIO_PROJECT", "qorl-rl")
    monkeypatch.setenv("QORL_TRACKIO_RUN_NAME", "rl-dev")

    extra: dict[str, Any] = {}
    ret = rollout_logger.log_rollout(
        5,
        SimpleNamespace(drift_abort_steps=3),
        [_FakeSample(reward=0.2, group_index=0, rollout_id=0)],
        extra,
        3.0,
    )
    assert ret is False
    assert any(
        kind == "trackio.init" and payload["project"] == "qorl-rl"
        for kind, payload in events
    )
    assert any(
        kind == "trackio.log"
        and payload[1] == 5
        and "qorl/median_speedup" in payload[0]
        for kind, payload in events
    )
    rollout_logger.reset_drift_state()


def test_miles_tracking_forwards_env_secrets_and_redacts_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "wb-secret-123")
    monkeypatch.setenv("HF_TOKEN", "hf-secret-456")

    flags, env_vars = tracking.build_miles_tracking_args(
        trackers=("wandb", "trackio"),
        project="qorl",
        run_name="rl-1",
        output_dir=tmp_path,
    )
    # Secrets forwarded in runtime_env dict, NEVER placed on CLI argv
    assert "wb-secret-123" not in " ".join(flags)
    assert "--wandb-key" not in flags
    assert env_vars["WANDB_API_KEY"] == "wb-secret-123"
    assert env_vars["HF_TOKEN"] == "hf-secret-456"

    redacted = tracking.redact_env_vars(
        {**env_vars, "QORL_API_TOKEN": "tok-789", "QORL_RUN_ID": "rl-1"}
    )
    assert redacted["WANDB_API_KEY"] == "***REDACTED***"
    assert redacted["HF_TOKEN"] == "***REDACTED***"
    assert redacted["QORL_API_TOKEN"] == "***REDACTED***"
    assert redacted["QORL_RUN_ID"] == "rl-1"


def test_build_pythonpath_excludes_qorl_env_dir_to_avoid_shadowing_openenv(
    tmp_path: Path,
) -> None:
    pp = run_qorl_rl.build_pythonpath(
        miles_root=tmp_path / "miles",
        megatron_path=tmp_path / "megatron",
        existing=f"{run_qorl_rl.QORL_ENV_DIR}{os.pathsep}/extra/path",
    )
    entries = pp.split(os.pathsep)
    assert str(run_qorl_rl.TRAIN_DIR) in entries
    assert str(run_qorl_rl.OPENENV_DIR) in entries
    assert str(run_qorl_rl.QORL_ENV_DIR) not in entries
    assert "/extra/path" in entries


def test_run_qorl_rl_resume_from_overrides_load_without_duplicating_flag(
    tmp_path: Path,
) -> None:
    sft_td = tmp_path / "sft_torch_dist"
    resume_td = tmp_path / "resume_step_100"
    args_list = run_qorl_rl.build_train_args(
        preset=run_qorl_rl.PRESETS["dev"],
        prompt_data=tmp_path / "ceb.jsonl",
        hf_checkpoint=tmp_path / "sft_hf",
        torch_dist_checkpoint=sft_td,
        load_checkpoint=resume_td,
        save_dir=tmp_path / "ckpt",
        save_hf_dir=tmp_path / "ckpt_hf",
        tito_model="qwen35",
        model_args=[],
    )
    assert args_list.count("--load") == 1
    assert args_list[args_list.index("--load") + 1] == str(resume_td)
    assert args_list[args_list.index("--ref-load") + 1] == str(sft_td)


def test_resolve_attention_backend_probes_and_falls_back_on_sm80(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Explicit overrides and SM90+ stay on flash without probing
    assert run_qorl_rl.resolve_attention_backend("fused") == ("fused", (), {})
    assert run_qorl_rl.resolve_attention_backend("auto", dry_run=True) == (
        "flash",
        (),
        {},
    )

    monkeypatch.setattr(run_qorl_rl, "_detect_cuda_capability", lambda: (9, 0))
    assert run_qorl_rl.resolve_attention_backend("auto") == ("flash", (), {})

    # SM80: native NVTE_FLASH_ATTN_V4=0 fails -> FA2 via flash_attn.cute shim succeeds
    monkeypatch.setattr(run_qorl_rl, "_detect_cuda_capability", lambda: (8, 0))
    probed: list[tuple[dict[str, str], Path | None]] = []

    def _fake_probe(
        env: dict[str, str], *, leading_pythonpath: Path | None = None
    ) -> tuple[bool, str]:
        probed.append((env, leading_pythonpath))
        if leading_pythonpath is not None:
            return True, ""
        return False, "AssertionError: Unsupported compute capability"

    monkeypatch.setattr(run_qorl_rl, "_probe_te_attention", _fake_probe)
    backend, extra_paths, env = run_qorl_rl.resolve_attention_backend(
        "auto", output_dir=tmp_path
    )
    assert backend == "flash"
    assert len(extra_paths) == 1
    assert (Path(extra_paths[0]) / "sitecustomize.py").is_file()
    # Never leak NVTE_FLASH_ATTN/FUSED/UNFUSED into Megatron's environment;
    # Megatron's LanguageModule._set_attention_backend() manages them from --attention-backend.
    assert env == {}
    assert len(probed) == 2
