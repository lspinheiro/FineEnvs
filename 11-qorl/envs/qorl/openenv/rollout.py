"""Thin CLI over client.py for scripted and live-LLM QORL rollouts."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

_OPENENV_DIR = str(Path(__file__).resolve().parent)
if _OPENENV_DIR not in sys.path:
    sys.path.insert(0, _OPENENV_DIR)

from client import EpisodeResult, run_llm_episode, run_scripted_episode  # noqa: E402

_PARENTS = Path(__file__).resolve().parents
load_dotenv(_PARENTS[min(4, len(_PARENTS) - 1)] / ".env")


def _print_result(result: EpisodeResult) -> None:
    print("=" * 80)
    print(
        f"Query: {result.query_id} (split={result.split}) | "
        f"episode_id={result.episode_id} | run_id={result.run_id}"
    )
    print("=" * 80)
    for t in result.turns:
        args_str = json.dumps(t.arguments, sort_keys=True)
        speedup_str = f"{t.speedup:.3f}x" if t.speedup is not None else "-"
        print(
            f"[turn {t.turn:02d}] tool={t.tool_name} args={args_str} | "
            f"hint_status={t.hint_status or '-'} eval_status={t.eval_status or '-'} "
            f"speedup={speedup_str} done={t.done} reward={t.reward}"
        )
        if t.error:
            print(f"          error={t.error}")
    print("-" * 80)
    print(
        f"FINAL done={result.done} terminal_reason={result.terminal_reason} "
        f"reward={result.reward} total_tool_time_s={result.total_tool_time_s:.3f}"
    )
    if result.infra_error:
        print(f"INFRA_ERROR: {result.infra_error}")


def _build_llm_client(model: str, base_url: str | None) -> tuple[AsyncOpenAI, str]:
    if base_url:
        api_key = (
            os.environ.get("OPENAI_API_KEY") or os.environ.get("HF_TOKEN") or "EMPTY"
        )
        return AsyncOpenAI(api_key=api_key, base_url=base_url), base_url
    if ":" in model:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit(
                "HF_TOKEN is required when ROLLOUT_MODEL uses ':provider' HF Router syntax"
            )
        return AsyncOpenAI(
            api_key=token, base_url="https://router.huggingface.co/v1"
        ), "hf-router"
    token = os.environ.get("OPENAI_API_KEY")
    if not token:
        raise SystemExit(
            "OPENAI_API_KEY (or --base-url) is required for live LLM rollout"
        )
    return AsyncOpenAI(api_key=token), "openai"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a QORL rollout against an OpenEnv server."
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("OPENENV_URL", "http://127.0.0.1:8003"),
        help="OpenEnv QORL server base URL.",
    )
    parser.add_argument(
        "--query-id", default=None, help="Benchmark query_id (default: first query)."
    )
    parser.add_argument(
        "--split", default="small", help="Benchmark split (default: small)."
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("ROLLOUT_MODEL", ""),
        help="OpenAI-compatible model ID. Defaults to --scripted when unset.",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", ""),
        help="Optional OpenAI-compatible inference base URL.",
    )
    parser.add_argument(
        "--api-token",
        default=os.environ.get("QORL_API_TOKEN", ""),
        help="Optional Bearer token for the QORL OpenEnv server.",
    )
    parser.add_argument(
        "--scripted",
        action="store_true",
        help="Run a deterministic scripted multi-turn rollout (no LLM required).",
    )
    parser.add_argument(
        "--max-turns", type=int, default=15, help="Max episode tool turns."
    )
    return parser.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> int:
    use_scripted = args.scripted or not args.model.strip()
    api_token = args.api_token or None

    if use_scripted:
        result = await run_scripted_episode(
            env_url=args.url,
            query_id=args.query_id,
            split=args.split,
            api_token=api_token,
        )
    else:
        llm, provider = _build_llm_client(args.model, args.base_url or None)
        print(
            f"OpenEnv server: {args.url} | provider: {provider} | model: {args.model}"
        )
        result = await run_llm_episode(
            env_url=args.url,
            llm_client=llm,
            model=args.model,
            query_id=args.query_id,
            split=args.split,
            api_token=api_token,
            max_turns=args.max_turns,
        )

    _print_result(result)
    if not result.done or result.reward is None or result.infra_error is not None:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
