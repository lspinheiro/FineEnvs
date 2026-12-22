#!/usr/bin/env python3
"""Pure HF/TRL SFT warm-start with cumulative assistant-only masking over Miles fixed Jinja."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
import re
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_TRAIN_DIR = str(Path(__file__).resolve().parent)
if _TRAIN_DIR not in sys.path:
    sys.path.append(_TRAIN_DIR)

from tracking import (  # noqa: E402
    add_tracker_arguments,
    build_sft_tracking_kwargs,
    parse_trackers,
)

# Expected HF config.json geometry matching Miles' `scripts/models/qwen3.5-4B.py`.
QWEN35_4B_EXPECTED_GEOMETRY: dict[str, int | float] = {
    "hidden_size": 2560,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "num_hidden_layers": 32,
    "intermediate_size": 9216,
    "rms_norm_eps": 1e-6,
    "vocab_size": 248320,
    "rope_theta": 10000000,
}

DEFAULT_BASE_MODEL = "empero-ai/Qwen3.8-4B-Distill"
DEFAULT_MAX_LENGTH = 16384
DEFAULT_EPOCHS = 2
DEFAULT_MICRO_BATCH_SIZE = 1
DEFAULT_GRAD_ACCUM = 8
DEFAULT_LEARNING_RATE = 1e-5
DEFAULT_WARMUP_RATIO = 0.05
DEFAULT_WEIGHT_DECAY = 0.01

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _extract_text_config(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Unwrap multimodal `text_config` and nested `rope_parameters` like Miles' hf_validate_args."""
    cfg = copy.deepcopy(config_dict)
    if isinstance(cfg.get("text_config"), dict):
        cfg = copy.deepcopy(cfg["text_config"])

    rope_params = cfg.get("rope_parameters")
    if isinstance(rope_params, dict):
        if "rope_theta" in rope_params:
            cfg["rope_theta"] = rope_params["rope_theta"]
        else:
            for entry in rope_params.values():
                if isinstance(entry, dict) and "rope_theta" in entry:
                    cfg["rope_theta"] = entry["rope_theta"]
                    break
    return cfg


def validate_qwen35_4b_config(config_dict: dict[str, Any]) -> list[str]:
    """Verify HF config.json matches Miles' qwen3.5-4B geometry; return mismatch strings."""
    cfg = _extract_text_config(config_dict)
    mismatches: list[str] = []
    for key, expected in QWEN35_4B_EXPECTED_GEOMETRY.items():
        if key not in cfg or cfg[key] is None:
            continue
        actual = cfg[key]
        if isinstance(expected, float):
            if not math.isclose(float(actual), expected, rel_tol=1e-6, abs_tol=1e-12):
                mismatches.append(f"{key}: expected {expected}, found {actual}")
        elif actual != expected:
            mismatches.append(f"{key}: expected {expected}, found {actual}")
    return mismatches


def _normalize_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Ensure tool arguments are always a Python dict (`{}` for zero-arg tools)."""
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, dict):
        return copy.deepcopy(raw_args)
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def normalize_messages_for_template(
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize reasoning_content and dict tool arguments for Miles fixed Qwen templates."""
    normalized: list[dict[str, Any]] = []
    for raw in messages:
        msg = copy.deepcopy(raw)
        if msg.get("role") == "assistant":
            content_text = msg["content"] if isinstance(msg.get("content"), str) else ""
            existing_reasoning = ""
            if isinstance(msg.get("reasoning_content"), str):
                existing_reasoning = msg["reasoning_content"]
            elif isinstance(msg.get("reasoning"), str):
                existing_reasoning = msg["reasoning"]
            msg.pop("reasoning", None)

            extracted = [
                m.group(1).strip()
                for m in _THINK_BLOCK_RE.finditer(content_text)
                if m.group(1).strip()
            ]
            cleaned = _THINK_BLOCK_RE.sub("", content_text).strip()
            cleaned = cleaned.replace("<think>", "").replace("</think>", "").strip()

            parts: list[str] = []
            if existing_reasoning.strip():
                parts.append(existing_reasoning.strip())
            for block in extracted:
                if block and block not in parts:
                    parts.append(block)

            msg["reasoning_content"] = "\n\n".join(parts)
            msg["content"] = cleaned

            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                norm_calls: list[dict[str, Any]] = []
                for idx, tc in enumerate(tool_calls):
                    if not isinstance(tc, dict):
                        continue
                    fn = (
                        tc.get("function")
                        if isinstance(tc.get("function"), dict)
                        else tc
                    )
                    norm_calls.append(
                        {
                            "id": str(tc.get("id") or f"call_{idx + 1}"),
                            "type": "function",
                            "function": {
                                "name": str(fn.get("name") or ""),
                                "arguments": _normalize_tool_arguments(
                                    fn.get("arguments")
                                ),
                            },
                        }
                    )
                msg["tool_calls"] = norm_calls
        normalized.append(msg)
    return normalized


def render_chat_template_jinja(
    template_source: str,
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    add_generation_prompt: bool = False,
    preserve_thinking: bool = True,
    enable_thinking: bool = True,
    extra_template_kwargs: dict[str, Any] | None = None,
) -> str:
    """Render a HuggingFace/Miles Jinja chat template directly via jinja2."""
    from jinja2 import StrictUndefined
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def _raise_exception(message: str) -> None:
        raise ValueError(f"Chat template error: {message}")

    def _tojson(value: Any, ensure_ascii: bool = False, **kwargs: Any) -> str:
        return json.dumps(value, ensure_ascii=ensure_ascii, **kwargs)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        undefined=StrictUndefined,
        extensions=["jinja2.ext.loopcontrols"],
    )
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception

    compiled = env.from_string(template_source)
    ctx: dict[str, Any] = {
        "messages": normalize_messages_for_template(messages),
        "tools": list(tools) if tools else None,
        "add_generation_prompt": add_generation_prompt,
        "preserve_thinking": preserve_thinking,
        "enable_thinking": enable_thinking,
        "add_vision_id": False,
    }
    if extra_template_kwargs:
        ctx.update(extra_template_kwargs)
    return compiled.render(**ctx)


def compute_assistant_char_spans(
    messages: Sequence[dict[str, Any]],
    template_source: str,
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    preserve_thinking: bool = True,
    enable_thinking: bool = True,
    extra_template_kwargs: dict[str, Any] | None = None,
    supervise_trailing_newline: bool = False,
) -> tuple[str, list[tuple[int, int]]]:
    """Render full text and return verified cumulative assistant character spans.

    Raises ValueError if any intermediate rendered prefix fails strict prefix monotonicity.
    """
    norm_messages = normalize_messages_for_template(messages)
    full_text = render_chat_template_jinja(
        template_source,
        norm_messages,
        tools=tools,
        add_generation_prompt=False,
        preserve_thinking=preserve_thinking,
        enable_thinking=enable_thinking,
        extra_template_kwargs=extra_template_kwargs,
    )

    spans: list[tuple[int, int]] = []
    prev_end = 0

    for idx, msg in enumerate(norm_messages):
        if msg.get("role") != "assistant":
            continue

        prompt_prefix = render_chat_template_jinja(
            template_source,
            norm_messages[:idx],
            tools=tools,
            add_generation_prompt=True,
            preserve_thinking=preserve_thinking,
            enable_thinking=enable_thinking,
            extra_template_kwargs=extra_template_kwargs,
        )
        turn_end_prefix = render_chat_template_jinja(
            template_source,
            norm_messages[: idx + 1],
            tools=tools,
            add_generation_prompt=False,
            preserve_thinking=preserve_thinking,
            enable_thinking=enable_thinking,
            extra_template_kwargs=extra_template_kwargs,
        )

        if not full_text.startswith(prompt_prefix):
            raise ValueError(
                f"Prefix-rollback violation at assistant turn {idx}: "
                "add_generation_prompt prefix is not a strict prefix of full conversation."
            )
        if not full_text.startswith(turn_end_prefix):
            raise ValueError(
                f"Prefix-rollback violation at assistant turn {idx}: "
                "cumulative turn prefix is not a strict prefix of full conversation."
            )

        start = len(prompt_prefix)
        end = len(turn_end_prefix)
        if not supervise_trailing_newline and turn_end_prefix.endswith("<|im_end|>\n"):
            end -= 1

        if start < prev_end or end <= start:
            raise ValueError(
                f"Invalid assistant span [{start}, {end}) after prev_end={prev_end} at turn {idx}"
            )
        spans.append((start, end))
        prev_end = len(turn_end_prefix)

    return full_text, spans


def build_assistant_only_labels(
    messages: Sequence[dict[str, Any]],
    *,
    tokenizer: Any,
    chat_template: str,
    tools: Sequence[dict[str, Any]] | None = None,
    max_length: int = DEFAULT_MAX_LENGTH,
    preserve_thinking: bool = True,
    enable_thinking: bool = True,
    extra_template_kwargs: dict[str, Any] | None = None,
    supervise_trailing_newline: bool = False,
) -> dict[str, list[int]]:
    """Pre-tokenize one trajectory with cumulative assistant-only labels (`-100` elsewhere)."""
    full_text, char_spans = compute_assistant_char_spans(
        messages,
        chat_template,
        tools=tools,
        preserve_thinking=preserve_thinking,
        enable_thinking=enable_thinking,
        extra_template_kwargs=extra_template_kwargs,
        supervise_trailing_newline=supervise_trailing_newline,
    )

    full_ids: list[int] = list(tokenizer.encode(full_text, add_special_tokens=False))
    labels: list[int] = [-100] * len(full_ids)

    for span_idx, (char_start, char_end) in enumerate(char_spans):
        start_ids = list(
            tokenizer.encode(full_text[:char_start], add_special_tokens=False)
        )
        end_ids = list(tokenizer.encode(full_text[:char_end], add_special_tokens=False))

        if full_ids[: len(start_ids)] != start_ids:
            raise ValueError(
                f"Token-level prefix mismatch at assistant span {span_idx} start "
                f"(char_start={char_start}, len={len(start_ids)})."
            )
        if full_ids[: len(end_ids)] != end_ids:
            raise ValueError(
                f"Token-level prefix mismatch at assistant span {span_idx} end "
                f"(char_end={char_end}, len={len(end_ids)})."
            )

        for pos in range(len(start_ids), len(end_ids)):
            labels[pos] = full_ids[pos]

    if max_length > 0 and len(full_ids) > max_length:
        full_ids = full_ids[:max_length]
        labels = labels[:max_length]

    if not any(tok != -100 for tok in labels):
        raise ValueError(
            "Pre-tokenized example has zero supervised assistant tokens (all -100)."
        )

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON records from disk."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict) or "messages" not in item:
                raise ValueError(
                    f"Invalid SFT record at {path}:{line_no} (missing 'messages')"
                )
            records.append(item)
    return records


def _load_model_config_dict(model_id_or_path: str) -> dict[str, Any]:
    local_cfg = Path(model_id_or_path) / "config.json"
    if local_cfg.exists():
        return json.loads(local_cfg.read_text(encoding="utf-8"))
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(repo_id=model_id_or_path, filename="config.json")
    return json.loads(Path(downloaded).read_text(encoding="utf-8"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TRL/HF SFT warm-start using Miles' unmodified fixed Jinja chat template."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_BASE_MODEL,
        help=f"Base HF model ID or local path (default: {DEFAULT_BASE_MODEL}).",
    )
    parser.add_argument(
        "--chat-template-path",
        type=Path,
        required=True,
        help="Path to Miles' unmodified fixed .jinja chat template (e.g. qwen3.5_fixed.jinja).",
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        required=True,
        help="Path to model-agnostic SFT train.jsonl from generate_trajectories.py.",
    )
    parser.add_argument(
        "--val-jsonl",
        type=Path,
        default=None,
        help="Optional path to SFT val.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to save the HF-format SFT checkpoint.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help=f"Maximum sequence length (default: {DEFAULT_MAX_LENGTH}).",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=DEFAULT_EPOCHS,
        help=f"Number of SFT epochs (default: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=DEFAULT_MICRO_BATCH_SIZE,
        help=f"Per-device train batch size (default: {DEFAULT_MICRO_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=DEFAULT_GRAD_ACCUM,
        help=f"Gradient accumulation steps (default: {DEFAULT_GRAD_ACCUM}).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help=f"AdamW peak learning rate (default: {DEFAULT_LEARNING_RATE}).",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=DEFAULT_WARMUP_RATIO,
        help=f"Cosine schedule warmup ratio (default: {DEFAULT_WARMUP_RATIO}).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
        help=f"AdamW weight decay (default: {DEFAULT_WEIGHT_DECAY}).",
    )
    parser.add_argument(
        "--chat-template-kwargs",
        type=json.loads,
        default=None,
        help='Optional JSON dict of extra Jinja kwargs (e.g. \'{"reasoning_effort": "medium"}\').',
    )
    parser.add_argument(
        "--drop-overlong",
        action="store_true",
        help="Drop examples exceeding --max-length instead of truncating.",
    )
    parser.add_argument(
        "--skip-geometry-check",
        action="store_true",
        help="Skip qwen3.5-4B config.json geometry verification.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Training random seed (default: 42)."
    )
    parser.add_argument(
        "--push-to-hub",
        default=None,
        help="Optional Hugging Face model repo ID to upload the SFT HF checkpoint.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config geometry, template rendering, and dataset stats without training.",
    )
    add_tracker_arguments(parser, default_project="qorl-sft")
    return parser.parse_args(argv)


def _tokenize_split(
    records: Sequence[dict[str, Any]],
    *,
    tokenizer: Any,
    chat_template: str,
    max_length: int,
    extra_template_kwargs: dict[str, Any] | None,
    drop_overlong: bool,
) -> list[dict[str, list[int]]]:
    tokenized: list[dict[str, list[int]]] = []
    dropped = 0
    for rec in records:
        item = build_assistant_only_labels(
            rec["messages"],
            tokenizer=tokenizer,
            chat_template=chat_template,
            tools=rec.get("tools"),
            max_length=0 if drop_overlong else max_length,
            preserve_thinking=True,
            enable_thinking=True,
            extra_template_kwargs=extra_template_kwargs,
        )
        if drop_overlong and len(item["input_ids"]) > max_length:
            dropped += 1
            continue
        tokenized.append(item)
    if dropped:
        print(f"[sft] Dropped {dropped} example(s) exceeding max_length={max_length}")
    return tokenized


def _accepted_config_fields(config_cls: Any) -> set[str] | None:
    """Return known field/parameter names for a TRL/Transformers config class, or None if open (**kwargs)."""
    dc_fields = getattr(config_cls, "__dataclass_fields__", None)
    if isinstance(dc_fields, dict) and dc_fields:
        return set(dc_fields.keys())
    try:
        sig = inspect.signature(config_cls.__init__)
    except (TypeError, ValueError):
        return None
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return {name for name in params if name != "self"}


def build_sft_config_kwargs(
    config_cls: Any,
    *,
    output_dir: Path,
    epochs: float,
    micro_batch_size: int,
    grad_accum: int,
    learning_rate: float,
    warmup_ratio: float,
    weight_decay: float,
    max_length: int,
    has_val: bool,
    seed: int,
    sft_track_kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build version-compatible SFTConfig kwargs for both Transformers v4 and v5+."""
    accepted = _accepted_config_fields(config_cls)
    extra_env: dict[str, str] = {}
    track_kwargs = dict(sft_track_kwargs)

    # Transformers v5 removed TrainingArguments.logging_dir in favor of TENSORBOARD_LOGGING_DIR.
    if (
        "logging_dir" in track_kwargs
        and accepted is not None
        and "logging_dir" not in accepted
    ):
        extra_env["TENSORBOARD_LOGGING_DIR"] = str(track_kwargs.pop("logging_dir"))

    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": micro_batch_size,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "weight_decay": weight_decay,
        "optim": "adamw_torch",
        "bf16": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_length": max_length,
        "assistant_only_loss": False,
        "logging_steps": 1,
        "save_strategy": "no",
        "eval_strategy": "no",
        "seed": seed,
        **track_kwargs,
    }

    # Transformers v5 removed warmup_ratio; warmup_steps accepts floats in [0, 1) as a ratio.
    if accepted is None or "warmup_ratio" in accepted:
        kwargs["warmup_ratio"] = warmup_ratio
    else:
        kwargs["warmup_steps"] = warmup_ratio

    if accepted is None or "dataset_kwargs" in accepted:
        kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}
    if accepted is None or "remove_unused_columns" in accepted:
        kwargs["remove_unused_columns"] = False

    return kwargs, extra_env


class PreTokenizedPaddingCollator:
    """Pad pre-tokenized input_ids, attention_mask, and custom assistant-only labels without overwriting -100."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch

        input_ids = [
            torch.as_tensor(f["input_ids"], dtype=torch.long) for f in features
        ]
        attention_mask = [
            torch.as_tensor(
                f.get("attention_mask", [1] * len(f["input_ids"])), dtype=torch.long
            )
            for f in features
        ]
        labels = [torch.as_tensor(f["labels"], dtype=torch.long) for f in features]

        return {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                input_ids, batch_first=True, padding_value=self.pad_token_id
            ),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(
                attention_mask, batch_first=True, padding_value=0
            ),
            "labels": torch.nn.utils.rnn.pad_sequence(
                labels, batch_first=True, padding_value=-100
            ),
        }


def _read_safetensors_keys(checkpoint_dir: Path) -> set[str]:
    """Read tensor names from a HF checkpoint's safetensors index or file headers."""
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map")
        if isinstance(weight_map, dict):
            return set(weight_map.keys())
    keys: set[str] = set()
    for st_path in sorted(checkpoint_dir.glob("*.safetensors")):
        with st_path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                continue
            header_len = struct.unpack("<Q", raw_len)[0]
            header = json.loads(fh.read(header_len).decode("utf-8"))
        keys.update(k for k in header if k != "__metadata__")
    return keys


def normalize_qwen35_checkpoint_config(checkpoint_dir: Path) -> bool:
    """Align Qwen3.5 HF config.json with `model.language_model.*` tensor layout for SGLang and Miles.

    Transformers v5 `AutoModelForCausalLM.save_pretrained()` writes a flat `qwen3_5_text` /
    `Qwen3_5ForCausalLM` config while reversing its checkpoint conversion mapping back to
    `model.language_model.*` keys. Both SGLang (`Qwen3_5ForConditionalGeneration`) and Miles
    (`Qwen3_5Bridge`, registered under `model_type="qwen3_5"`) require the composite `qwen3_5`
    schema with `text_config` and `language_model_only=True` when vision weights are absent.
    """
    cfg_path = checkpoint_dir / "config.json"
    if not cfg_path.is_file():
        return False
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        return False

    keys = _read_safetensors_keys(checkpoint_dir)
    if not keys:
        return False

    has_lm_prefix = any(k.startswith("model.language_model.") for k in keys)
    if not has_lm_prefix:
        return False
    has_visual = any("visual" in k for k in keys)
    has_mtp = any(k.startswith("mtp.") for k in keys)

    changed = False
    is_flat_qwen35_text = "text_config" not in cfg and (
        cfg.get("model_type") == "qwen3_5_text"
        or cfg.get("architectures") == ["Qwen3_5ForCausalLM"]
    )
    if is_flat_qwen35_text:
        text_cfg = copy.deepcopy(cfg)
        text_cfg.pop("architectures", None)
        text_cfg.pop("transformers_version", None)
        text_cfg["model_type"] = "qwen3_5_text"
        text_cfg["use_cache"] = True
        if not has_mtp:
            text_cfg.pop("mtp_num_hidden_layers", None)
            text_cfg.pop("mtp_use_dedicated_embeddings", None)
        normalized: dict[str, Any] = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "language_model_only": not has_visual,
            "tie_word_embeddings": bool(text_cfg.get("tie_word_embeddings", True)),
            "text_config": text_cfg,
        }
        for outer_key in ("eos_token_id", "pad_token_id", "transformers_version"):
            if outer_key in cfg:
                normalized[outer_key] = cfg[outer_key]
        cfg = normalized
        changed = True
    elif cfg.get("model_type") == "qwen3_5" and isinstance(
        cfg.get("text_config"), dict
    ):
        text_cfg = cfg["text_config"]
        if not has_visual and cfg.get("language_model_only") is not True:
            cfg["language_model_only"] = True
            changed = True
        if text_cfg.get("use_cache") is False:
            text_cfg["use_cache"] = True
            changed = True
        if not has_mtp:
            for mtp_key in ("mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"):
                if mtp_key in text_cfg:
                    text_cfg.pop(mtp_key, None)
                    changed = True

    if changed:
        cfg_path.write_text(
            json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return changed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    template_path = args.chat_template_path.resolve()
    if not template_path.exists():
        raise SystemExit(f"ERROR: Chat template not found: {template_path}")
    chat_template = template_path.read_text(encoding="utf-8")

    if not args.skip_geometry_check:
        cfg_dict = _load_model_config_dict(args.model)
        mismatches = validate_qwen35_4b_config(cfg_dict)
        if mismatches:
            details = "; ".join(mismatches)
            raise SystemExit(
                f"ERROR: Model {args.model!r} config.json mismatches qwen3.5-4B geometry: "
                f"{details}.\n"
                "Fallback order: (1) use --megatron-to-hf-mode bridge during Miles RL "
                "(and pass --skip-geometry-check here), or (2) switch to Qwen/Qwen3.5-4B."
            )
        print(f"[check] Model {args.model!r} matches qwen3.5-4B config.json geometry.")

    train_records = load_jsonl_records(args.train_jsonl.resolve())
    val_records = load_jsonl_records(args.val_jsonl.resolve()) if args.val_jsonl else []
    if not train_records:
        raise SystemExit(f"ERROR: No training records found in {args.train_jsonl}")

    extra_kwargs = dict(args.chat_template_kwargs or {})
    output_dir = args.output_dir.resolve()
    trackers = parse_trackers(args.tracker)
    run_name = args.tracker_run_name or f"sft-{output_dir.name}"
    sft_track_kwargs, track_env = build_sft_tracking_kwargs(
        trackers=trackers,
        project=args.tracker_project,
        run_name=run_name,
        output_dir=output_dir,
        tracker_dir=args.tracker_dir,
        wandb_mode=args.wandb_mode,
        wandb_entity=args.wandb_entity,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        trackio_space=args.trackio_space,
        trackio_bucket=args.trackio_bucket,
    )

    if args.dry_run:
        for idx, rec in enumerate(train_records):
            compute_assistant_char_spans(
                rec["messages"],
                chat_template,
                tools=rec.get("tools"),
                preserve_thinking=True,
                enable_thinking=True,
                extra_template_kwargs=extra_kwargs,
            )
            if idx == 0:
                print(
                    f"[dry-run] Verified cumulative prefix rendering on {len(train_records)} "
                    f"train and {len(val_records)} val record(s) "
                    f"(trackers={list(trackers) or ['none']})."
                )
        return 0

    os.environ.update(track_env)

    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.chat_template = chat_template
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_items = _tokenize_split(
        train_records,
        tokenizer=tokenizer,
        chat_template=chat_template,
        max_length=args.max_length,
        extra_template_kwargs=extra_kwargs,
        drop_overlong=args.drop_overlong,
    )
    val_items = (
        _tokenize_split(
            val_records,
            tokenizer=tokenizer,
            chat_template=chat_template,
            max_length=args.max_length,
            extra_template_kwargs=extra_kwargs,
            drop_overlong=args.drop_overlong,
        )
        if val_records
        else []
    )

    train_ds = Dataset.from_list(train_items)
    val_ds = Dataset.from_list(val_items) if val_items else None
    print(
        f"[sft] Tokenized {len(train_items)} train and {len(val_items)} val record(s) "
        f"(max_length={args.max_length})",
        flush=True,
    )

    sft_cfg_kwargs, compat_env = build_sft_config_kwargs(
        SFTConfig,
        output_dir=output_dir,
        epochs=args.epochs,
        micro_batch_size=args.micro_batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_length=args.max_length,
        has_val=val_ds is not None,
        seed=args.seed,
        sft_track_kwargs=sft_track_kwargs,
    )
    os.environ.update(compat_env)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sft_config = SFTConfig(**sft_cfg_kwargs)

    model_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if "warmup_ratio" in sft_cfg_kwargs:
        model_kwargs["torch_dtype"] = torch.bfloat16
    else:
        model_kwargs["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.config.use_cache = False

    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    collator = PreTokenizedPaddingCollator(
        pad_token_id=int(pad_id) if pad_id is not None else 0
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=tokenizer,
    )
    print(
        f"[sft] Starting training (epochs={args.epochs}, trackers={list(trackers) or ['none']})",
        flush=True,
    )
    trainer.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    if trainer.is_world_process_zero():
        if normalize_qwen35_checkpoint_config(output_dir):
            print(
                "[sft] Normalized Qwen3.5 config.json to composite qwen3_5 "
                "(Qwen3_5ForConditionalGeneration, language_model_only=True).",
                flush=True,
            )
        tokenizer.save_pretrained(str(output_dir))
        (output_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8")
        print(f"[sft] Saved HF-format SFT checkpoint to {output_dir}", flush=True)

    if val_ds is not None:
        # Run final validation once after saving weights, with Hub kernels disabled so
        # eval() never triggers extra Hub API calls (avoids 429 rate-limit failures).
        try:
            unwrapped = trainer.accelerator.unwrap_model(trainer.model)
            if hasattr(unwrapped, "set_use_kernels"):
                unwrapped.set_use_kernels(False)
            metrics = trainer.evaluate()
            if trainer.is_world_process_zero():
                print(f"[sft] Final validation metrics: {metrics}", flush=True)
        except Exception as exc:
            if trainer.is_world_process_zero():
                print(
                    f"[sft] Warning: final validation failed ({exc}); checkpoint is saved.",
                    flush=True,
                )

    if trainer.is_world_process_zero() and args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.push_to_hub, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(output_dir),
            repo_id=args.push_to_hub,
            repo_type="model",
        )
        print(f"[hub] Uploaded SFT HF checkpoint to {args.push_to_hub}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
