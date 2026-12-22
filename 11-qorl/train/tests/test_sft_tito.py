"""Pure-CPU Jinja2/SFT/TITO unit tests + optional Miles/TRL parity checks."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

_TRAIN_DIR = str(Path(__file__).resolve().parents[1])
_QORL_ROOT = str(Path(__file__).resolve().parents[2] / "envs" / "qorl")
for _p in (_TRAIN_DIR, _QORL_ROOT):
    if _p not in sys.path:
        sys.path.append(_p)

import build_rl_prompts  # noqa: E402
import generate_trajectories  # noqa: E402
import run_qorl_sft  # noqa: E402
from core import SHARED_SYSTEM_PROMPT  # noqa: E402

# Faithful minimal Qwen3.5 / Qwen3.8-small fixed Jinja fixtures for offline CI
# (mirrors Miles' qwen3.5_fixed.jinja and qwen3.8_small_and_flash_next_fixed.jinja).
QWEN35_FIXED_FIXTURE = r"""
{%- if tools %}
{{- '<|im_start|>system\n# Tools\n<tools>' }}
{%- for tool in tools %}{{- '\n' }}{{- tool | tojson }}{%- endfor %}
{{- '\n</tools>' }}
{%- if messages[0].role == 'system' %}{{- '\n\n' + (messages[0].content | trim) }}{%- endif %}
{{- '<|im_end|>\n' }}
{%- elif messages[0].role == 'system' %}
{{- '<|im_start|>system\n' + (messages[0].content | trim) + '<|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
{%- if message.role == 'system' %}
{%- elif message.role == 'user' %}
{{- '<|im_start|>user\n' + (message.content | trim) + '<|im_end|>\n' }}
{%- elif message.role == 'assistant' %}
{%- set reasoning = (message.reasoning_content | default('') | trim) %}
{%- set content = (message.content | default('') | trim) %}
{%- if preserve_thinking is defined and preserve_thinking is true %}
{{- '<|im_start|>assistant\n<think>\n' + reasoning + '\n</think>\n\n' + content }}
{%- else %}
{{- '<|im_start|>assistant\n' + content }}
{%- endif %}
{%- if message.tool_calls %}
{%- for tool_call in message.tool_calls %}
{%- set fn = tool_call.function if tool_call.function is defined else tool_call %}
{%- if loop.first %}
{%- if content %}{{- '\n\n<tool_call>\n<function=' + fn.name + '>\n' }}{%- else %}{{- '<tool_call>\n<function=' + fn.name + '>\n' }}{%- endif %}
{%- else %}
{{- '\n<tool_call>\n<function=' + fn.name + '>\n' }}
{%- endif %}
{%- if fn.arguments is defined %}
{%- for k, v in fn.arguments | items %}
{{- '<parameter=' + k + '>\n' }}
{{- v | tojson | safe if v is mapping or (v is sequence and v is not string) else v | string }}
{{- '\n</parameter>\n' }}
{%- endfor %}
{%- endif %}
{{- '</function>\n</tool_call>' }}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>\n' }}
{%- elif message.role == 'tool' %}
{%- if loop.previtem and loop.previtem.role != 'tool' %}{{- '<|im_start|>user' }}{%- endif %}
{{- '\n<tool_response>\n' + (message.content | trim) + '\n</tool_response>' }}
{%- if loop.last or loop.nextitem.role != 'tool' %}{{- '<|im_end|>\n' }}{%- endif %}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\n\n</think>\n\n' }}
{%- else %}
{{- '<think>\n' }}
{%- endif %}
{%- endif %}
""".strip()

QWEN38_SMALL_FIXED_FIXTURE = (
    "{%- if enable_thinking is undefined or enable_thinking is true %}"
    "{%- set _effort = reasoning_effort | default('xhigh') %}"
    "{%- endif %}" + QWEN35_FIXED_FIXTURE
)

QORL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_plan",
            "description": "Inspect physical execution plan.",
            "parameters": {
                "type": "object",
                "properties": {"candidate_id": {"type": ["string", "null"]}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_relation",
            "description": "Inspect table columns and indexes.",
            "parameters": {
                "type": "object",
                "properties": {"relation": {"type": "string"}},
                "required": ["relation"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_candidate",
            "description": "Compile and time a PlanAction.",
            "parameters": {
                "type": "object",
                "properties": {"plan_action": {"type": "object"}},
                "required": ["plan_action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "keep_default",
            "description": "End episode keeping default plan.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "End episode selecting a measured candidate.",
            "parameters": {
                "type": "object",
                "properties": {"candidate_id": {"type": "string"}},
                "required": ["candidate_id"],
            },
        },
    },
]


class _SpecialTokenAwareMockTokenizer:
    """Deterministic character + special-token tokenizer matching Qwen special boundaries."""

    SPECIAL_TOKENS = (
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    )

    def __init__(self, chat_template: str | None = None) -> None:
        self.chat_template = chat_template
        self._tok_to_id: dict[str, int] = {"\n": 198}
        self._id_to_tok: dict[int, str] = {198: "\n"}
        next_id = 151640
        for tok in self.SPECIAL_TOKENS:
            self._tok_to_id[tok] = next_id
            self._id_to_tok[next_id] = tok
            next_id += 1
        self._next_id = next_id
        self._pattern = re.compile(
            "|".join(re.escape(t) for t in (*self.SPECIAL_TOKENS, "\n"))
        )

    def _intern(self, piece: str) -> int:
        if piece not in self._tok_to_id:
            self._tok_to_id[piece] = self._next_id
            self._id_to_tok[self._next_id] = piece
            self._next_id += 1
        return self._tok_to_id[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        pos = 0
        for match in self._pattern.finditer(text):
            if match.start() > pos:
                for ch in text[pos : match.start()]:
                    ids.append(self._intern(ch))
            ids.append(self._tok_to_id[match.group(0)])
            pos = match.end()
        if pos < len(text):
            for ch in text[pos:]:
                ids.append(self._intern(ch))
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(self._id_to_tok[i] for i in ids)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._tok_to_id[token]

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs: Any,
    ) -> str | list[int]:
        assert self.chat_template is not None
        preserve_thinking = kwargs.pop("preserve_thinking", True)
        enable_thinking = kwargs.pop("enable_thinking", True)
        rendered = run_qorl_sft.render_chat_template_jinja(
            self.chat_template,
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            preserve_thinking=preserve_thinking,
            enable_thinking=enable_thinking,
            extra_template_kwargs=kwargs or None,
        )
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered


def _sample_qorl_multiturn_messages() -> list[dict[str, Any]]:
    """Multi-turn QORL trajectory covering parallel tool responses and zero-arg keep_default()."""
    return [
        {"role": "system", "content": SHARED_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Optimize PostgreSQL query `1a`.\n"
                "Legal table aliases: ct, it, mc, mi_idx, t\n"
                "Base relations: company_type, info_type, movie_companies, movie_info_idx, title"
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": "First inspect the default plan and the title table schema in parallel.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_plan", "arguments": "{}"},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "inspect_relation",
                        "arguments": json.dumps({"relation": "title"}),
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "get_plan",
            "content": json.dumps({"ok": True, "plan_hash": "abc123"}),
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "name": "inspect_relation",
            "content": json.dumps(
                {"ok": True, "relation": "title", "reltuples": 2528312}
            ),
        },
        {
            "role": "assistant",
            # Deliberately embed <think> inside content to verify stripping into reasoning_content
            "content": "<think>Try HashJoin on (mc, t) to test if it beats default.</think>",
            "tool_calls": [
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {
                        "name": "evaluate_candidate",
                        "arguments": {
                            "plan_action": {
                                "leading": ["mc", "t"],
                                "join_methods": [
                                    {"tables": ["mc", "t"], "method": "HashJoin"}
                                ],
                            }
                        },
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_3",
            "name": "evaluate_candidate",
            "content": json.dumps(
                {
                    "ok": True,
                    "candidate_id": "cand_1",
                    "hint_status": "APPLIED_ALL",
                    "eval_status": "MEASURED",
                    "speedup": 0.99,
                    "tie_band_hit": True,
                }
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": "No candidate beat the default plan outside the 5% tie band; call keep_default().",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_4",
                    "type": "function",
                    "function": {"name": "keep_default", "arguments": {}},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_4",
            "name": "keep_default",
            "content": json.dumps(
                {
                    "ok": True,
                    "terminal_reason": "keep_default",
                    "reward": 0.0,
                    "done": True,
                }
            ),
        },
    ]


@pytest.mark.parametrize(
    "template_source",
    [QWEN35_FIXED_FIXTURE, QWEN38_SMALL_FIXED_FIXTURE],
    ids=["qwen35_fixture", "qwen38small_fixture"],
)
def test_multiturn_jinja_rendering_and_assistant_only_labels(
    template_source: str,
) -> None:
    messages = _sample_qorl_multiturn_messages()
    tokenizer = _SpecialTokenAwareMockTokenizer(chat_template=template_source)

    full_text, spans = run_qorl_sft.compute_assistant_char_spans(
        messages, template_source, tools=QORL_TOOLS, preserve_thinking=True
    )

    # 3 assistant turns -> 3 disjoint strictly increasing spans
    assert len(spans) == 3

    # Grouped parallel tool responses share one <|im_start|>user block
    assert (
        "<|im_start|>user\n<tool_response>\n"
        '{"ok": true, "plan_hash": "abc123"}\n</tool_response>\n'
        "<tool_response>\n"
        '{"ok": true, "relation": "title", "reltuples": 2528312}\n</tool_response><|im_end|>\n'
    ) in full_text

    # Zero-arg keep_default() serializes cleanly with no parameters
    assert (
        "<tool_call>\n<function=keep_default>\n</function>\n</tool_call>" in full_text
    )

    # No double <think> wrapping after stripping <think> from content into reasoning_content
    assert "<think>\n\n</think>\n\n<think>" not in full_text
    assert full_text.count("<think>") == 3
    assert full_text.count("</think>") == 3

    # Pre-tokenized labels mask non-assistant tokens with -100 and supervise assistant spans
    batch = run_qorl_sft.build_assistant_only_labels(
        messages,
        tokenizer=tokenizer,
        chat_template=template_source,
        tools=QORL_TOOLS,
        max_length=16384,
        preserve_thinking=True,
    )
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    assert len(input_ids) == len(labels) == len(batch["attention_mask"])

    # System prompt tokens at start must be masked (-100)
    assert all(tok == -100 for tok in labels[:20])
    # Final tool_response tokens at end must be masked (-100)
    assert all(tok == -100 for tok in labels[-20:])

    # Collect contiguous supervised spans and verify exact decoded text
    supervised_chunks: list[str] = []
    cur: list[int] = []
    for inp, lbl in zip(input_ids, labels, strict=True):
        if lbl != -100:
            assert lbl == inp
            cur.append(lbl)
        elif cur:
            supervised_chunks.append(tokenizer.decode(cur))
            cur = []
    if cur:
        supervised_chunks.append(tokenizer.decode(cur))

    assert len(supervised_chunks) == 3
    assert supervised_chunks[0].startswith("First inspect the default plan")
    assert supervised_chunks[0].endswith("</tool_call><|im_end|>")
    assert "<function=get_plan>\n</function>" in supervised_chunks[0]
    assert "Try HashJoin on (mc, t)" in supervised_chunks[1]
    assert "<function=evaluate_candidate>" in supervised_chunks[1]
    assert (
        "<function=keep_default>\n</function>\n</tool_call><|im_end|>"
        in supervised_chunks[2]
    )


def test_qwen35_4b_geometry_validation() -> None:
    valid_cfg = {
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
    assert run_qorl_sft.validate_qwen35_4b_config(valid_cfg) == []

    # Nested multimodal text_config + rope_parameters layout
    nested_cfg = {
        "text_config": {
            **{k: v for k, v in valid_cfg.items() if k != "rope_theta"},
            "rope_parameters": {"rope_theta": 10000000},
        }
    }
    assert run_qorl_sft.validate_qwen35_4b_config(nested_cfg) == []

    bad_cfg = {**valid_cfg, "hidden_size": 4096, "num_hidden_layers": 36}
    mismatches = run_qorl_sft.validate_qwen35_4b_config(bad_cfg)
    assert len(mismatches) == 2
    assert any("hidden_size" in m for m in mismatches)
    assert any("num_hidden_layers" in m for m in mismatches)


def test_build_rl_prompts_small_split(tmp_path: Path) -> None:
    out_file = tmp_path / "small_prompts.jsonl"
    rc = build_rl_prompts.main(
        ["--split", "small", "--max-queries", "4", "--output", str(out_file)]
    )
    assert rc == 0
    lines = [
        json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()
    ]
    assert len(lines) == 4
    for row in lines:
        assert row["prompt"][0] == {"role": "system", "content": SHARED_SYSTEM_PROMPT}
        assert row["prompt"][1]["role"] == "user"
        assert "Optimize PostgreSQL query" in row["prompt"][1]["content"]
        assert row["metadata"]["split"] == "small"
        assert row["metadata"]["query_id"]


def test_generate_trajectories_normalization_filtering_and_balance() -> None:
    raw_msg = {
        "role": "assistant",
        "content": "<think>Inspect join selectivity.</think> Calling tool.",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "keep_default", "arguments": "{}"},
            }
        ],
    }
    norm = generate_trajectories.extract_reasoning_and_clean_content(raw_msg)
    assert norm["reasoning_content"] == "Inspect join selectivity."
    assert norm["content"] == "Calling tool."
    assert norm["tool_calls"][0]["function"]["arguments"] == {}

    win_ep = {
        "done": True,
        "reward": 0.405,
        "infra_error": None,
        "messages": [{"role": "user", "content": "hi"}],
        "turns": [
            {
                "tool_name": "evaluate_candidate",
                "payload": {
                    "candidate_id": "cand_1",
                    "hint_status": "APPLIED_ALL",
                    "eval_status": "MEASURED",
                    "speedup": 1.5,
                },
                "hint_status": "APPLIED_ALL",
                "eval_status": "MEASURED",
                "speedup": 1.5,
                "done": False,
            },
            {
                "tool_name": "finish",
                "arguments": {"candidate_id": "cand_1"},
                "payload": {"ok": True, "selected_candidate_id": "cand_1"},
                "done": True,
                "reward": 0.405,
            },
        ],
    }
    cat, info = generate_trajectories.classify_trajectory(win_ep)
    assert cat == "win"
    assert info["speedup"] == pytest.approx(1.5)

    keep_ep = {
        "done": True,
        "reward": 0.0,
        "infra_error": None,
        "messages": [{"role": "user", "content": "hi"}],
        "turns": [
            {
                "tool_name": "evaluate_candidate",
                "payload": {
                    "candidate_id": "cand_1",
                    "hint_status": "APPLIED_ALL",
                    "eval_status": "MEASURED",
                    "speedup": 0.98,
                },
                "hint_status": "APPLIED_ALL",
                "eval_status": "MEASURED",
                "speedup": 0.98,
                "done": False,
            },
            {
                "tool_name": "evaluate_candidate",
                "payload": {
                    "candidate_id": "cand_2",
                    "hint_status": "APPLIED_ALL",
                    "eval_status": "MEASURED",
                    "speedup": 1.03,
                },
                "hint_status": "APPLIED_ALL",
                "eval_status": "MEASURED",
                "speedup": 1.03,
                "done": False,
            },
            {
                "tool_name": "keep_default",
                "arguments": {},
                "payload": {"ok": True},
                "done": True,
                "reward": 0.0,
            },
        ],
    }
    cat, info = generate_trajectories.classify_trajectory(keep_ep)
    assert cat == "keep_default"
    assert info["valid_candidates_tested"] == 2

    # Reject keep_default with only 1 tested candidate
    shallow_keep = {**keep_ep, "turns": [keep_ep["turns"][0], keep_ep["turns"][2]]}
    cat, _ = generate_trajectories.classify_trajectory(shallow_keep)
    assert cat == "reject"

    # Reject finish inside tie band (<= 1.05x)
    tie_win = {
        **win_ep,
        "reward": 0.0,
        "turns": [
            {
                **win_ep["turns"][0],
                "speedup": 1.03,
                "payload": {**win_ep["turns"][0]["payload"], "speedup": 1.03},
            },
            {**win_ep["turns"][1], "reward": 0.0},
        ],
    }
    cat, _ = generate_trajectories.classify_trajectory(tie_win)
    assert cat == "reject"

    # Balance dataset: 80 wins + 40 keeps -> keeps capped to ~17.5% (15-20% band)
    records = [
        {"query_id": f"w{i}", "category": "win", "speedup": 1.4} for i in range(80)
    ] + [
        {"query_id": f"k{i}", "category": "keep_default", "speedup": 1.0}
        for i in range(40)
    ]
    balanced = generate_trajectories.balance_sft_dataset(records, seed=42)
    stats = generate_trajectories.compute_dataset_stats(balanced)
    assert stats["wins"] == 80
    assert 0.15 <= stats["keep_default_fraction"] <= 0.20

    # Dataset card includes IMDb non-commercial attribution
    card = generate_trajectories.render_dataset_card(
        repo_id="org/qorl-sft",
        teacher_model="open-teacher",
        train_stats=stats,
        val_stats=stats,
    )
    assert "IMDb" in card
    assert "non-commercial" in card.lower()


@pytest.mark.parametrize("tito_model", ["qwen35", "qwen38small"])
def test_miles_fixed_template_and_tito_merge_parity(tito_model: str) -> None:
    """Real Miles fixed .jinja + TITOTokenizer merge_tokens parity (runs when miles is installed)."""
    tito_mod = pytest.importorskip("miles.utils.chat_template_utils.tito_tokenizer")

    template_path, extra_kwargs = tito_mod.resolve_fixed_chat_template(tito_model)
    assert template_path is not None
    assert extra_kwargs.get("preserve_thinking") is True

    template_source = Path(template_path).read_text(encoding="utf-8")
    messages = _sample_qorl_multiturn_messages()
    tokenizer = _SpecialTokenAwareMockTokenizer(chat_template=template_source)

    # Full SFT prefix monotonicity + assistant-only labels on Miles' unmodified .jinja
    batch = run_qorl_sft.build_assistant_only_labels(
        messages,
        tokenizer=tokenizer,
        chat_template=template_source,
        tools=QORL_TOOLS,
        preserve_thinking=True,
        extra_template_kwargs=extra_kwargs,
    )
    assert any(tok != -100 for tok in batch["labels"])

    # Verify Miles' Qwen35 / Qwen38Small TITOTokenizer incremental merge_tokens matches full render
    tito_tok = tito_mod.get_tito_tokenizer(
        tokenizer,
        tokenizer_type=tito_model,
        chat_template_kwargs=extra_kwargs,
    )
    norm_messages = run_qorl_sft.normalize_messages_for_template(messages)
    # Turn 1 assistant output stops at `<|im_end|>` (without trailing `\n`), then 2 parallel tool responses append
    old_msgs = norm_messages[:3]
    new_msgs = norm_messages[3:5]
    pre_text = tokenizer.apply_chat_template(
        old_msgs,
        tools=QORL_TOOLS,
        tokenize=False,
        add_generation_prompt=False,
        **extra_kwargs,
    )
    assert isinstance(pre_text, str) and pre_text.endswith("<|im_end|>\n")
    pre_ids_stopped_at_im_end = tokenizer.encode(
        pre_text[:-1], add_special_tokens=False
    )

    merged_ids = tito_tok.merge_tokens(
        old_msgs,
        new_msgs,
        pre_ids_stopped_at_im_end,
        template_args={"tools": QORL_TOOLS},
    )
    expected_full_ids = tokenizer.apply_chat_template(
        old_msgs + new_msgs,
        tools=QORL_TOOLS,
        tokenize=True,
        add_generation_prompt=True,
        **extra_kwargs,
    )
    assert merged_ids == expected_full_ids


def test_build_sft_config_kwargs_handles_transformers_v4_and_v5() -> None:
    """build_sft_config_kwargs maps warmup_ratio/logging_dir cleanly across v4 and v5 SFTConfig."""
    from dataclasses import dataclass

    @dataclass
    class _V4Config:
        output_dir: str
        warmup_ratio: float = 0.0
        logging_dir: str | None = None
        dataset_kwargs: dict[str, Any] | None = None
        remove_unused_columns: bool = True

    @dataclass
    class _V5Config:
        output_dir: str
        warmup_steps: float = 0.0
        dataset_kwargs: dict[str, Any] | None = None
        remove_unused_columns: bool = True

    v4_kwargs, v4_env = run_qorl_sft.build_sft_config_kwargs(
        _V4Config,
        output_dir=Path("/tmp/sft-v4"),
        epochs=2,
        micro_batch_size=1,
        grad_accum=8,
        learning_rate=1e-5,
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_length=16384,
        has_val=True,
        seed=42,
        sft_track_kwargs={"report_to": "tensorboard", "logging_dir": "/tmp/tb"},
    )
    assert v4_kwargs["warmup_ratio"] == pytest.approx(0.05)
    assert "warmup_steps" not in v4_kwargs
    assert v4_kwargs["logging_dir"] == "/tmp/tb"
    assert v4_kwargs["save_strategy"] == "no"
    assert v4_kwargs["dataset_kwargs"] == {"skip_prepare_dataset": True}
    assert v4_env == {}

    v5_kwargs, v5_env = run_qorl_sft.build_sft_config_kwargs(
        _V5Config,
        output_dir=Path("/tmp/sft-v5"),
        epochs=2,
        micro_batch_size=1,
        grad_accum=8,
        learning_rate=1e-5,
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_length=16384,
        has_val=False,
        seed=42,
        sft_track_kwargs={"report_to": "tensorboard", "logging_dir": "/tmp/tb"},
    )
    assert "warmup_ratio" not in v5_kwargs
    assert v5_kwargs["warmup_steps"] == pytest.approx(0.05)
    assert "logging_dir" not in v5_kwargs
    assert v5_env == {"TENSORBOARD_LOGGING_DIR": "/tmp/tb"}
    assert v5_kwargs["eval_strategy"] == "no"


def test_trl_sft_config_accepts_pretokenized_contract() -> None:
    """Verify TRL SFTConfig accepts assistant_only_loss=False when trl is installed."""
    trl = pytest.importorskip("trl")
    kwargs, _ = run_qorl_sft.build_sft_config_kwargs(
        trl.SFTConfig,
        output_dir=Path("/tmp/qorl-sft-test"),
        epochs=run_qorl_sft.DEFAULT_EPOCHS,
        micro_batch_size=run_qorl_sft.DEFAULT_MICRO_BATCH_SIZE,
        grad_accum=run_qorl_sft.DEFAULT_GRAD_ACCUM,
        learning_rate=run_qorl_sft.DEFAULT_LEARNING_RATE,
        warmup_ratio=run_qorl_sft.DEFAULT_WARMUP_RATIO,
        weight_decay=run_qorl_sft.DEFAULT_WEIGHT_DECAY,
        max_length=run_qorl_sft.DEFAULT_MAX_LENGTH,
        has_val=False,
        seed=42,
        sft_track_kwargs={"report_to": "none"},
    )
    cfg = trl.SFTConfig(**kwargs)
    assert cfg.assistant_only_loss is False
    assert cfg.max_length == 16384


def test_normalize_qwen35_checkpoint_config_wraps_flat_text_config(
    tmp_path: Path,
) -> None:
    """Flat qwen3_5_text config + model.language_model.* weights must normalize to qwen3_5."""
    import struct

    ckpt = tmp_path / "sft_ckpt"
    ckpt.mkdir()
    flat_cfg = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "hidden_size": 2560,
        "num_hidden_layers": 32,
        "tie_word_embeddings": True,
        "use_cache": False,
        "eos_token_id": 248046,
        "pad_token_id": 248044,
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "transformers_version": "5.27.1",
    }
    (ckpt / "config.json").write_text(json.dumps(flat_cfg), encoding="utf-8")
    header = json.dumps(
        {
            "model.language_model.embed_tokens.weight": {
                "dtype": "BF16",
                "shape": [1, 1],
                "data_offsets": [0, 2],
            },
            "model.language_model.norm.weight": {
                "dtype": "BF16",
                "shape": [1],
                "data_offsets": [2, 4],
            },
        }
    ).encode("utf-8")
    (ckpt / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00"
    )

    assert run_qorl_sft.normalize_qwen35_checkpoint_config(ckpt) is True
    updated = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    assert updated["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert updated["model_type"] == "qwen3_5"
    assert updated["language_model_only"] is True
    assert updated["tie_word_embeddings"] is True
    assert updated["text_config"]["model_type"] == "qwen3_5_text"
    assert updated["text_config"]["use_cache"] is True
    assert "mtp_num_hidden_layers" not in updated["text_config"]
    assert "architectures" not in updated["text_config"]
    # Second call is idempotent
    assert run_qorl_sft.normalize_qwen35_checkpoint_config(ckpt) is False
