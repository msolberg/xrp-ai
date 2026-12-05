#!/usr/bin/env python3
"""
LoRA post-training script for Qwen2.5-1.5B-Instruct using Executive node traces.

Reads OpenAI-format conversation records (including tool definitions and
tool_calls) written by ``Executive.clear_context()`` to ``DCIM/training_data.jsonl``.

Important note on ``qwen2.5-1.5b-instruct-q4_k_m.gguf``:
    A ``Q4_K_M`` GGUF file is a quantized inference format for ``llama.cpp`` and
    cannot be directly backpropagated through in PyTorch/PEFT. To post-train the
    model with LoRA, this script trains a PEFT LoRA adapter against the matching
    Hugging Face base model (``Qwen/Qwen2.5-1.5B-Instruct``) in BF16/FP16 or
    4-bit QLoRA, and can optionally export the resulting adapter to GGUF
    (``--export-gguf``) so ``llama-server`` can load it alongside
    ``qwen2.5-1.5b-instruct-q4_k_m.gguf``, or merge and requantize a standalone
    ``Q4_K_M`` GGUF (``--merge-and-quantize``).
"""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("train_lora")

DEFAULT_DATASET_PATH = "DCIM/training_data.jsonl"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_GGUF_MODEL = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
DEFAULT_OUTPUT_DIR = "models/qwen2.5-1.5b-instruct-xrp-lora"
DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass
class TrainingExample:
    """Normalized training conversation extracted from training_data.jsonl."""

    messages: List[Dict[str, Any]]
    tools: List[Dict[str, Any]]
    backend: str = ""
    model: str = ""
    timestamp: int = 0


def _parse_tool_arguments(raw_args: Any) -> Dict[str, Any]:
    """Convert OpenAI stringified tool arguments into a dict for Jinja chat templates.

    ``Executive._format_training_messages`` stores ``function.arguments`` as a JSON
    string, whereas Qwen2.5's ``apply_chat_template`` Jinja template frequently
    applies ``| tojson`` to ``tool_call.arguments``. Converting valid JSON object
    strings back to dicts prevents double-encoded JSON strings.
    """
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
            return {"value": parsed}
        except ValueError:
            return {"raw": raw_args}
    return {}


def normalize_messages_for_template(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize Executive JSONL messages for ``tokenizer.apply_chat_template``."""
    normalized: List[Dict[str, Any]] = []
    tool_names_by_id: Dict[str, str] = {}

    for msg in messages:
        role = msg.get("role")
        if role in ("system", "user"):
            content = msg.get("content")
            normalized.append(
                {
                    "role": role,
                    "content": content if isinstance(content, str) else ("" if content is None else str(content)),
                }
            )
        elif role == "assistant":
            content = msg.get("content")
            content_str = content if isinstance(content, str) else ("" if content is None else str(content))
            raw_tool_calls = msg.get("tool_calls") or []
            clean_tool_calls = []
            for idx, tc in enumerate(raw_tool_calls):
                fn = tc.get("function") or {}
                tc_id = tc.get("id") or f"call_{idx}"
                name = fn.get("name") or ""
                tool_names_by_id[tc_id] = name
                clean_tool_calls.append(
                    {
                        "id": tc_id,
                        "type": tc.get("type") or "function",
                        "function": {
                            "name": name,
                            "arguments": _parse_tool_arguments(fn.get("arguments")),
                        },
                    }
                )
            assistant_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": content_str,
            }
            if clean_tool_calls:
                assistant_msg["tool_calls"] = clean_tool_calls
            if clean_tool_calls or content_str.strip():
                normalized.append(assistant_msg)
        elif role == "tool":
            raw_content = msg.get("content")
            content_str = (
                raw_content
                if isinstance(raw_content, str)
                else json.dumps(raw_content, ensure_ascii=False)
            )
            tc_id = msg.get("tool_call_id") or ""
            tool_name = msg.get("name") or tool_names_by_id.get(tc_id)
            tool_msg: Dict[str, Any] = {
                "role": "tool",
                "content": content_str,
            }
            if tc_id:
                tool_msg["tool_call_id"] = tc_id
            if tool_name:
                tool_msg["name"] = tool_name
            normalized.append(tool_msg)

    # Ensure conversation ends on a completed assistant response (not a pending tool call).
    while normalized and (
        normalized[-1]["role"] != "assistant" or "tool_calls" in normalized[-1]
    ):
        normalized.pop()

    return normalized


def load_training_dataset(
    dataset_path: str | Path,
    backends: Optional[Sequence[str]] = None,
    model_filter: Optional[str] = None,
    min_timestamp: Optional[int] = None,
    dedupe: bool = False,
) -> List[TrainingExample]:
    """Load and validate JSONL records written by ``Executive.clear_context()``."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {path}")

    allowed_backends = {b.strip().lower() for b in backends if b.strip()} if backends else None
    examples: List[TrainingExample] = []
    seen_keys = set()
    skipped_invalid = 0
    skipped_filtered = 0

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed JSON at %s:%d: %s", path, line_no, exc)
                skipped_invalid += 1
                continue

            if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
                logger.warning("Skipping record without 'messages' list at %s:%d", path, line_no)
                skipped_invalid += 1
                continue

            backend = str(record.get("backend") or "")
            model_name = str(record.get("model") or "")
            timestamp = int(record.get("timestamp") or 0)

            if allowed_backends and backend.lower() not in allowed_backends:
                skipped_filtered += 1
                continue
            if model_filter and model_filter not in model_name:
                skipped_filtered += 1
                continue
            if min_timestamp is not None and timestamp < min_timestamp:
                skipped_filtered += 1
                continue

            messages = normalize_messages_for_template(record["messages"])
            has_user = any(m["role"] == "user" for m in messages)
            has_assistant = any(m["role"] == "assistant" for m in messages)
            if not (has_user and has_assistant):
                logger.warning("Skipping incomplete conversation at %s:%d", path, line_no)
                skipped_invalid += 1
                continue

            tools = record.get("tools") or []
            if not isinstance(tools, list):
                tools = []

            if dedupe:
                dedupe_key = json.dumps({"messages": messages, "tools": tools}, sort_keys=True, ensure_ascii=False)
                if dedupe_key in seen_keys:
                    skipped_filtered += 1
                    continue
                seen_keys.add(dedupe_key)

            examples.append(
                TrainingExample(
                    messages=messages,
                    tools=tools,
                    backend=backend,
                    model=model_name,
                    timestamp=timestamp,
                )
            )

    logger.info(
        "Loaded %d conversations from %s (skipped_invalid=%d, skipped_filtered=%d).",
        len(examples),
        path,
        skipped_invalid,
        skipped_filtered,
    )
    return examples


def _find_assistant_char_spans(
    tokenizer: Any,
    messages: Sequence[Dict[str, Any]],
    tools: Sequence[Dict[str, Any]],
    full_text: str,
) -> Optional[List[Tuple[int, int]]]:
    """Compute character spans ``(start, end)`` for every assistant turn in ``full_text``."""
    spans: List[Tuple[int, int]] = []
    tools_arg = list(tools) if tools else None

    for idx, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue

        if idx == 0:
            prefix_before = ""
        else:
            prefix_before = tokenizer.apply_chat_template(
                list(messages[:idx]),
                tools=tools_arg,
                tokenize=False,
                add_generation_prompt=True,
            )

        prefix_after = tokenizer.apply_chat_template(
            list(messages[: idx + 1]),
            tools=tools_arg,
            tokenize=False,
            add_generation_prompt=False,
        )

        if not (full_text.startswith(prefix_after) and prefix_after.startswith(prefix_before)):
            return None

        spans.append((len(prefix_before), len(prefix_after)))

    return spans


def encode_conversation(
    example: TrainingExample,
    tokenizer: Any,
    max_seq_length: int,
    assistant_only_loss: bool = True,
    warn_state: Optional[Dict[str, bool]] = None,
) -> Optional[Dict[str, List[int]]]:
    """Render and tokenize one conversation with optional assistant-only loss masking."""
    tools_arg = example.tools if example.tools else None
    full_text = tokenizer.apply_chat_template(
        example.messages,
        tools=tools_arg,
        tokenize=False,
        add_generation_prompt=False,
    )

    encoded = tokenizer(
        full_text,
        return_offsets_mapping=assistant_only_loss,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_length,
    )
    input_ids: List[int] = list(encoded["input_ids"])
    attention_mask: List[int] = list(encoded["attention_mask"])

    if not input_ids:
        return None

    if not assistant_only_loss:
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": list(input_ids),
        }

    spans = _find_assistant_char_spans(tokenizer, example.messages, example.tools, full_text)
    if spans is None:
        if warn_state is None or not warn_state.get("template_fallback"):
            logger.warning(
                "Chat template does not preserve prefix boundaries; falling back to full-sequence loss."
            )
            if warn_state is not None:
                warn_state["template_fallback"] = True
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": list(input_ids),
        }

    offsets = encoded["offset_mapping"]
    labels = [-100] * len(input_ids)
    for tok_idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_end <= tok_start:
            continue
        for span_start, span_end in spans:
            if tok_end > span_start and tok_start < span_end:
                labels[tok_idx] = input_ids[tok_idx]
                break

    if all(label == -100 for label in labels):
        return None

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class ChatSFTDataCollator:
    """Pad variable-length causal LM sequences with ``-100`` label masking."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[Dict[str, List[int]]]) -> Dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


class ListDataset:
    """Minimal map-style dataset wrapper for tokenized examples."""

    def __init__(self, items: List[Dict[str, List[int]]]):
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self._items[idx]


def _resolve_torch_dtype(dtype_name: str):
    import torch

    if dtype_name == "fp32":
        return torch.float32
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def _dtype_kwarg(compute_dtype: Any) -> Dict[str, Any]:
    """Use ``dtype`` on newer transformers (>=4.56) and ``torch_dtype`` on older releases."""
    import transformers

    try:
        major, minor = (int(p) for p in transformers.__version__.split(".")[:2])
        key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    except ValueError:
        key = "torch_dtype"
    return {key: compute_dtype}


def _find_llama_cpp_tool(filename: str, llama_cpp_dir: Optional[str]) -> Optional[Path]:
    """Locate a llama.cpp conversion script or binary."""
    candidates: List[Path] = []
    if llama_cpp_dir:
        base = Path(llama_cpp_dir)
        candidates.extend([base / filename, base / "build" / "bin" / filename])
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        base = Path(env_dir)
        candidates.extend([base / filename, base / "build" / "bin" / filename])

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    which_hit = shutil.which(filename)
    return Path(which_hit) if which_hit else None


def _resolve_local_hf_dir(base_model: str) -> Optional[Path]:
    """Return a local directory containing config.json for ``base_model``, if cached."""
    local_path = Path(base_model)
    if local_path.is_dir():
        return local_path
    try:
        from huggingface_hub import snapshot_download

        cached = snapshot_download(repo_id=base_model, local_files_only=True)
        return Path(cached)
    except Exception:
        return None


def export_lora_to_gguf(
    adapter_dir: Path,
    base_model: str,
    gguf_lora_out: Path,
    llama_cpp_dir: Optional[str],
    outtype: str = "f16",
) -> Path:
    """Convert a saved PEFT LoRA adapter directory to a GGUF LoRA file."""
    converter = _find_llama_cpp_tool("convert_lora_to_gguf.py", llama_cpp_dir)
    if converter is None:
        raise FileNotFoundError(
            "Could not find 'convert_lora_to_gguf.py'. Pass --llama-cpp-dir /path/to/llama.cpp "
            "or set LLAMA_CPP_DIR."
        )

    local_base = _resolve_local_hf_dir(base_model)
    gguf_lora_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(converter),
        "--outfile",
        str(gguf_lora_out),
        "--outtype",
        outtype,
    ]
    if local_base is not None:
        cmd.extend(["--base", str(local_base)])
    else:
        cmd.extend(["--base-model-id", base_model])
    cmd.append(str(adapter_dir))

    logger.info("Running GGUF LoRA export: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    logger.info("Exported GGUF LoRA adapter to %s", gguf_lora_out)
    return gguf_lora_out


def merge_and_quantize_gguf(
    adapter_dir: Path,
    base_model: str,
    tokenizer: Any,
    output_dir: Path,
    quant_type: str,
    llama_cpp_dir: Optional[str],
) -> Path:
    """Merge LoRA weights into FP16 base model, convert to GGUF, and quantize."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    merged_dir = output_dir / "merged-hf"
    merged_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading unquantized base model (%s) to merge LoRA adapter...", base_model)
    merge_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        device_map="auto" if torch.cuda.is_available() else None,
        **_dtype_kwarg(merge_dtype),
    )
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    logger.info("Saved merged Hugging Face model to %s", merged_dir)

    convert_hf = _find_llama_cpp_tool("convert_hf_to_gguf.py", llama_cpp_dir)
    quantizer = _find_llama_cpp_tool("llama-quantize", llama_cpp_dir)
    if convert_hf is None or quantizer is None:
        raise FileNotFoundError(
            "Merged HF model was saved, but 'convert_hf_to_gguf.py' and 'llama-quantize' "
            "are required for GGUF quantization. Pass --llama-cpp-dir /path/to/llama.cpp."
        )

    f16_gguf = output_dir / "merged-f16.gguf"
    quant_gguf = output_dir / f"qwen2.5-1.5b-instruct-xrp-{quant_type.lower()}.gguf"

    subprocess.run(
        [sys.executable, str(convert_hf), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"],
        check=True,
    )
    subprocess.run(
        [str(quantizer), str(f16_gguf), str(quant_gguf), quant_type.upper()],
        check=True,
    )
    logger.info("Quantized merged GGUF written to %s", quant_gguf)
    return quant_gguf


def _print_dataset_summary(examples: Sequence[TrainingExample]) -> None:
    backend_counts: Dict[str, int] = {}
    tool_call_convos = 0
    total_assistant_turns = 0

    for ex in examples:
        key = f"{ex.backend or 'unknown'}:{ex.model or 'unknown'}"
        backend_counts[key] = backend_counts.get(key, 0) + 1
        has_tool_call = False
        for msg in ex.messages:
            if msg["role"] == "assistant":
                total_assistant_turns += 1
                if msg.get("tool_calls"):
                    has_tool_call = True
        if has_tool_call:
            tool_call_convos += 1

    logger.info(
        "Dataset summary: %d conversations, %d assistant turns, %d with tool_calls, sources=%s",
        len(examples),
        total_assistant_turns,
        tool_call_convos,
        backend_counts,
    )


def _split_train_val(
    items: List[Dict[str, List[int]]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, List[int]]], List[Dict[str, List[int]]]]:
    if val_ratio <= 0.0 or len(items) < 2:
        return items, []
    import random

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    if val_count >= len(shuffled):
        val_count = 1
    return shuffled[val_count:], shuffled[:val_count]


def _build_training_args(args: argparse.Namespace, output_dir: Path, has_val: bool, compute_dtype: Any):
    import torch
    from transformers import TrainingArguments

    use_bf16 = compute_dtype == torch.bfloat16
    use_fp16 = compute_dtype == torch.float16

    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "logging_steps": args.logging_steps,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "remove_unused_columns": False,
        "report_to": "none",
        "seed": args.seed,
    }

    sig_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_value = "epoch" if has_val else "no"
    if "eval_strategy" in sig_params:
        kwargs["eval_strategy"] = eval_value
    elif "evaluation_strategy" in sig_params:
        kwargs["evaluation_strategy"] = eval_value

    if "optim" in sig_params and args.qlora:
        kwargs["optim"] = "paged_adamw_8bit"

    if "gradient_checkpointing_kwargs" in sig_params and args.gradient_checkpointing:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig_params}
    return TrainingArguments(**filtered_kwargs)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA post-training for Qwen2.5-1.5B-Instruct using Executive node JSONL logs."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET_PATH,
        help=f"Path to Executive training_data.jsonl (default: {DEFAULT_DATASET_PATH})",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=DEFAULT_BASE_MODEL,
        help=(
            "Hugging Face model ID or local HF directory matching qwen2.5-1.5b-instruct-q4_k_m.gguf "
            f"(default: {DEFAULT_BASE_MODEL})"
        ),
    )
    parser.add_argument(
        "--gguf-model",
        type=str,
        default=DEFAULT_GGUF_MODEL,
        help=f"Robot runtime GGUF path for deployment reference (default: {DEFAULT_GGUF_MODEL})",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save the trained PEFT LoRA adapter (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--backend",
        action="append",
        dest="backends",
        help="Filter training records by Executive backend (repeatable, e.g. --backend gemini)",
    )
    parser.add_argument(
        "--model-filter",
        type=str,
        default=None,
        help="Only include records whose 'model' field contains this substring",
    )
    parser.add_argument(
        "--min-timestamp",
        type=int,
        default=None,
        help="Only include records with timestamp >= MIN_TIMESTAMP",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Deduplicate identical (messages, tools) conversations",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=2048,
        help="Maximum tokenized sequence length (default: 2048)",
    )
    parser.add_argument(
        "--train-on-prompt",
        action="store_true",
        help="Compute loss on system/user/tool tokens as well (default masks non-assistant turns)",
    )
    parser.add_argument(
        "--qlora",
        action="store_true",
        help="Load base model in 4-bit NF4 via bitsandbytes for lower VRAM usage",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Compute/model dtype (default: auto)",
    )
    parser.add_argument("--epochs", type=float, default=3.0, help="Training epochs (default: 3)")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Learning rate (default: 2e-4)")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size (default: 1)")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (default: 8)")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="Warmup ratio (default: 0.05)")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay (default: 0.01)")
    parser.add_argument("--logging-steps", type=int, default=1, help="Log every N steps (default: 1)")
    parser.add_argument("--val-ratio", type=float, default=0.0, help="Validation split ratio (default: 0.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_false",
        dest="gradient_checkpointing",
        help="Disable gradient checkpointing",
    )
    parser.set_defaults(gradient_checkpointing=True)

    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank r (default: 16)")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha (default: 32)")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout (default: 0.05)")
    parser.add_argument(
        "--target-modules",
        type=str,
        default=",".join(DEFAULT_TARGET_MODULES),
        help="Comma-separated LoRA target module names",
    )

    parser.add_argument(
        "--export-gguf",
        action="store_true",
        help="Convert the trained PEFT LoRA adapter to GGUF via llama.cpp convert_lora_to_gguf.py",
    )
    parser.add_argument(
        "--gguf-lora-out",
        type=str,
        default=None,
        help="Output path for converted GGUF LoRA file (default: <output-dir>/adapter.gguf)",
    )
    parser.add_argument(
        "--merge-and-quantize",
        action="store_true",
        help="Merge LoRA into FP16 base model and convert/quantize to a standalone GGUF",
    )
    parser.add_argument(
        "--quant-type",
        type=str,
        default="Q4_K_M",
        help="GGUF quantization type when --merge-and-quantize is set (default: Q4_K_M)",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=str,
        default=None,
        help="Path to llama.cpp checkout containing convert_lora_to_gguf.py / llama-quantize",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset (and tokenizer encoding if transformers is installed) without training",
    )
    parser.add_argument(
        "--loglevel",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.loglevel),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    examples = load_training_dataset(
        args.dataset,
        backends=args.backends,
        model_filter=args.model_filter,
        min_timestamp=args.min_timestamp,
        dedupe=args.dedupe,
    )
    if not examples:
        logger.error("No usable training conversations found in %s.", args.dataset)
        return 1

    _print_dataset_summary(examples)

    if args.dry_run:
        try:
            from transformers import AutoTokenizer
        except ImportError:
            logger.info("Dry run complete (install requirements-train.txt to test tokenization).")
            return 0

        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        warn_state: Dict[str, bool] = {}
        encoded = [
            item
            for ex in examples
            if (
                item := encode_conversation(
                    ex,
                    tokenizer,
                    args.max_seq_length,
                    assistant_only_loss=not args.train_on_prompt,
                    warn_state=warn_state,
                )
            )
            is not None
        ]
        total_tokens = sum(len(x["input_ids"]) for x in encoded)
        supervised_tokens = sum(sum(1 for l in x["labels"] if l != -100) for x in encoded)
        logger.info(
            "Dry-run tokenization succeeded: %d/%d usable samples, %d total tokens, %d supervised tokens.",
            len(encoded),
            len(examples),
            total_tokens,
            supervised_tokens,
        )
        return 0 if encoded else 1

    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer
    except ImportError as exc:
        logger.error(
            "Missing training dependency (%s). Install with: pip install -r requirements-train.txt",
            exc,
        )
        return 1

    compute_dtype = _resolve_torch_dtype(args.dtype)
    if args.qlora:
        if not torch.cuda.is_available():
            logger.error(
                "--qlora requires a CUDA GPU (torch.cuda.is_available() is False on this host). "
                "Run on a CUDA-enabled machine/Jetson, or omit --qlora for non-quantized training."
            )
            return 1
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            logger.error("QLoRA requires bitsandbytes and compatible transformers: %s", exc)
            return 1
    elif not torch.cuda.is_available():
        logger.warning(
            "No CUDA GPU detected (torch.cuda.is_available() is False); training on CPU will be slow."
        )

    logger.info(
        "Preparing LoRA post-training: base_model=%s, target_gguf=%s, device=%s, dtype=%s, qlora=%s",
        args.base_model,
        args.gguf_model,
        "cuda" if torch.cuda.is_available() else "cpu",
        compute_dtype,
        args.qlora,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    warn_state = {}
    encoded_examples: List[Dict[str, List[int]]] = []
    for ex in examples:
        encoded = encode_conversation(
            ex,
            tokenizer,
            args.max_seq_length,
            assistant_only_loss=not args.train_on_prompt,
            warn_state=warn_state,
        )
        if encoded is not None:
            encoded_examples.append(encoded)

    if not encoded_examples:
        logger.error("All training conversations were dropped after tokenization/truncation.")
        return 1

    dropped_tok = len(examples) - len(encoded_examples)
    if dropped_tok:
        logger.warning("Dropped %d conversations with no supervised tokens after truncation.", dropped_tok)

    train_items, val_items = _split_train_val(encoded_examples, args.val_ratio, args.seed)
    train_dataset = ListDataset(train_items)
    eval_dataset = ListDataset(val_items) if val_items else None
    logger.info("Training samples: %d | Validation samples: %d", len(train_items), len(val_items))

    model_kwargs: Dict[str, Any] = {}
    if args.qlora:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs.update(_dtype_kwarg(compute_dtype))
        if torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"

    logger.info("Loading base model %s (first run downloads ~3.1 GB from Hugging Face)...", args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    model.config.use_cache = False

    if args.qlora:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.gradient_checkpointing
        )
    elif args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = _build_training_args(args, output_dir, bool(eval_dataset), compute_dtype)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=ChatSFTDataCollator(tokenizer.pad_token_id),
    )

    trainer.train()

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    logger.info("Saved LoRA adapter and tokenizer to %s", output_dir)

    gguf_lora_out = (
        Path(args.gguf_lora_out) if args.gguf_lora_out else (output_dir / "adapter.gguf")
    )
    if args.export_gguf:
        export_lora_to_gguf(
            adapter_dir=output_dir,
            base_model=args.base_model,
            gguf_lora_out=gguf_lora_out,
            llama_cpp_dir=args.llama_cpp_dir,
        )

    if args.merge_and_quantize:
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        merge_and_quantize_gguf(
            adapter_dir=output_dir,
            base_model=args.base_model,
            tokenizer=tokenizer,
            output_dir=output_dir,
            quant_type=args.quant_type,
            llama_cpp_dir=args.llama_cpp_dir,
        )

    if not args.export_gguf:
        logger.info(
            "Next step: convert adapter to GGUF and serve with your robot's %s:\n"
            "  python /path/to/llama.cpp/convert_lora_to_gguf.py --outfile %s --base-model-id %s %s\n"
            "  llama-server -m %s --lora %s --port 8080 --jinja",
            args.gguf_model,
            gguf_lora_out,
            args.base_model,
            output_dir,
            args.gguf_model,
            gguf_lora_out,
        )
    else:
        logger.info(
            "Serve on the robot with:\n  llama-server -m %s --lora %s --port 8080 --jinja",
            args.gguf_model,
            gguf_lora_out,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
