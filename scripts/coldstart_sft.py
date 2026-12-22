"""Phase 2c (Option B): Strictly Pre-1913 Syntax-Only Cold-Start QLoRA Warmup.

Teaches `typewriter-ai/typewriter-1913-7B-base` ONLY the two-line algebraic format
(`CURRENT_ASSUMPTION:` + `EQUATION:` + `END`) and dynamic symbol-binding using 80
strictly pre-1913 classical physics examples (40 laws x standard + randomized neutral
symbol-swap) while holding out 20 unseen pre-1913 validation examples (10 laws x 2)
to verify symbol-binding generalization.

Scientific & Compute Safeguards:
- Base weights only (validated via `validate_base_model_id`).
- Runs `verify_coldstart_example` on all 100 examples before loading model weights.
- Completion-only cross-entropy loss masking (`-100` on all prompt tokens).
- Conservative LoRA (`r=16, alpha=32`, 3 epochs = 60 optimizer steps, `lr=1.5e-4`).
- Saves PEFT adapter + metrics JSON locally and to Google Drive, asserting non-empty
  `adapter_model.safetensors` / `adapter_model.bin`.

Usage (Colab L4):
    python -m scripts.coldstart_sft \
        --model-id typewriter-ai/typewriter-1913-7B-base \
        --output-dir results/option_b_coldstart \
        --drive-dir /content/drive/MyDrive/discovery-1913-rlvr/option_b_coldstart
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
from typing import Any, Sequence

import numpy as np

from audits.bpb_canary import DEFAULT_MODEL_ID, validate_base_model_id
from audits.zero_shot_baseline import STOP_STRINGS, truncate_at_stop
from oracles.base import check_dimensions, extract_structured_fields, safe_parse_equation
from scripts.pre1913_coldstart_data import (
    build_coldstart_examples,
    verify_coldstart_example,
)


def build_sft_tokens_and_labels(
    tokenizer: Any,
    prompt: str,
    completion: str,
    max_length: int = 768,
) -> dict[str, Any]:
    """Tokenize `(prompt, completion)` with completion-only loss masking (`-100` on prompt)."""
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=True))
    full_ids = list(tokenizer.encode(prompt + completion, add_special_tokens=True))

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and (not full_ids or full_ids[-1] != eos_id):
        full_ids.append(int(eos_id))

    # Align prompt/completion boundary safely even if BPE merges across boundary.
    lcp = 0
    while lcp < len(prompt_ids) and lcp < len(full_ids) and prompt_ids[lcp] == full_ids[lcp]:
        lcp += 1

    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]
        lcp = min(lcp, max_length - 1)

    labels = [-100] * lcp + full_ids[lcp:]
    attention_mask = [1] * len(full_ids)

    n_comp = len(full_ids) - lcp
    if lcp < 1 or n_comp < 1:
        raise ValueError(
            f"Invalid completion mask: prompt_tokens={lcp}, completion_tokens={n_comp}"
        )

    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_tokens": lcp,
        "completion_tokens": n_comp,
    }


def evaluate_val_completions(
    val_examples: Sequence[dict[str, Any]],
    completions: Sequence[str],
) -> dict[str, Any]:
    """Check syntax validity, symbol-binding compliance, and dimensional consistency on unseen laws."""
    if len(val_examples) != len(completions):
        raise ValueError(
            f"Mismatched lengths: {len(val_examples)} val_examples vs {len(completions)} completions"
        )

    per_item: list[dict[str, Any]] = []
    for rec, comp in zip(val_examples, completions):
        assumption, raw_eq = extract_structured_fields(comp)
        format_ok = bool(assumption is not None and raw_eq is not None)
        syntax_ok = False
        dim_ok = False
        parse_err: str | None = None
        parsed_str: str | None = None

        if raw_eq is not None:
            sym_names = list(rec["symbol_dims"].keys())
            expr, _, err = safe_parse_equation(raw_eq, sym_names, {rec["target_symbol"]})
            if err is None and expr is not None:
                syntax_ok = True
                parsed_str = str(expr)
                dim_ok, _ = check_dimensions(expr, rec["symbol_dims"], rec["target_dim"])
            else:
                parse_err = err

        per_item.append(
            {
                "id": rec["id"],
                "symbol_swap": rec["symbol_swap"],
                "format_ok": format_ok,
                "syntax_ok": syntax_ok,
                "dim_ok": dim_ok,
                "assumption": assumption,
                "equation": raw_eq,
                "parsed_expr": parsed_str,
                "error": parse_err,
            }
        )

    def _agg(subset: Sequence[dict[str, Any]]) -> dict[str, float | int]:
        if not subset:
            return {"n": 0, "format_rate": 0.0, "syntax_rate": 0.0, "dim_ok_rate": 0.0}
        return {
            "n": len(subset),
            "format_rate": float(np.mean([1.0 if r["format_ok"] else 0.0 for r in subset])),
            "syntax_rate": float(np.mean([1.0 if r["syntax_ok"] else 0.0 for r in subset])),
            "dim_ok_rate": float(np.mean([1.0 if r["dim_ok"] else 0.0 for r in subset])),
        }

    std_items = [r for r in per_item if not r["symbol_swap"]]
    swap_items = [r for r in per_item if r["symbol_swap"]]
    return {
        "overall": _agg(per_item),
        "standard": _agg(std_items),
        "symbol_swap": _agg(swap_items),
        "samples": per_item[:6],
    }


def _assert_adapter_weights_present(adapter_dir: Path) -> Path:
    """Assert non-empty PEFT adapter weights exist on disk."""
    for fname in ("adapter_model.safetensors", "adapter_model.bin"):
        cand = adapter_dir / fname
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    raise FileNotFoundError(
        f"Missing non-empty adapter_model.safetensors or adapter_model.bin in {adapter_dir}"
    )


def _collate_padded(batch: Sequence[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    import torch

    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = []
    attention_mask = []
    labels = []
    for item in batch:
        pad_n = max_length_diff = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_id] * pad_n)
        attention_mask.append(item["attention_mask"] + [0] * pad_n)
        labels.append(item["labels"] + [-100] * max_length_diff)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _compute_dataset_loss(
    model: Any, encoded_items: Sequence[dict[str, Any]], pad_id: int, batch_size: int, device: Any
) -> float:
    import torch

    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for start in range(0, len(encoded_items), batch_size):
            batch = _collate_padded(encoded_items[start : start + batch_size], pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            losses.append(float(out.loss.detach().cpu().item()))
    return float(np.mean(losses)) if losses else float("nan")


def run_coldstart_sft(
    model_id: str = DEFAULT_MODEL_ID,
    output_dir: Path = Path("results/option_b_coldstart"),
    drive_dir: Path | None = None,
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 2,
    lr: float = 1.5e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_length: int = 768,
    seed: int = 42,
) -> dict[str, Any]:
    """Run conservative pre-1913 syntax-only QLoRA SFT and validate symbol-binding."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    validate_base_model_id(model_id)

    # Fail-fast dataset verification BEFORE loading weights.
    train_examples, val_examples = build_coldstart_examples(seed=seed)
    for rec in (*train_examples, *val_examples):
        verify_coldstart_example(rec)
    print(
        f"[COLDSTART] Verified {len(train_examples)} train + {len(val_examples)} held-out val "
        f"strictly pre-1913 examples (0 leaks, 0 structural priming)."
    )

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    train_encoded = [
        build_sft_tokens_and_labels(tokenizer, r["prompt"], r["completion"], max_length=max_length)
        for r in train_examples
    ]
    val_encoded = [
        build_sft_tokens_and_labels(tokenizer, r["prompt"], r["completion"], max_length=max_length)
        for r in val_examples
    ]

    compute_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=False,
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    device = next(model.parameters()).device
    steps_per_epoch = math.ceil(len(train_encoded) / (batch_size * grad_accum))
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.1 * total_opt_steps))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        progress = float(cur_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    val_loss_init = _compute_dataset_loss(model, val_encoded, pad_id, batch_size, device)
    print(f"[COLDSTART] Step 0 | held-out val loss = {val_loss_init:.4f}")

    epoch_history: list[dict[str, Any]] = []
    opt_step = 0
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_encoded)).tolist()
        running_loss: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        micro_count = 0

        for idx_pos in range(0, len(order), batch_size):
            batch_items = [train_encoded[i] for i in order[idx_pos : idx_pos + batch_size]]
            batch = _collate_padded(batch_items, pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / float(grad_accum)
            loss.backward()
            running_loss.append(float(out.loss.detach().cpu().item()))
            micro_count += 1

            is_last = idx_pos + batch_size >= len(order)
            if micro_count % grad_accum == 0 or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

        train_loss_ep = float(np.mean(running_loss))
        val_loss_ep = _compute_dataset_loss(model, val_encoded, pad_id, batch_size, device)
        epoch_history.append(
            {
                "epoch": ep,
                "optimizer_step": opt_step,
                "train_loss": train_loss_ep,
                "val_loss": val_loss_ep,
            }
        )
        print(
            f"[COLDSTART] Epoch {ep}/{epochs} (step {opt_step}) | "
            f"train_loss={train_loss_ep:.4f} | val_loss={val_loss_ep:.4f}"
        )

    # Greedy validation generation on all 20 unseen pre-1913 validation examples.
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    val_completions: list[str] = []
    for start in range(0, len(val_examples), 4):
        chunk = val_examples[start : start + 4]
        prompts = [r["prompt"] for r in chunk]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            try:
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=96,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=tokenizer.eos_token_id,
                    stop_strings=list(STOP_STRINGS),
                    tokenizer=tokenizer,
                )
            except TypeError:
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=96,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
        for row in gen_ids:
            decoded = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
            cleaned = truncate_at_stop(decoded, STOP_STRINGS)
            val_completions.append(f"CURRENT_ASSUMPTION:{cleaned}")

    val_gen_metrics = evaluate_val_completions(val_examples, val_completions)
    print(
        f"[COLDSTART VAL GEN] unseen pre-1913 syntax_rate={val_gen_metrics['overall']['syntax_rate']:.2f} "
        f"(std={val_gen_metrics['standard']['syntax_rate']:.2f}, "
        f"swap={val_gen_metrics['symbol_swap']['syntax_rate']:.2f}), "
        f"dim_ok_rate={val_gen_metrics['overall']['dim_ok_rate']:.2f}"
    )

    # Save LoRA adapter locally and verify non-empty weights.
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(adapter_dir))
    local_weights = _assert_adapter_weights_present(adapter_dir)

    metrics = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "epochs": epochs,
        "optimizer_steps": opt_step,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "seed": seed,
        "val_loss_init": val_loss_init,
        "epoch_history": epoch_history,
        "val_generation_metrics": val_gen_metrics,
        "adapter_weights_file": local_weights.name,
        "adapter_weights_bytes": local_weights.stat().st_size,
    }
    metrics_path = output_dir / "coldstart_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Sync adapter & metrics to Google Drive and assert non-empty weights on Drive.
    if drive_dir is not None and drive_dir.parent.exists():
        drive_dir.mkdir(parents=True, exist_ok=True)
        drive_adapter_dir = drive_dir / "adapter"
        if drive_adapter_dir.exists():
            shutil.rmtree(drive_adapter_dir)
        shutil.copytree(adapter_dir, drive_adapter_dir)
        drive_weights = _assert_adapter_weights_present(drive_adapter_dir)
        shutil.copy2(metrics_path, drive_dir / metrics_path.name)
        print(
            f"[SAVED] Verified Drive adapter: {drive_weights} ({drive_weights.stat().st_size:,} bytes)"
        )

    del model, base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2c (Option B): Pre-1913 Syntax-Only Cold-Start QLoRA SFT."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output-dir", default="results/option_b_coldstart")
    parser.add_argument(
        "--drive-dir",
        default="/content/drive/MyDrive/discovery-1913-rlvr/option_b_coldstart",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_coldstart_sft(
        model_id=args.model_id,
        output_dir=Path(args.output_dir),
        drive_dir=Path(args.drive_dir) if args.drive_dir else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
