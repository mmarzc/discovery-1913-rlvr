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
import struct
from typing import Any, Sequence

import numpy as np

from audits.bpb_canary import DEFAULT_MODEL_ID, validate_base_model_id
from audits.zero_shot_baseline import STOP_STRINGS, truncate_at_stop
from oracles.base import (
    check_dimensions,
    evaluate_prediction_check,
    extract_structured_fields,
    extract_structured_fields_strict,
    safe_parse_equation,
)
from scripts.pre1913_coldstart_data import (
    build_coldstart_examples,
    verify_coldstart_example,
)
from scripts.pre1913_coldstart_v2 import (
    build_coldstart_v2_dataset,
    verify_coldstart_v2_example,
)

VALID_COLDSTART_VERSIONS: tuple[str, ...] = ("v1", "v2")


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
        if eos_id is not None:
            full_ids[-1] = int(eos_id)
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
    strict_v3: bool = False,
) -> dict[str, Any]:
    """Check syntax validity, symbol-binding compliance, and dimensional consistency on unseen laws."""
    if len(val_examples) != len(completions):
        raise ValueError(
            f"Mismatched lengths: {len(val_examples)} val_examples vs {len(completions)} completions"
        )

    per_item: list[dict[str, Any]] = []
    for rec, comp in zip(val_examples, completions):
        pred_raw: str | None = None
        if strict_v3:
            assumption, raw_eq, pred_raw, struct_err = extract_structured_fields_strict(comp)
            format_ok = bool(struct_err is None and assumption is not None and raw_eq is not None)
        else:
            assumption, raw_eq = extract_structured_fields(comp)
            struct_err = None
            format_ok = bool(assumption is not None and raw_eq is not None)
        syntax_ok = False
        dim_ok = False
        parse_err: str | None = struct_err
        parsed_str: str | None = None
        pc_present: bool | None = None
        pc_self_ok: bool | None = None
        pc_gt_ok: bool | None = None

        has_pc_query = rec.get("prediction_check_var") is not None and rec.get("prediction_check_k") is not None
        if has_pc_query:
            pc_present = False
            pc_self_ok = False
            pc_gt_ok = False

        if format_ok and raw_eq is not None:
            sym_names = list(rec["symbol_dims"].keys())
            expr, _, err = safe_parse_equation(
                raw_eq, sym_names, {rec["target_symbol"]}, positive_symbols=strict_v3
            )
            if err is None and expr is not None:
                syntax_ok = True
                parsed_str = str(expr)
                dim_ok, _ = check_dimensions(expr, rec["symbol_dims"], rec["target_dim"])
                if has_pc_query:
                    true_expr, _, _ = safe_parse_equation(
                        rec["equation"], sym_names, {rec["target_symbol"]}, positive_symbols=strict_v3
                    )
                    if true_expr is not None:
                        pc_res = evaluate_prediction_check(
                            raw_check=pred_raw,
                            expr=expr,
                            true_expr=true_expr,
                            query_var=str(rec["prediction_check_var"]),
                            query_k=float(rec["prediction_check_k"]),
                            active_symbols=sym_names,
                            positive_symbols=strict_v3,
                        )
                        pc_present = pc_res["prediction_check_parsed_ratio"] is not None
                        pc_self_ok = bool(pc_res["prediction_check_self_consistent"])
                        pc_gt_ok = bool(pc_res["prediction_check_gt_consistent"])
            else:
                parse_err = err

        per_item.append(
            {
                "id": rec["id"],
                "symbol_swap": rec["symbol_swap"],
                "format_ok": format_ok,
                "syntax_ok": syntax_ok,
                "dim_ok": dim_ok,
                "has_div_op": bool(syntax_ok and raw_eq and "/" in raw_eq),
                "pc_present": pc_present,
                "pc_self_consistent": pc_self_ok,
                "pc_gt_consistent": pc_gt_ok,
                "assumption": assumption,
                "equation": raw_eq,
                "prediction_check": pred_raw,
                "parsed_expr": parsed_str,
                "error": parse_err,
            }
        )

    def _agg(subset: Sequence[dict[str, Any]]) -> dict[str, float | int | None]:
        if not subset:
            return {"n": 0, "format_rate": 0.0, "syntax_rate": 0.0, "dim_ok_rate": 0.0, "div_rate": 0.0}
        syn_rows = [r for r in subset if r["syntax_ok"]]
        out: dict[str, float | int | None] = {
            "n": len(subset),
            "format_rate": float(np.mean([1.0 if r["format_ok"] else 0.0 for r in subset])),
            "syntax_rate": float(np.mean([1.0 if r["syntax_ok"] else 0.0 for r in subset])),
            "dim_ok_rate": float(np.mean([1.0 if r["dim_ok"] else 0.0 for r in subset])),
            "div_rate": (
                float(np.mean([1.0 if r["has_div_op"] else 0.0 for r in syn_rows]))
                if syn_rows
                else 0.0
            ),
        }
        pc_rows = [r for r in subset if r["pc_present"] is not None]
        if pc_rows:
            out["pc_present_rate"] = float(np.mean([1.0 if r["pc_present"] else 0.0 for r in pc_rows]))
            out["pc_self_consistent_rate"] = float(
                np.mean([1.0 if r["pc_self_consistent"] else 0.0 for r in pc_rows])
            )
            out["pc_gt_consistent_rate"] = float(
                np.mean([1.0 if r["pc_gt_consistent"] else 0.0 for r in pc_rows])
            )
        return out

    std_items = [r for r in per_item if not r["symbol_swap"]]
    swap_items = [r for r in per_item if r["symbol_swap"]]
    return {
        "strict_v3": bool(strict_v3),
        "overall": _agg(per_item),
        "standard": _agg(std_items),
        "symbol_swap": _agg(swap_items),
        "samples": per_item[:6],
    }


def compute_adapter_delta_stats(
    adapter_dir: Path, max_layers_sample: int = 8, max_elems_per_layer: int = 200_000
) -> dict[str, Any]:
    """Compute LoRA |dW| magnitude & simulated BF16 merge-underflow stats (pure Python/NumPy)."""
    weights_path = adapter_dir / "adapter_model.safetensors"
    cfg_path = adapter_dir / "adapter_config.json"
    if not weights_path.is_file():
        return {"available": False, "reason": "missing_safetensors"}

    scale = 2.0
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        r_val = float(cfg.get("r", 16) or 16)
        alpha_val = float(cfg.get("lora_alpha", 32) or 32)
        scale = alpha_val / r_val

    def _to_bf16(arr: np.ndarray) -> np.ndarray:
        u = arr.astype(np.float32).view(np.uint32)
        lsb = (u >> 16) & np.uint32(1)
        return ((u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)).view(np.float32)

    with weights_path.open("rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
        base_off = 8 + hlen
        a_keys = sorted(k for k in hdr if k != "__metadata__" and "lora_A" in k)
        if not a_keys:
            return {"available": False, "reason": "no_lora_A_keys"}

        step = max(1, len(a_keys) // max(1, int(max_layers_sample)))
        picked = a_keys[::step][:max_layers_sample]
        samples: list[np.ndarray] = []

        def _read_tensor(key: str) -> np.ndarray:
            meta = hdr[key]
            dt = meta["dtype"]
            shape = meta["shape"]
            s, e = meta["data_offsets"]
            fh.seek(base_off + s)
            raw = fh.read(e - s)
            if dt == "F32":
                return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            if dt == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                return u16.view(np.float32).reshape(shape).copy()
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()

        for ak in picked:
            bk = ak.replace("lora_A", "lora_B")
            if bk not in hdr:
                continue
            mat_a = _read_tensor(ak)
            mat_b = _read_tensor(bk)
            with np.errstate(all="ignore"):
                dw = (float(scale) * (mat_b.astype(np.float64) @ mat_a.astype(np.float64))).ravel()
            stride = max(1, len(dw) // max_elems_per_layer)
            samples.append(dw[::stride].astype(np.float32))

    if not samples:
        return {"available": False, "reason": "no_matched_pairs"}

    dw_all = np.concatenate(samples).astype(np.float32)
    abs_dw = np.abs(dw_all)
    rng = np.random.default_rng(0)
    w_sim = _to_bf16(rng.normal(0.0, 0.02, size=dw_all.shape).astype(np.float32))
    merged_sim = _to_bf16(w_sim + _to_bf16(dw_all))
    rec = merged_sim - w_sim
    dw_norm = float(np.linalg.norm(dw_all))
    rec_norm = float(np.linalg.norm(rec))
    cos_sim = float(np.dot(rec, dw_all) / (rec_norm * dw_norm + 1e-12)) if dw_norm > 0 else 0.0
    eff_scale = float(np.dot(rec, dw_all) / (dw_norm ** 2 + 1e-12)) if dw_norm > 0 else 0.0
    return {
        "available": True,
        "lora_scale": float(scale),
        "n_layers_total": len(a_keys),
        "n_layers_sampled": len(samples),
        "n_entries_sampled": int(len(dw_all)),
        "median_abs_dw": float(np.median(abs_dw)),
        "p90_abs_dw": float(np.quantile(abs_dw, 0.90)),
        "p99_abs_dw": float(np.quantile(abs_dw, 0.99)),
        "max_abs_dw": float(np.max(abs_dw)),
        "bf16_sim_zeroed_frac": float(np.mean(rec == 0.0)),
        "bf16_sim_cos_sim": cos_sim,
        "bf16_sim_effective_scale": eff_scale,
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
    dataset_version: str = "v1",
    include_units_scratchpad: bool = False,
    include_prediction_check: bool = False,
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
    if dataset_version not in VALID_COLDSTART_VERSIONS:
        raise ValueError(f"Unsupported dataset_version {dataset_version!r}; expected {VALID_COLDSTART_VERSIONS}")

    # Fail-fast dataset verification BEFORE loading weights.
    if dataset_version == "v2":
        train_examples, val_examples = build_coldstart_v2_dataset(
            seed=seed,
            include_units_scratchpad=include_units_scratchpad,
            include_prediction_check=include_prediction_check,
        )
        for rec in (*train_examples, *val_examples):
            verify_coldstart_v2_example(rec)
    else:
        train_examples, val_examples = build_coldstart_examples(seed=seed)
        for rec in (*train_examples, *val_examples):
            verify_coldstart_example(rec)
    print(
        f"[COLDSTART {dataset_version}] Verified {len(train_examples)} train + {len(val_examples)} held-out val "
        f"strictly pre-1913 examples (0 leaks, 0 structural priming; units={include_units_scratchpad}, "
        f"pred_check={include_prediction_check})."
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
    eos_id_check = getattr(tokenizer, "eos_token_id", None)
    if eos_id_check is not None:
        eos_supervised_frac = float(
            np.mean([1.0 if int(it["labels"][-1]) == int(eos_id_check) else 0.0 for it in train_encoded])
        )
        assert eos_supervised_frac == 1.0, (
            f"Trailing EOS token not supervised on all SFT examples (frac={eos_supervised_frac:.2f})"
        )
        print(
            f"[COLDSTART EOS] Verified 100% trailing <eos> supervision "
            f"(eos_id={eos_id_check}, pad_id={pad_id}, max_seq={max(len(it['input_ids']) for it in train_encoded)})"
        )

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
        inputs.pop("token_type_ids", None)
        prompt_len = inputs["input_ids"].shape[1]
        gen_kwargs = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "max_new_tokens": 112 if include_prediction_check else 96,
            "do_sample": False,
            "pad_token_id": pad_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        with torch.no_grad():
            try:
                gen_ids = model.generate(
                    **gen_kwargs,
                    stop_strings=list(STOP_STRINGS),
                    tokenizer=tokenizer,
                )
            except TypeError:
                gen_ids = model.generate(**gen_kwargs)
        for row in gen_ids:
            decoded = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
            cleaned = truncate_at_stop(decoded, STOP_STRINGS)
            val_completions.append(f"CURRENT_ASSUMPTION:{cleaned}")

    val_gen_metrics = evaluate_val_completions(
        val_examples, val_completions, strict_v3=(dataset_version == "v2")
    )
    pc_summary = ""
    if val_gen_metrics["overall"].get("pc_present_rate") is not None:
        pc_summary = (
            f", pc_present={val_gen_metrics['overall']['pc_present_rate']:.2f}, "
            f"pc_gt={val_gen_metrics['overall']['pc_gt_consistent_rate']:.2f}"
        )
    print(
        f"[COLDSTART VAL GEN] unseen pre-1913 syntax_rate={val_gen_metrics['overall']['syntax_rate']:.2f} "
        f"(std={val_gen_metrics['standard']['syntax_rate']:.2f}, "
        f"swap={val_gen_metrics['symbol_swap']['syntax_rate']:.2f}), "
        f"dim_ok_rate={val_gen_metrics['overall']['dim_ok_rate']:.2f}, "
        f"div_rate={val_gen_metrics['overall']['div_rate']:.2f}{pc_summary}"
    )

    # Save LoRA adapter locally and verify non-empty weights + BF16 merge delta magnitude.
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(adapter_dir))
    local_weights = _assert_adapter_weights_present(adapter_dir)
    delta_stats = compute_adapter_delta_stats(adapter_dir)
    if delta_stats.get("available"):
        print(
            f"[COLDSTART DELTA] median|dW|={delta_stats['median_abs_dw']:.2e} | "
            f"p90={delta_stats['p90_abs_dw']:.2e} | max={delta_stats['max_abs_dw']:.2e} | "
            f"bf16_sim_zeroed={delta_stats['bf16_sim_zeroed_frac']*100:.1f}% | "
            f"bf16_sim_cos={delta_stats['bf16_sim_cos_sim']:.4f}"
        )

    metrics = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "dataset_version": dataset_version,
        "include_units_scratchpad": bool(include_units_scratchpad),
        "include_prediction_check": bool(include_prediction_check),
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
        "adapter_delta_stats": delta_stats,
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
    parser.add_argument("--dataset-version", choices=VALID_COLDSTART_VERSIONS, default="v1")
    parser.add_argument("--include-units-scratchpad", action="store_true")
    parser.add_argument("--include-prediction-check", action="store_true")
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
        dataset_version=args.dataset_version,
        include_units_scratchpad=args.include_units_scratchpad,
        include_prediction_check=args.include_prediction_check,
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
