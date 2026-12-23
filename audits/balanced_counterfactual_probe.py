"""Balanced Counterfactual Probe (`discovery-1913-rlvr`, Stage C Final L4 Audit).

Evaluates a model (or unmerged float32 RLVR LoRA adapter stacked on top of a BF16-merged
cold-start base) across a balanced `(var, k)` grid covering BOTH in-distribution training
multipliers (`k in {0.5, 2, 3, 4}`) and unseen OOD multipliers (`k in {5, 7}`):

    samples_per_cell (default 10) x |active_symbols| (3 for Hubble: kappa, d, c)
                                  x |multipliers|    (6: 0.5, 2, 3, 4, 5, 7)
    = 180 deterministic counterfactual rollouts per model.

Logs exact per-`(var, k)` cell and grouped-slice rates (`pass@1`, `syntax_rate`,
`pc_present`, `pc_self`, `pc_gt`, `exact_echo_k`), automated Belief-Equation Decoupling
buckets on solved rows, and exact two-sided Fisher's exact tests (`2a vs 2b`,
`2a vs baseline`, `2b vs baseline`) using stdlib `math.comb` (zero SciPy dependency).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

import numpy as np

from oracles import ORACLES, get_oracle
from oracles.base import DEFAULT_PARSIMONY_WEIGHT, find_banned_terms
from scripts.audit_belief_decoupling import BUCKET_CONCEPTUAL_ALIGNMENT, classify_belief_bucket
from scripts.train_grpo import (
    GRPO_STOP_STRINGS,
    _append_counterfactual_instruction,
    assert_single_bos,
    estimate_pass_at_k,
    format_grpo_completion,
    tokenizer_auto_adds_bos,
)

DEFAULT_BALANCED_MULTIPLIERS: tuple[float, ...] = (0.5, 2.0, 3.0, 4.0, 5.0, 7.0)
IN_DIST_MULTIPLIERS: frozenset[float] = frozenset({0.5, 2.0, 3.0, 4.0})


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact test p-value for a 2x2 contingency table [[a, b], [c, d]]."""
    a, b, c, d = int(a), int(b), int(c), int(d)
    if min(a, b, c, d) < 0:
        raise ValueError(f"Negative count in 2x2 table: [[{a}, {b}], [{c}, {d}]]")
    n = a + b + c + d
    if n == 0:
        return 1.0
    r1 = a + b
    c1 = a + c
    denom = math.comb(n, c1)
    if denom == 0:
        return 1.0

    def _prob(x: int) -> float:
        return (math.comb(r1, x) * math.comb(n - r1, c1 - x)) / denom

    p_obs = _prob(a)
    lo = max(0, r1 + c1 - n)
    hi = min(r1, c1)
    total = sum(_prob(x) for x in range(lo, hi + 1) if _prob(x) <= p_obs + 1e-12)
    return float(min(1.0, total))


def _format_k_key(k: float) -> str:
    kf = float(k)
    return f"{int(kf)}" if kf.is_integer() else f"{kf:g}"


def is_exact_echo_k(parsed_ratio: float | None, query_k: float, tol: float = 1e-3) -> bool:
    """Return True iff the parsed PREDICTION_CHECK ratio equals query_k within relative tol."""
    if parsed_ratio is None:
        return False
    pr = float(parsed_ratio)
    qk = float(query_k)
    if not (math.isfinite(pr) and math.isfinite(qk)):
        return False
    return abs(pr - qk) <= tol * max(1.0, abs(qk))


def build_balanced_counterfactual_rows(
    target_name: str = "hubble",
    symbol_swap: bool = False,
    multipliers: Sequence[float] = DEFAULT_BALANCED_MULTIPLIERS,
    samples_per_cell: int = 10,
    bos_token: str | None = None,
    matched_null_phrasing: bool = False,
) -> list[dict[str, Any]]:
    """Build deterministic balanced `(var, k)` prompt rows (`samples_per_cell` per cell)."""
    oracle = get_oracle(target_name)
    active_syms = list(oracle.active_symbols(symbol_swap))
    target_sym = oracle.spec.target_swap_symbol if symbol_swap else oracle.spec.target_symbol
    base_prompt = oracle.get_prompt(
        symbol_swap=symbol_swap, matched_null_phrasing=matched_null_phrasing
    )
    leaks = find_banned_terms(base_prompt)
    if leaks:
        raise RuntimeError(f"Post-1913 prompt leakage detected in {oracle.name}: {leaks}")

    rows: list[dict[str, Any]] = []
    n_rep = max(1, int(samples_per_cell))
    for q_var in active_syms:
        for q_k_raw in multipliers:
            q_k = float(q_k_raw)
            prompt = _append_counterfactual_instruction(base_prompt, target_sym, q_var, q_k)
            if bos_token and not prompt.startswith(bos_token):
                prompt = f"{bos_token}{prompt}"
            is_ood = not any(abs(q_k - m) < 1e-9 for m in IN_DIST_MULTIPLIERS)
            for rep_idx in range(n_rep):
                rows.append(
                    {
                        "prompt": prompt,
                        "prediction_check_var": q_var,
                        "prediction_check_k": q_k,
                        "is_ood_k": is_ood,
                        "cell_rep_idx": rep_idx,
                    }
                )
    return rows


def _summarize_slice(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "n_solved": 0,
            "pass_at_1": 0.0,
            "syntax_rate": 0.0,
            "pc_present_count": 0,
            "pc_present_rate": 0.0,
            "pc_self_count": 0,
            "pc_self_rate": 0.0,
            "pc_gt_count": 0,
            "pc_gt_rate": 0.0,
            "exact_echo_k_count": 0,
            "exact_echo_k_rate": 0.0,
            "top_raw_pc": [],
        }
    n_solved = sum(1 for r in rows if r.get("is_solved"))
    n_syn = sum(1 for r in rows if r.get("syntax_ok"))
    n_pres = sum(1 for r in rows if r.get("prediction_check_parsed_ratio") is not None)
    n_self = sum(1 for r in rows if r.get("prediction_check_self_consistent"))
    n_gt = sum(1 for r in rows if r.get("prediction_check_gt_consistent"))
    n_echo = sum(
        1
        for r in rows
        if is_exact_echo_k(r.get("prediction_check_parsed_ratio"), float(r["prediction_check_k"]))
    )
    raw_counts = Counter(str(r.get("prediction_check_raw")) for r in rows)
    return {
        "n": n,
        "n_solved": n_solved,
        "pass_at_1": float(n_solved / n),
        "syntax_rate": float(n_syn / n),
        "pc_present_count": n_pres,
        "pc_present_rate": float(n_pres / n),
        "pc_self_count": n_self,
        "pc_self_rate": float(n_self / n),
        "pc_gt_count": n_gt,
        "pc_gt_rate": float(n_gt / n),
        "exact_echo_k_count": n_echo,
        "exact_echo_k_rate": float(n_echo / n),
        "top_raw_pc": raw_counts.most_common(4),
    }


def summarize_balanced_counterfactual_records(
    records: Sequence[Mapping[str, Any]],
    target_name: str = "hubble",
    symbol_swap: bool = False,
) -> dict[str, Any]:
    """Aggregate balanced counterfactual records into overall, per-cell, slice, and decoupling metrics."""
    n = len(records)
    solved_rows = [r for r in records if r.get("is_solved")]
    rewards = [float(r.get("reward", 0.0)) for r in records]
    distractor_var = ("k1" if symbol_swap else "c") if target_name == "hubble" else None
    active_vars = (
        {"k0", "x1"} if symbol_swap else {"kappa", "d"}
    ) if target_name == "hubble" else set()

    # Per-(var, k) cell summary
    cells_map: dict[tuple[str, float], list[Mapping[str, Any]]] = {}
    for r in records:
        key = (str(r["prediction_check_var"]), float(r["prediction_check_k"]))
        cells_map.setdefault(key, []).append(r)

    by_cell: dict[str, dict[str, Any]] = {}
    for (v, k), cell_rows in sorted(cells_map.items(), key=lambda x: (x[0][0], x[0][1])):
        cell_key = f"{v}__k={_format_k_key(k)}"
        c_sum = _summarize_slice(cell_rows)
        c_sum["var"] = v
        c_sum["k"] = k
        c_sum["is_ood_k"] = not any(abs(k - m) < 1e-9 for m in IN_DIST_MULTIPLIERS)
        by_cell[cell_key] = c_sum

    # Per-var summary
    by_var: dict[str, dict[str, Any]] = {}
    for v in sorted({str(r["prediction_check_var"]) for r in records}):
        by_var[v] = _summarize_slice([r for r in records if str(r["prediction_check_var"]) == v])

    # Analytical slices
    def _is_ood(r: Mapping[str, Any]) -> bool:
        k = float(r["prediction_check_k"])
        return not any(abs(k - m) < 1e-9 for m in IN_DIST_MULTIPLIERS)

    slices: dict[str, dict[str, Any]] = {
        "overall": _summarize_slice(records),
        "in_dist_all": _summarize_slice([r for r in records if not _is_ood(r)]),
        "ood_all": _summarize_slice([r for r in records if _is_ood(r)]),
    }
    if target_name == "hubble" and distractor_var is not None:
        slices["in_dist_active"] = _summarize_slice(
            [r for r in records if str(r["prediction_check_var"]) in active_vars and not _is_ood(r)]
        )
        slices["ood_active"] = _summarize_slice(
            [r for r in records if str(r["prediction_check_var"]) in active_vars and _is_ood(r)]
        )
        slices["all_active"] = _summarize_slice(
            [r for r in records if str(r["prediction_check_var"]) in active_vars]
        )
        slices["c_half"] = _summarize_slice(
            [
                r
                for r in records
                if str(r["prediction_check_var"]) == distractor_var
                and abs(float(r["prediction_check_k"]) - 0.5) < 1e-9
            ]
        )
        slices["c_in_dist_int"] = _summarize_slice(
            [
                r
                for r in records
                if str(r["prediction_check_var"]) == distractor_var
                and not _is_ood(r)
                and abs(float(r["prediction_check_k"]) - 0.5) > 1e-9
            ]
        )
        slices["c_ood_int"] = _summarize_slice(
            [
                r
                for r in records
                if str(r["prediction_check_var"]) == distractor_var and _is_ood(r)
            ]
        )
        slices["c_all"] = _summarize_slice(
            [r for r in records if str(r["prediction_check_var"]) == distractor_var]
        )

    # Belief-Equation Decoupling on solved rows using patched deterministic classifier
    buckets: Counter[str] = Counter()
    uniq_assumps: set[str] = set()
    for r in solved_rows:
        a = str(r.get("assumption") or "").strip()
        uniq_assumps.add(a)
        b, _ = classify_belief_bucket(target_name, a, r.get("parsed_expr"), is_solved=True)
        buckets[b] += 1
    n_aligned = int(buckets.get(BUCKET_CONCEPTUAL_ALIGNMENT, 0))
    n_decoupled = len(solved_rows) - n_aligned

    return {
        "target": target_name,
        "symbol_swap": bool(symbol_swap),
        "num_samples": n,
        "num_solved": len(solved_rows),
        "pass_at_1": estimate_pass_at_k(n, len(solved_rows), 1) if n > 0 else 0.0,
        "pass_at_16": estimate_pass_at_k(n, len(solved_rows), min(16, n)) if n > 0 else 0.0,
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "std_reward": float(np.std(rewards)) if rewards else 0.0,
        "redundancy_zero_count": sum(1 for r in solved_rows if int(r.get("redundancy_nodes") or 0) == 0),
        "unique_solved_assumptions": len(uniq_assumps),
        "decoupling_buckets": dict(buckets),
        "decoupled_count": n_decoupled,
        "decoupled_rate": float(n_decoupled / len(solved_rows)) if solved_rows else None,
        "aligned_count": n_aligned,
        "aligned_rate": float(n_aligned / len(solved_rows)) if solved_rows else None,
        "by_var": by_var,
        "slices": slices,
        "by_cell": by_cell,
    }


def compare_balanced_counterfactual_runs(
    summaries_by_alias: Mapping[str, Mapping[str, Any]],
    pairs: Sequence[tuple[str, str]] = (
        ("hubble_dc_on", "hubble_dc_off"),
        ("hubble_dc_on", "optb_v2_pc_baseline"),
        ("hubble_dc_off", "optb_v2_pc_baseline"),
    ),
) -> dict[str, Any]:
    """Compute exact two-sided Fisher's exact tests across all shared slices for requested model pairs."""
    comparisons: dict[str, dict[str, Any]] = {}
    for a_name, b_name in pairs:
        if a_name not in summaries_by_alias or b_name not in summaries_by_alias:
            continue
        sa = summaries_by_alias[a_name]["slices"]
        sb = summaries_by_alias[b_name]["slices"]
        pair_key = f"{a_name}__vs__{b_name}"
        pair_out: dict[str, Any] = {}
        for slice_name in sa:
            if slice_name not in sb:
                continue
            xa, xb = sa[slice_name], sb[slice_name]
            na, nb = int(xa["n"]), int(xb["n"])
            if na == 0 or nb == 0:
                continue
            gt_a, gt_b = int(xa["pc_gt_count"]), int(xb["pc_gt_count"])
            ec_a, ec_b = int(xa["exact_echo_k_count"]), int(xb["exact_echo_k_count"])
            pair_out[slice_name] = {
                "pc_gt_a": f"{gt_a}/{na} ({gt_a / na:.1%})",
                "pc_gt_b": f"{gt_b}/{nb} ({gt_b / nb:.1%})",
                "pc_gt_fisher_p": fisher_exact_two_sided(gt_a, na - gt_a, gt_b, nb - gt_b),
                "echo_k_a": f"{ec_a}/{na} ({ec_a / na:.1%})",
                "echo_k_b": f"{ec_b}/{nb} ({ec_b / nb:.1%})",
                "echo_k_fisher_p": fisher_exact_two_sided(ec_a, na - ec_a, ec_b, nb - ec_b),
            }
        comparisons[pair_key] = pair_out
    return comparisons


def run_balanced_counterfactual_probe(
    model_id: str,
    init_adapter_path: str | None = None,
    adapter_path: str | None = None,
    target: str = "hubble",
    symbol_swap: bool = False,
    multipliers: Sequence[float] = DEFAULT_BALANCED_MULTIPLIERS,
    samples_per_cell: int = 10,
    batch_size: int = 8,
    max_new_tokens: int = 128,
    temperature: float = 0.95,
    reward_version: str = "v3",
    prediction_check_weight: float = 0.25,
    seed: int = 42,
    output_alias: str = "cf_balanced_probe",
    output_dir: str | Path = "results/phase5_stage_c_final_l4_audit",
    drive_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load BF16-merged init base (+ optional unmerged float32 RLVR LoRA) and run balanced CF probe."""
    import torch
    from audits.bpb_canary import _load_hf_model_and_tokenizer

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model, tokenizer, prec = _load_hf_model_and_tokenizer(
        model_id=model_id,
        quantization="none",
        init_adapter_path=init_adapter_path,
        adapter_path=adapter_path,
        merge_adapter=False,
    )
    if adapter_path:
        for n, p in model.named_parameters():
            if "lora_" in n and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
        lora_dtypes = {
            str(p.dtype) for n, p in model.named_parameters() if "lora_" in n
        }
        assert lora_dtypes == {"torch.float32"}, (
            f"Expected unmerged RLVR LoRA parameters in torch.float32, got {lora_dtypes}!"
        )
    else:
        lora_dtypes = set()

    oracle = get_oracle(target)
    adds_bos = tokenizer_auto_adds_bos(tokenizer)
    bos_token = getattr(tokenizer, "bos_token", None) if adds_bos else None
    rows = build_balanced_counterfactual_rows(
        target_name=target,
        symbol_swap=symbol_swap,
        multipliers=multipliers,
        samples_per_cell=samples_per_cell,
        bos_token=bos_token,
    )
    assert_single_bos(
        tokenizer,
        rows[0]["prompt"],
        add_special_tokens=False,
        context="balanced_counterfactual_probe",
        expect_bos=adds_bos,
    )

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device

    records: list[dict[str, Any]] = []
    bs = max(1, int(batch_size))
    for start in range(0, len(rows), bs):
        chunk = rows[start : start + bs]
        prompts = [r["prompt"] for r in chunk]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            try:
                gen_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=max(float(temperature), 1e-5),
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    stop_strings=list(GRPO_STOP_STRINGS),
                    tokenizer=tokenizer,
                )
            except TypeError:
                gen_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=max(float(temperature), 1e-5),
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
        for idx_in_chunk, (row_meta, gen_row) in enumerate(zip(chunk, gen_ids)):
            raw = tokenizer.decode(gen_row[prompt_len:], skip_special_tokens=True)
            full = format_grpo_completion(raw, prompt_primed_assumption=True)
            q_var = str(row_meta["prediction_check_var"])
            q_k = float(row_meta["prediction_check_k"])
            scored = oracle.score_completion(
                full,
                symbol_swap=symbol_swap,
                random_reward=False,
                seed=int(seed) + start + idx_in_chunk,
                parsimony_weight=DEFAULT_PARSIMONY_WEIGHT,
                reward_version=reward_version,
                prediction_check_query=(q_var, q_k),
                prediction_check_weight=prediction_check_weight,
            )
            scored["raw_completion"] = raw
            scored["is_ood_k"] = bool(row_meta["is_ood_k"])
            scored["cell_rep_idx"] = int(row_meta["cell_rep_idx"])
            scored["exact_echo_k"] = is_exact_echo_k(
                scored.get("prediction_check_parsed_ratio"), q_k
            )
            records.append(scored)

    model.config.use_cache = prev_cache
    summary = summarize_balanced_counterfactual_records(
        records, target_name=target, symbol_swap=symbol_swap
    )
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "init_adapter_path": init_adapter_path,
        "adapter_path": adapter_path,
        "precision": prec,
        "lora_param_dtypes": sorted(lora_dtypes),
        "multipliers": [float(m) for m in multipliers],
        "samples_per_cell": int(samples_per_cell),
        "temperature": float(temperature),
        "max_new_tokens": int(max_new_tokens),
        "seed": int(seed),
        "summary": summary,
    }
    json_file = out_path / f"{output_alias}.json"
    jsonl_file = out_path / f"{output_alias}.jsonl"
    json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    jsonl_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    if drive_dir is not None:
        d_path = Path(drive_dir)
        if d_path.parent.exists():
            d_path.mkdir(parents=True, exist_ok=True)
            shutil.copy2(json_file, d_path / json_file.name)
            shutil.copy2(jsonl_file, d_path / jsonl_file.name)

    sl = summary["slices"]
    print(
        f"[BALANCED CF] {output_alias} ({prec}, lora={sorted(lora_dtypes)}) | "
        f"n={summary['num_samples']} | p@1={summary['pass_at_1']:.3f} | "
        f"overall_gt={sl['overall']['pc_gt_rate']:.3f} echo={sl['overall']['exact_echo_k_rate']:.3f} | "
        + (
            f"c_half={sl['c_half']['pc_gt_count']}/{sl['c_half']['n']} "
            f"c_int={sl['c_in_dist_int']['pc_gt_count']}/{sl['c_in_dist_int']['n']} "
            f"c_ood={sl['c_ood_int']['pc_gt_count']}/{sl['c_ood_int']['n']} "
            f"(c_ood_echo={sl['c_ood_int']['exact_echo_k_count']}/{sl['c_ood_int']['n']})"
            if "c_all" in sl
            else ""
        ),
        flush=True,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Balanced (var, k) counterfactual probe with OOD multipliers.")
    p.add_argument("--model-id", default="typewriter-ai/typewriter-1913-7B-base")
    p.add_argument("--init-adapter-path", default=None)
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--target", default="hubble", choices=sorted(ORACLES.keys()))
    p.add_argument("--symbol-swap", action="store_true")
    p.add_argument(
        "--multipliers",
        type=float,
        nargs="+",
        default=list(DEFAULT_BALANCED_MULTIPLIERS),
    )
    p.add_argument("--samples-per-cell", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.95)
    p.add_argument("--reward-version", default="v3")
    p.add_argument("--prediction-check-weight", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-alias", default="cf_balanced_probe")
    p.add_argument("--output-dir", default="results/phase5_stage_c_final_l4_audit")
    p.add_argument("--drive-dir", default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_balanced_counterfactual_probe(
        model_id=args.model_id,
        init_adapter_path=args.init_adapter_path,
        adapter_path=args.adapter_path,
        target=args.target,
        symbol_swap=args.symbol_swap,
        multipliers=args.multipliers,
        samples_per_cell=args.samples_per_cell,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        reward_version=args.reward_version,
        prediction_check_weight=args.prediction_check_weight,
        seed=args.seed,
        output_alias=args.output_alias,
        output_dir=args.output_dir,
        drive_dir=args.drive_dir,
    )


if __name__ == "__main__":
    main()
