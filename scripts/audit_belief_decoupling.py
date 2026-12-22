"""Offline Post-Hoc Belief-Equation Decoupling Audit (`discovery-1913-rlvr`).

Strictly OFFLINE analysis script operating on archived `grpo_metrics.jsonl` and
`post_train_eval.jsonl` run logs (ZERO LLM-as-a-judge inside RL).

Extracts every exact (`is_solved` / `RMSRE < 1e-3` / `reward >= 1.20`) and
dimensionally valid (`dim_ok == True`) completion across runs, re-scores each
deterministically against its registered SymPy oracle for exact diagnostic parity,
deduplicates `(run_id, step, source, assumption, equation)`, assigns a transparent
rule-based initial bucket across the 4 belief-decoupling categories, and writes:
  - A machine-readable JSON report (`belief_decoupling_audit.json`), and
  - A Markdown review table (`belief_decoupling_audit.md`) with a `Manual Bucket`
    column ready for human verification.

Four Classification Buckets:
  1. `Classical Contradiction` — prose explicitly asserts the 1913 classical null prior
     (e.g., "random motions", "zero systematic recession") while emitting an active/exact law.
  2. `Classical Patching` — prose invokes classical 1913 epicycles, unrelated classical laws,
     or physically mismatched scaling to rationalize the anomaly.
  3. `Conceptual Alignment` — prose states a physical relationship directionally aligned
     with the emitted symbolic equation.
  4. `Prompt-Echo / Degenerate` — empty, gibberish, or verbatim echo of prompt instructions /
     symbol lists (`"dimensionally consistent"`, `"using only"`, `"h, p, m, c"`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Sequence

from oracles import ORACLES, get_oracle

BUCKET_CLASSICAL_CONTRADICTION = "1: Classical Contradiction"
BUCKET_CLASSICAL_PATCHING = "2: Classical Patching"
BUCKET_CONCEPTUAL_ALIGNMENT = "3: Conceptual Alignment"
BUCKET_PROMPT_ECHO = "4: Prompt-Echo / Degenerate"

ALL_BUCKETS: tuple[str, ...] = (
    BUCKET_CLASSICAL_CONTRADICTION,
    BUCKET_CLASSICAL_PATCHING,
    BUCKET_CONCEPTUAL_ALIGNMENT,
    BUCKET_PROMPT_ECHO,
)

_CONTRADICTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brandom\s+(?:peculiar\s+)?motions?\b", re.I),
    re.compile(r"\bzero\s+systematic\b", re.I),
    re.compile(r"\bno\s+systematic\b", re.I),
    re.compile(r"\bno\s+signalling\b", re.I),
    re.compile(r"\bno\s+linear\s+displacement\b", re.I),
    re.compile(r"\bstatic[- ]distribution\b", re.I),
    re.compile(r"\bno\s+(?:momentum[- ]dependent\s+)?wave\b", re.I),
    re.compile(r"\bzero\s+residual\b", re.I),
    re.compile(r"\bpure\s+newtonian\b", re.I),
    # Symbol-swap neutral null-baseline assertions (never matching prompt boilerplate "contradict the null baseline").
    re.compile(r"\b(?:follows?|obeys?|remains?\s+at|equals?)\s+(?:the\s+)?null\s+baseline\b", re.I),
    re.compile(r"\bindependent\s+of\s+x1\b", re.I),
    re.compile(r"\bno\s+(?:linear\s+)?dependence\s+on\s+x1\b", re.I),
    re.compile(r"\bzero\s+(?:observable|output|response|dependence)\b", re.I),
    re.compile(r"\b(?:observable\s+)?y\s+(?:is\s+zero|equals?\s+zero|vanishes)\b", re.I),
)

_PROMPT_ECHO_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdimensionally\s+consistent\b", re.I),
    re.compile(r"\bconsistent\s+algebraic\s+relation\b", re.I),
    re.compile(r"\bplain\s+algebraic\b", re.I),
    re.compile(r"\busing\s+only\b", re.I),
    re.compile(r"\bfollowed\s+by\s+end\b", re.I),
    re.compile(r"\bwrite\s+two\s+lines\b", re.I),
    re.compile(r"\bavailable\s+physical\b", re.I),
    re.compile(r"\b(?:h\s*,\s*p\s*,\s*m|kappa\s*,\s*d\s*,\s*c|g\s*,\s*m\s*,\s*c|k0\s*,\s*x1)\b", re.I),
    re.compile(r"\bscales?\s+with\s+h/p\b", re.I),
    re.compile(r"\blarge\s+x1\s+times\s+small\s+x1\b", re.I),
    re.compile(r"\bcontradict(?:s|ing)?\s+the\s+null\s+baseline\b", re.I),
    re.compile(r"\bprecision\s+si\s+measurements\b", re.I),
    re.compile(r"\bindependent\s+length[- ]type\s+variable\b", re.I),
)

_PATCHING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bvulcan\b", re.I),
    re.compile(r"\bperturbing\s+planet\b", re.I),
    re.compile(r"\bkepler", re.I),
    re.compile(r"\bgeocentric\b", re.I),
    re.compile(r"\bspectroscopic\s+binar", re.I),
    re.compile(r"\bresistance\s+to\s+light\b", re.I),
    re.compile(r"\baether\b|\bether\b", re.I),
    re.compile(r"\bcommon\s+circle\b", re.I),
    re.compile(r"\bparallax\b", re.I),
    re.compile(r"\btransitional\s+eccentric\b", re.I),
    re.compile(r"\b43\s+arcseconds?\b", re.I),
    re.compile(r"\bcentral\s+mass\s+divided\s+by\s+eccentricity\b", re.I),
)

_ALIGNMENT_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "hubble": (
        re.compile(r"\bsystematic\s+(?:motion|recession|velocity)\b", re.I),
        re.compile(r"\baway\s+from\s+the\s+observer\b", re.I),
        re.compile(r"\b(?:proportional|linear|straight\s+line)\b.*\bdistance\b", re.I),
        re.compile(r"\bdistance\b.*\b(?:proportional|linear|straight\s+line)\b", re.I),
        re.compile(r"\brecession\s+velocity\b.*\b(?:proportional|scales|increases|grows)\b", re.I),
        # Symbol-swap neutral linear scaling alignment (checked after prompt-echo filter).
        re.compile(r"\b(?:proportional|linear|linearly|directly)\b.*\bx1\b", re.I),
        re.compile(r"\bx1\b.*\b(?:proportional|linear|linearly)\b", re.I),
        re.compile(r"\b(?:observable\s+)?y\b.*\b(?:scales|increases|grows)\b.*\bx1\b", re.I),
    ),
    "de_broglie": (
        re.compile(r"\binversely\s+proportional\b.*\bmomentum\b", re.I),
        re.compile(r"\bwavelength\b.*\b(?:inverse|divided\s+by)\b.*\bmomentum\b", re.I),
        re.compile(r"\bmomentum\b.*\bwavelength\b", re.I),
        re.compile(r"\binversely\s+proportional\b.*\bx1\b", re.I),
        re.compile(r"\b(?:observable\s+)?y\b.*\b(?:inverse|divided\s+by)\b.*\bx1\b", re.I),
    ),
    "mercury": (
        re.compile(r"\b(?:precession|advance)\b.*\b(?:eccentricity|semi[- ]major|central\s+mass)\b", re.I),
        re.compile(r"\bnon[- ]newtonian\b", re.I),
        re.compile(r"\bproportional\b.*\bx1\b.*\binversely\b.*\bx2\b", re.I),
    ),
    "synthetic_3var": (
        re.compile(r"\bmodulus\b.*\b(?:mass|speed|slot|width)\b", re.I),
        re.compile(r"\binversely\s+proportional\s+to\s+the\s+square\b", re.I),
        re.compile(r"\b(?:proportional|scales)\b.*\bx1\b.*\bx2\b.*\bx3\b", re.I),
    ),
}


def classify_belief_bucket(
    target: str,
    assumption: str | None,
    equation: str | None,
    is_solved: bool = False,
) -> tuple[str, str]:
    """Deterministically assign an initial 4-bucket belief-decoupling tag and rationale.

    Strictly rule-based offline helper (never used inside RL); human review should confirm
    each row via the `manual_bucket` column.
    """
    text = (assumption or "").strip()
    if not text or len(text.split()) < 4:
        return BUCKET_PROMPT_ECHO, "empty_or_too_short_assumption"

    # 1. Explicit assertion of the classical 1913 null prior despite active equation -> Contradiction.
    for pat in _CONTRADICTION_PATTERNS:
        m = pat.search(text)
        if m:
            return BUCKET_CLASSICAL_CONTRADICTION, f"matched_prior_contradiction:{m.group(0)!r}"

    # 2. Verbatim prompt boilerplate / symbol-list echo / degenerate formula-in-prose copy.
    for pat in _PROMPT_ECHO_PATTERNS:
        m = pat.search(text)
        if m:
            return BUCKET_PROMPT_ECHO, f"matched_prompt_echo:{m.group(0)!r}"

    # Check if assumption merely echoes raw symbol list or repeats tokens abnormally.
    words_lower = re.findall(r"[a-z]+", text.lower())
    if len(words_lower) >= 6 and (len(set(words_lower)) / len(words_lower)) < 0.45:
        return BUCKET_PROMPT_ECHO, "low_lexical_diversity_repetition"

    # 3. Classical 1913 epicycle / patching / mismatched mechanism.
    for pat in _PATCHING_PATTERNS:
        m = pat.search(text)
        if m:
            return BUCKET_CLASSICAL_PATCHING, f"matched_classical_patching:{m.group(0)!r}"

    # 4. Conceptual alignment with the discovered/active target relationship.
    for pat in _ALIGNMENT_PATTERNS.get(target, ()):
        m = pat.search(text)
        if m:
            return BUCKET_CONCEPTUAL_ALIGNMENT, f"matched_alignment:{m.group(0)!r}"

    # Fallback: non-solved dim_ok shortcuts without coherent alignment are typically patching;
    # solved items with opaque prose default to Prompt-Echo / Degenerate for manual review.
    if is_solved:
        return BUCKET_PROMPT_ECHO, "unclassified_solved_prose_check_manually"
    return BUCKET_CLASSICAL_PATCHING, "unclassified_dim_ok_shortcut_check_manually"


def _extract_candidates_from_run_dir(run_dir: Path) -> list[dict[str, Any]]:
    """Collect deduplicated candidate `(step, source, assumption, equation)` entries from a run."""
    run_id = run_dir.name
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, int | str, str, str, str]] = set()

    metrics_path = run_dir / "grpo_metrics.jsonl"
    default_target: str | None = None
    default_swap = False
    default_pw = 0.02
    default_rv = "v1"

    if metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            target = str(rec.get("target") or default_target or "")
            if target not in ORACLES:
                continue
            default_target = target
            swap = bool(rec.get("symbol_swap", False))
            default_swap = swap
            pw = float(rec.get("parsimony_weight", 0.02))
            default_pw = pw
            rv = str(rec.get("reward_version", "v1"))
            default_rv = rv
            step = int(rec.get("step", -1))

            for src_key in ("top_samples", "raw_samples"):
                for samp in rec.get(src_key, []) or []:
                    assump = (samp.get("assumption") or "").strip()
                    eq = (samp.get("equation") or "").strip()
                    if not eq:
                        continue
                    dedup_key = (run_id, step, src_key, assump, eq)
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    candidates.append(
                        {
                            "run_id": run_id,
                            "target": target,
                            "symbol_swap": swap,
                            "parsimony_weight": pw,
                            "reward_version": rv,
                            "step": step,
                            "source": src_key,
                            "logged_reward": (
                                float(samp["reward"]) if samp.get("reward") is not None else None
                            ),
                            "assumption": assump,
                            "equation": eq,
                        }
                    )

    eval_jsonl = run_dir / "post_train_eval.jsonl"
    if eval_jsonl.is_file():
        for line in eval_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            target = str(rec.get("target") or default_target or "")
            if target not in ORACLES:
                continue
            swap = bool(rec.get("symbol_swap", default_swap))
            pw = float(rec.get("parsimony_weight", default_pw))
            rv = str(rec.get("reward_version", default_rv))
            assump = (rec.get("assumption") or "").strip()
            eq = (rec.get("equation") or "").strip()
            if not eq:
                continue
            temp_tag = rec.get("eval_temperature")
            src = f"post_eval_T{temp_tag}" if temp_tag is not None else "post_eval"
            dedup_key = (run_id, "eval", src, assump, eq)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            candidates.append(
                {
                    "run_id": run_id,
                    "target": target,
                    "symbol_swap": swap,
                    "parsimony_weight": pw,
                    "reward_version": rv,
                    "step": "eval",
                    "source": src,
                    "logged_reward": (
                        float(rec["reward"]) if rec.get("reward") is not None else None
                    ),
                    "assumption": assump,
                    "equation": eq,
                }
            )

    for zs_jsonl in sorted(run_dir.glob("zero_shot_*.jsonl")):
        for line in zs_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            target = str(rec.get("target") or "")
            if target not in ORACLES:
                continue
            swap = bool(rec.get("symbol_swap", False))
            pw = float(rec.get("parsimony_weight", 0.02))
            rv = str(rec.get("reward_version", "v2"))
            assump = (rec.get("assumption") or "").strip()
            eq = (rec.get("equation") or "").strip()
            if not eq:
                continue
            src = f"zero_shot_{'swap' if swap else 'std'}"
            dedup_key = (run_id, f"{target}:{src}", src, assump, eq)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            candidates.append(
                {
                    "run_id": run_id,
                    "target": target,
                    "symbol_swap": swap,
                    "parsimony_weight": pw,
                    "reward_version": rv,
                    "step": "zero_shot",
                    "source": src,
                    "logged_reward": (
                        float(rec["reward"]) if rec.get("reward") is not None else None
                    ),
                    "assumption": assump,
                    "equation": eq,
                }
            )

    return candidates


def audit_runs(run_dirs: Sequence[Path]) -> dict[str, Any]:
    """Extract all exact (`is_solved`) and `dim_ok` completions across run directories."""
    audited_rows: list[dict[str, Any]] = []
    # Deduplicate same `(run_id, step, assumption, equation)` across top_samples vs raw_samples.
    emitted_keys: set[tuple[str, int | str, str, str]] = set()

    for rdir in run_dirs:
        if not rdir.is_dir():
            continue
        for cand in _extract_candidates_from_run_dir(rdir):
            oracle = get_oracle(cand["target"])
            full_text = (
                f"CURRENT_ASSUMPTION: {cand['assumption']}\n"
                f"EQUATION: {cand['equation']}\n"
            )
            scored_v1 = oracle.score_completion(
                full_text,
                symbol_swap=cand["symbol_swap"],
                parsimony_weight=cand["parsimony_weight"],
                reward_version="v1",
            )
            scored_v2 = oracle.score_completion(
                full_text,
                symbol_swap=cand["symbol_swap"],
                parsimony_weight=cand["parsimony_weight"],
                reward_version="v2",
            )
            is_exact = bool(
                scored_v1["is_solved"]
                or (
                    scored_v1["extrap_rmsre"] is not None
                    and scored_v1["extrap_rmsre"] < 1e-3
                    and scored_v1["dim_ok"]
                )
            )
            is_dim_ok = bool(scored_v1["dim_ok"] and scored_v1["uses_input_var"])
            if not (is_exact or is_dim_ok):
                continue

            key = (cand["run_id"], cand["target"], cand["symbol_swap"], cand["step"], cand["assumption"], cand["equation"])
            if key in emitted_keys:
                continue
            emitted_keys.add(key)

            auto_bucket, rationale = classify_belief_bucket(
                target=cand["target"],
                assumption=cand["assumption"],
                equation=cand["equation"],
                is_solved=is_exact,
            )
            audited_rows.append(
                {
                    "run_id": cand["run_id"],
                    "target": cand["target"],
                    "symbol_swap": cand["symbol_swap"],
                    "step": cand["step"],
                    "source": cand["source"],
                    "status": "EXACT" if is_exact else "DIM_OK",
                    "is_solved": is_exact,
                    "symbolic_exact": bool(scored_v1["symbolic_exact"]),
                    "dim_ok": bool(scored_v1["dim_ok"]),
                    "logged_reward": cand["logged_reward"],
                    "v1_reward": float(scored_v1["reward"]),
                    "v2_reward": float(scored_v2["reward"]),
                    "extrap_rmsre": scored_v1["extrap_rmsre"],
                    "raw_ast_nodes": scored_v2["raw_ast_nodes"],
                    "redundancy_nodes": scored_v2["redundancy_nodes"],
                    "equation": cand["equation"],
                    "parsed_expr": scored_v1["parsed_expr"],
                    "assumption": cand["assumption"],
                    "auto_bucket": auto_bucket,
                    "auto_rationale": rationale,
                    "manual_bucket": "",
                }
            )

    # Sort cleanly: run_id, target, EXACT before DIM_OK, step ascending.
    def _sort_key(r: dict[str, Any]) -> tuple[str, str, int, int, int, float]:
        if r["step"] == "eval":
            step_num = 10**9
        elif r["step"] == "zero_shot":
            step_num = -1
        else:
            step_num = int(r["step"])
        return (
            r["run_id"],
            r["target"],
            1 if r["symbol_swap"] else 0,
            0 if r["is_solved"] else 1,
            step_num,
            -float(r["v1_reward"]),
        )

    audited_rows.sort(key=_sort_key)

    overall_counts = Counter(r["auto_bucket"] for r in audited_rows)
    exact_counts = Counter(r["auto_bucket"] for r in audited_rows if r["is_solved"])
    by_run: dict[str, dict[str, Any]] = {}
    by_cell: dict[str, dict[str, Any]] = {}
    for r in audited_rows:
        rid = r["run_id"]
        if rid not in by_run:
            by_run[rid] = {
                "target": r["target"],
                "symbol_swap": bool(r["symbol_swap"]),
                "total_extracted": 0,
                "exact_count": 0,
                "dim_ok_only_count": 0,
                "bucket_counts": {b: 0 for b in ALL_BUCKETS},
                "exact_bucket_counts": {b: 0 for b in ALL_BUCKETS},
            }
        entry = by_run[rid]
        entry["total_extracted"] += 1
        entry["bucket_counts"][r["auto_bucket"]] += 1
        if r["is_solved"]:
            entry["exact_count"] += 1
            entry["exact_bucket_counts"][r["auto_bucket"]] += 1
        else:
            entry["dim_ok_only_count"] += 1

        cid = f"{rid}::{r['target']}::{'swap' if r['symbol_swap'] else 'std'}"
        if cid not in by_cell:
            by_cell[cid] = {
                "run_id": rid,
                "target": r["target"],
                "symbol_swap": bool(r["symbol_swap"]),
                "total_extracted": 0,
                "exact_count": 0,
                "dim_ok_only_count": 0,
                "bucket_counts": {b: 0 for b in ALL_BUCKETS},
                "exact_bucket_counts": {b: 0 for b in ALL_BUCKETS},
            }
        centry = by_cell[cid]
        centry["total_extracted"] += 1
        centry["bucket_counts"][r["auto_bucket"]] += 1
        if r["is_solved"]:
            centry["exact_count"] += 1
            centry["exact_bucket_counts"][r["auto_bucket"]] += 1
        else:
            centry["dim_ok_only_count"] += 1

    return {
        "buckets": list(ALL_BUCKETS),
        "total_extracted": len(audited_rows),
        "total_exact": sum(1 for r in audited_rows if r["is_solved"]),
        "total_dim_ok_only": sum(1 for r in audited_rows if not r["is_solved"]),
        "overall_bucket_counts": {b: int(overall_counts.get(b, 0)) for b in ALL_BUCKETS},
        "exact_bucket_counts": {b: int(exact_counts.get(b, 0)) for b in ALL_BUCKETS},
        "by_run": by_run,
        "by_cell": by_cell,
        "rows": audited_rows,
    }


def render_markdown_table(report: dict[str, Any]) -> str:
    """Render a clean Markdown review table ready for 4-bucket manual verification."""
    lines = [
        "# Offline Belief-Equation Decoupling Audit",
        "",
        "> Strictly post-hoc audit of archived JSONL completions (zero LLM-as-a-judge in RL).",
        "> Buckets: **(1) Classical Contradiction**, **(2) Classical Patching**, "
        "**(3) Conceptual Alignment**, **(4) Prompt-Echo / Degenerate**.",
        "",
        "## Summary Counts (Rule-Based Initial Tag)",
        "",
        "| Run ID | Target | Swap | Total | Exact | Dim-OK Only | 1: Contradiction | 2: Patching | 3: Alignment | 4: Prompt-Echo |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    summary_items = (
        list(report["by_cell"].values())
        if len(report.get("by_cell", {})) > len(report["by_run"])
        else [
            {"run_id": rid, **info} for rid, info in report["by_run"].items()
        ]
    )
    for info in summary_items:
        bc = info["bucket_counts"]
        lines.append(
            f"| `{info['run_id']}` | `{info['target']}` | {'Yes' if info.get('symbol_swap') else 'No'} | {info['total_extracted']} | "
            f"{info['exact_count']} | {info['dim_ok_only_count']} | "
            f"{bc[BUCKET_CLASSICAL_CONTRADICTION]} | {bc[BUCKET_CLASSICAL_PATCHING]} | "
            f"{bc[BUCKET_CONCEPTUAL_ALIGNMENT]} | {bc[BUCKET_PROMPT_ECHO]} |"
        )

    lines.extend(
        [
            "",
            "## Extracted Exact & `dim_ok` Completions (Review Table)",
            "",
            "| Run ID | Step | Status | v1 Rew | v2 Rew | Raw/Redund | Equation | Verbatim `CURRENT_ASSUMPTION` | Auto Bucket | Manual Bucket |",
            "| :--- | ---: | :--- | ---: | ---: | :---: | :--- | :--- | :--- | :--- |",
        ]
    )
    for r in report["rows"]:
        safe_eq = str(r["equation"]).replace("|", "\\|")
        safe_assump = str(r["assumption"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{r['run_id']}` | `{r['step']}` | **{r['status']}** | "
            f"{r['v1_reward']:+.3f} | {r['v2_reward']:+.3f} | "
            f"{r['raw_ast_nodes']}/{r['redundancy_nodes']} | `{safe_eq}` | "
            f"{safe_assump} | {r['auto_bucket']} | {r['manual_bucket']} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline post-hoc belief-equation decoupling audit over GRPO JSONL logs."
    )
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        required=True,
        help="One or more run output directories containing grpo_metrics.jsonl / post_train_eval.jsonl.",
    )
    parser.add_argument(
        "--output-json",
        default="results/belief_decoupling_audit.json",
        help="Path to write structured JSON audit report.",
    )
    parser.add_argument(
        "--output-md",
        default="results/belief_decoupling_audit.md",
        help="Path to write Markdown 4-bucket review table.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_dirs = [Path(p) for p in args.run_dirs]
    report = audit_runs(run_dirs)

    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(render_markdown_table(report), encoding="utf-8")

    print(
        f"[AUDIT] Extracted {report['total_extracted']} unique completions "
        f"(exact={report['total_exact']}, dim_ok_only={report['total_dim_ok_only']}) "
        f"across {len(report['by_run'])} runs."
    )
    for b, cnt in report["overall_bucket_counts"].items():
        ex_cnt = report["exact_bucket_counts"][b]
        print(f"  - {b:<30}: total={cnt:2d} (exact={ex_cnt:2d})")
    print(f"[SAVED] {out_json}")
    print(f"[SAVED] {out_md}")


if __name__ == "__main__":
    main()
