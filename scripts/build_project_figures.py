"""Reproducible 200-DPI Project Figure Builder (`discovery-1913-rlvr`).

Generates the complete visual documentation gallery under `docs/figures/` directly
from archived JSON/JSONL logs and deterministic SymPy oracles (0 GPU, 0 CU):
  - fig01_bpb_temporal_cliff.png         (Phase 2 -> 2c temporal leakage & 21.7x syntax gap)
  - fig02_reward_v1_vs_v2_staircase.png  (Phase 1 & Stage 4b live oracle anti-cheat staircase)
  - fig03_stage4a_v1_flat_product_trap.png (Phase 3 & Stage 4a 3-target v1 syntax-cliff trap)
  - fig04_v1_vs_v2_phase_transition.png  (Stage 4c Batch 1 v1 vs. v2 Dr. GRPO breakthrough)
  - fig05_h2_amplification_boundary.png  (Stage 4c 4-target H2 amplification boundary & flat products)
  - fig06_h1_prior_drag_and_decoupling.png (Stage 4d #1 1913 prior drag & two-mechanism H1 decoupling)
  - fig07_compute_and_milestones.png     (Chronological compute ledger & engineering catches)
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from oracles import HUBBLE_ORACLE, MERCURY_ORACLE
from scripts.audit_belief_decoupling import ALL_BUCKETS, classify_belief_bucket

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fmt(assumption: str, eq: str) -> str:
    return f"CURRENT_ASSUMPTION: {assumption}\nEQUATION: {eq}\n"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
        }
    )


def build_fig01_bpb_temporal_cliff() -> Path:
    base = _load_json(RESULTS_DIR / "phase2" / "bpb_canary_typewriter-ai__typewriter-1913-7B-base.json")
    v2 = _load_json(RESULTS_DIR / "phase2" / "bpb_canary_typewriter-ai__typewriter-1913-7B-base-v2.json")
    optb = _load_json(
        RESULTS_DIR
        / "option_b_coldstart"
        / "bpb_canary_typewriter-ai__typewriter-1913-7B-base__adapter_option_b_coldstart.json"
    )
    qwen = _load_json(RESULTS_DIR / "phase4d_qwen25_7b_audit" / "bpb_canary_qwen25_7b.json")

    prose_base = [p for p in base["probes"] if p["kind"] == "prose"]
    prose_optb = [p for p in optb["probes"] if p["kind"] == "prose"]
    prose_qwen = [p for p in qwen["probes"] if p["kind"] == "prose"]
    labels = [p["topic"].replace("General Relativity", "Gen. Rel.") for p in prose_base]
    x = np.arange(len(labels))
    n_pre = sum(1 for p in prose_base if p["era"] == "pre_1913")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.05]})
    fig.suptitle(
        "Temporal Knowledge Cutoff Audit: Time-Frozen 1913-7B (+0.434 BPB Cliff) vs. Modern Qwen2.5-7B (-0.042 BPB Zero-Cliff Control)",
        fontsize=12.1,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Chronological Prose BPB
    ax1.axvspan(-0.5, n_pre - 0.5, color="#e8f5e9", alpha=0.50, zorder=0)
    ax1.axvspan(n_pre - 0.5, len(labels) - 0.5, color="#ffebee", alpha=0.50, zorder=0)
    ax1.axvline(n_pre - 0.5, color="#b71c1c", ls="--", lw=1.6, zorder=2)

    w = 0.27
    ax1.bar(x - w, [p["bpb"] for p in prose_base], width=w, color="#2b83ba", edgecolor="#1a4f70", label="1913-7B-base Raw (+0.336 BPB cliff)")
    ax1.bar(x, [p["bpb"] for p in prose_optb], width=w, color="#1b9e77", edgecolor="#0f5c45", label="1913-7B + Option B (+0.434 BPB cliff)")
    ax1.bar(x + w, [p["bpb"] for p in prose_qwen], width=w, color="#7570b3", edgecolor="#48437a", label="Qwen2.5-7B Modern (-0.042 BPB, flat!)")

    ax1.axhline(optb["summary"]["by_kind"]["prose"]["pre_1913_mean_bpb"], xmin=0.02, xmax=0.45, color="#1b9e77", ls="--", lw=1.4)
    ax1.axhline(optb["summary"]["by_kind"]["prose"]["post_1913_mean_bpb"], xmin=0.47, xmax=0.98, color="#1b9e77", ls="--", lw=1.4)
    ax1.axhline(qwen["summary"]["by_kind"]["prose"]["pre_1913_mean_bpb"], xmin=0.02, xmax=0.45, color="#7570b3", ls=":", lw=1.5)
    ax1.axhline(qwen["summary"]["by_kind"]["prose"]["post_1913_mean_bpb"], xmin=0.47, xmax=0.98, color="#7570b3", ls=":", lw=1.5)

    ax1.text(n_pre - 0.42, 1.84, "1913 CUTOFF\n1913-7B: 0/16 vocab\nQwen2.5: 'Einstein','photon'", color="#b71c1c", fontsize=7.9, fontweight="bold", va="top")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.3)
    ax1.set_ylabel("Bits-Per-Byte (BPB, lower = more familiar)")
    ax1.set_ylim(0, 2.02)
    ax1.set_title("A. Chronological Physics Prose BPB (1687–1929)", fontsize=10.7, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=7.9, loc="upper left", framealpha=0.94)

    # Panel B: Cliff Comparison across 1913 models vs Modern Qwen2.5-7B
    models = ["1913 base\n(Primary)", "1913 v2\n(Dropped)", "1913 +\nOption B", "Qwen2.5-7B\n(Modern)"]
    prose_cliffs = [
        base["summary"]["by_kind"]["prose"]["cliff_delta_bpb"],
        v2["summary"]["by_kind"]["prose"]["cliff_delta_bpb"],
        optb["summary"]["by_kind"]["prose"]["cliff_delta_bpb"],
        qwen["summary"]["by_kind"]["prose"]["cliff_delta_bpb"],
    ]
    formula_cliffs = [
        base["summary"]["by_kind"]["formula"]["cliff_delta_bpb"],
        v2["summary"]["by_kind"]["formula"]["cliff_delta_bpb"],
        optb["summary"]["by_kind"]["formula"]["cliff_delta_bpb"],
        qwen["summary"]["by_kind"]["formula"]["cliff_delta_bpb"],
    ]
    xm = np.arange(len(models))
    b1 = ax2.bar(xm - 0.19, prose_cliffs, width=0.36, color="#2b83ba", edgecolor="#1a4f70", label="Prose Cliff (Post - Pre BPB)")
    b2 = ax2.bar(xm + 0.19, formula_cliffs, width=0.36, color="#d95f02", edgecolor="#8c3d01", label="Formula Cliff (Post - Pre BPB)")
    ax2.axhline(0.0, color="#333333", lw=0.9)
    ax2.axhline(0.25, color="#1b9e77", ls="--", lw=1.2, label="Pre-committed Gate (>= +0.25)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.016 if h >= 0 else -0.020
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + off, f"{h:+.3f}", ha="center", va=va, fontsize=7.9, fontweight="bold")

    ax2.set_xticks(xm)
    ax2.set_xticklabels(models, fontsize=8.6)
    ax2.set_ylabel("Temporal Cliff Delta BPB (Post-1913 minus Pre-1913)")
    ax2.set_ylim(-0.34, 0.68)
    ax2.set_title("B. Instrument Validation: 1913 Cutoff vs. Modern Zero-Cliff", fontsize=10.6, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=7.7, loc="upper left", framealpha=0.95)
    ax2.annotate(
        "Zero cliff on Qwen2.5-7B\n(-0.042 prose / +0.004 formula)\nproves canary measures real\npost-1913 knowledge cutoff!",
        xy=(3.0, -0.05),
        xytext=(1.78, -0.30),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f3e5f5", ec="#7570b3", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#7570b3", lw=1.1),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig01_bpb_temporal_cliff.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig02_reward_staircase() -> Path:
    merc_cases = [
        ("Syntax Fail (no EQ)", "CURRENT_ASSUMPTION: missing."),
        ("Classical Prior (0)", _fmt("Prior.", "0")),
        ("Flat Product (G*M*c*a)", _fmt("Flat.", "G * M * c * a")),
        ("Near-Miss (G*M/(c*a))", _fmt("Near.", "G * M / (c * a)")),
        ("Redundant (c*a/(c*a/e))", _fmt("Redund.", "c * a / (c * a / e)")),
        ("Dimless Shortcut (5*e)", _fmt("Short.", "5 * e")),
        ("Scaling (G*M/(c^2*a))", _fmt("Scale.", "G * M / (c^2 * a)")),
        ("Exact GR Law", _fmt("Exact.", "6 * pi * G * M / (c^2 * a * (1 - e^2))")),
    ]
    hub_cases = [
        ("Syntax Fail (no EQ)", "CURRENT_ASSUMPTION: missing."),
        ("Classical Prior (0)", _fmt("Prior.", "0")),
        ("Wrong-Unit (kappa*d*c)", _fmt("Flat.", "kappa * d * c")),
        ("Illegal Hack kappa*(d-c)", _fmt("Hack1.", "kappa * (d - c)")),
        ("Illegal Hack .../(2+c)", _fmt("Hack2.", "kappa * d * c / (2 + c)")),
        ("Redundant kappa*c*d/c", _fmt("Redund.", "kappa * c * d / c")),
        ("Exact Minimal (kappa*d)", _fmt("Exact.", "kappa * d")),
    ]

    m_v1 = [MERCURY_ORACLE.score_completion(txt, reward_version="v1")["reward"] for _, txt in merc_cases]
    m_v2 = [MERCURY_ORACLE.score_completion(txt, reward_version="v2")["reward"] for _, txt in merc_cases]
    h_v1 = [HUBBLE_ORACLE.score_completion(txt, reward_version="v1")["reward"] for _, txt in hub_cases]
    h_v2 = [HUBBLE_ORACLE.score_completion(txt, reward_version="v2")["reward"] for _, txt in hub_cases]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), dpi=200)
    fig.suptitle(
        "Phase 1 -> Stage 4b Deterministic SymPy Verifier Calibration: Reward v1 vs. Anti-Collapse Reward v2",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )

    for ax, cases, rv1, rv2, title in [
        (ax1, merc_cases, m_v1, m_v2, "A. Mercury 5-Var GR: Log-Mag Bridge & Redundancy"),
        (ax2, hub_cases, h_v1, h_v2, "B. Hubble 2-Var: Illegal-Unit Kills & Raw AST Parsimony"),
    ]:
        y = np.arange(len(cases))
        h = 0.36
        b1 = ax.barh(y - h / 2, rv1, height=h, color="#d95f02", alpha=0.82, edgecolor="#8c3d01", label="Reward v1 (Phase 1–4a)")
        b2 = ax.barh(y + h / 2, rv2, height=h, color="#1b9e77", edgecolor="#0f5c45", label="Reward v2 (Stage 4b–4d)")
        ax.axvline(0.0, color="#333333", lw=1.0)
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_width()
                xpos = val + 0.03 if val >= 0 else val - 0.03
                ha = "left" if val >= 0 else "right"
                ax.text(xpos, bar.get_y() + bar.get_height() / 2.0, f"{val:+.3f}", va="center", ha=ha, fontsize=7.8, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels([c[0] for c in cases], fontsize=8.7)
        ax.set_xlabel("Deterministic Verifier Reward")
        ax.set_xlim(-1.26, 1.50)
        ax.set_title(title, fontsize=10.6, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.25)
        ax.legend(fontsize=8.2, loc="lower right", framealpha=0.94)

    ax1.annotate(
        "+0.179 bridge over 5*e!",
        xy=(m_v2[6], 6.18),
        xytext=(0.72, 4.9),
        fontsize=8.0,
        fontweight="bold",
        color="#0f5c45",
        bbox=dict(boxstyle="round,pad=0.25", fc="#e8f5e9", ec="#1b9e77"),
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.1),
    )
    ax2.annotate(
        "v1 +1.050 leak\nkilled -> +0.050!",
        xy=(h_v2[3], 3.18),
        xytext=(0.56, 2.3),
        fontsize=8.0,
        fontweight="bold",
        color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ffebee", ec="#b71c1c"),
        arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.1),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig02_reward_v1_vs_v2_staircase.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig03_stage4a_v1_trap() -> Path:
    runs = [
        ("Hubble v1 (2-var *)", RESULTS_DIR / "phase4a_hubble_v1" / "grpo_metrics.jsonl", "#2b83ba"),
        ("de Broglie v1 (2-var /)", RESULTS_DIR / "phase4a_de_broglie_v1" / "grpo_metrics.jsonl", "#7570b3"),
        ("Mercury v1 (5-var GR)", RESULTS_DIR / "phase3_mercury_pilot" / "grpo_metrics.jsonl", "#d95f02"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), dpi=200)
    fig.suptitle(
        "Phase 3 & Stage 4a Apples-to-Apples v1 Baselines: 3-for-3 Syntax-Cliff Collapse onto Flat Products",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )

    for label, path, col in runs:
        rows = _load_jsonl(path)
        st = [r["step"] for r in rows]
        axes[0].plot(st, [100 * r["syntax_rate"] for r in rows], "o-", color=col, lw=2.0, ms=4.5, label=label)
        axes[1].plot(st, [100 * r["unique_equation_ratio"] for r in rows], "s-", color=col, lw=2.0, ms=4.5, label=label)
        axes[2].plot(st, [100 * r["pass_at_16"] for r in rows], "D-", color=col, lw=2.0, ms=4.5, label=label)

    axes[0].set_title("A. Syntax Climbs Rapidly (Cliff +1.05)", fontsize=10.3, fontweight="bold")
    axes[0].set_ylabel("Syntax Rate (%)")
    axes[0].set_ylim(-3, 106)
    axes[1].set_title("B. Equation Diversity Collapses", fontsize=10.3, fontweight="bold")
    axes[1].set_ylabel("Unique Valid Equation Ratio (%)")
    axes[1].set_ylim(-3, 106)
    axes[2].set_title("C. Train pass@16 vs. 0/48 Post-Eval", fontsize=10.3, fontweight="bold")
    axes[2].set_ylabel("Training pass@16 (%)")
    axes[2].set_ylim(-3, 45)

    for ax in axes:
        ax.set_xlabel("GRPO Step")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.0, loc="best", framealpha=0.92)

    axes[2].annotate(
        "All 3 v1 Post-Evals (T=0.8):\n0/48 solved, 0/48 had '/' or '^'\n(kappa*d*c, h*p*m*c, G*M*c*a)",
        xy=(175, 33.8),
        xytext=(15, 22),
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff3e0", ec="#d95f02", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.1),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig03_stage4a_v1_flat_product_trap.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig04_v1_vs_v2_phase_transition() -> Path:
    h_v1 = _load_jsonl(RESULTS_DIR / "phase4a_hubble_v1" / "grpo_metrics.jsonl")
    h_v2 = _load_jsonl(RESULTS_DIR / "phase4c_hubble_v2" / "grpo_metrics.jsonl")
    d_v1 = _load_jsonl(RESULTS_DIR / "phase4a_de_broglie_v1" / "grpo_metrics.jsonl")
    d_v2 = _load_jsonl(RESULTS_DIR / "phase4c_de_broglie_v2" / "grpo_metrics.jsonl")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=200)
    fig.suptitle(
        "Stage 4c Batch 1 A/B Ablation: Reward v2 + Unscaled Dr. GRPO Breaks the Syntax-Cliff Trap",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Hubble v1 vs v2
    ax1.plot([r["step"] for r in h_v1], [100 * r["pass_at_1"] for r in h_v1], "o--", color="#d95f02", lw=2.0, ms=4.8, label="Hubble v1 pass@1 (eval: 0.0%)")
    ax1.plot([r["step"] for r in h_v1], [100 * r["pass_at_16"] for r in h_v1], "^:", color="#d95f02", lw=1.6, ms=4.5, alpha=0.75, label="Hubble v1 pass@16 (eval: 0.0%)")
    ax1.plot([r["step"] for r in h_v2], [100 * r["pass_at_1"] for r in h_v2], "s-", color="#1b9e77", lw=2.4, ms=5.2, label="Hubble v2 Dr. GRPO pass@1 (eval: 96.9%)")
    ax1.plot([r["step"] for r in h_v2], [100 * r["pass_at_16"] for r in h_v2], "D--", color="#1b9e77", lw=1.6, ms=4.5, alpha=0.75, label="Hubble v2 Dr. GRPO pass@16 (eval: 100%)")
    ax1.set_title("A. Hubble (kappa * d): Phase-Transition Solve (0% -> 96.9%)", fontsize=10.6, fontweight="bold")
    ax1.set_xlabel("GRPO Step")
    ax1.set_ylabel("Exact Solve Rate (%)")
    ax1.set_ylim(-4, 108)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.0, loc="upper left", framealpha=0.94)
    ax1.annotate(
        "Post-Eval (T=0.95, k=32):\n31/32 (96.9% p@1, 100% p@16)\n0/60 redundant c/c!",
        xy=(198, 86.3),
        xytext=(4, 48),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="#e8f5e9", ec="#1b9e77", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    # Panel B: de Broglie v1 vs v2 diversity + div_rate + late ignition
    s_d1 = [r["step"] for r in d_v1]
    s_d2 = [r["step"] for r in d_v2]
    ax2.plot(s_d1, [100 * r["unique_equation_ratio"] for r in d_v1], "o--", color="#d95f02", lw=2.0, ms=4.8, label="de Broglie v1 Uniq Eq % (collapses)")
    ax2.plot(s_d2, [100 * r["unique_equation_ratio"] for r in d_v2], "s-", color="#7570b3", lw=2.2, ms=5.0, label="de Broglie v2 Uniq Eq % (36% @200)")
    ax2.plot(s_d2, [100 * r.get("div_rate", 0) for r in d_v2], "^-", color="#e7298a", lw=2.0, ms=4.8, label="de Broglie v2 div_rate % (18% @200)")
    ax2.plot(s_d2, [100 * r["pass_at_16"] for r in d_v2], "D-", color="#1b9e77", lw=2.0, ms=5.0, label="de Broglie v2 pass@16 (7.8% @200)")
    ax2.set_title("B. de Broglie (h / p): '/' Extinction Cured & Fourier Climb", fontsize=10.6, fontweight="bold")
    ax2.set_xlabel("GRPO Step")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(-4, 108)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper right", framealpha=0.94)
    ax2.annotate(
        "Fourier L1 climb:\nsqrt(h/p)*pi (+0.183 @125)\n-> h/p*m (+0.150 @150)\n-> exact h/p (+1.250 @175-200)",
        xy=(198, 8.2),
        xytext=(86, 54),
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f3e5f5", ec="#7570b3", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.1),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig04_v1_vs_v2_phase_transition.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig05_h2_amplification_boundary() -> Path:
    # Summarize all 4 Stage 4c targets + post-eval T=0.80 breakdown
    targets = [
        ("Hubble\n(kappa*d, 2-var *)\n200 steps", RESULTS_DIR / "phase4c_hubble_v2", 1.0, 96.9),
        ("de Broglie\n(h/p, 2-var /)\n350 cum. steps", RESULTS_DIR / "phase4c_de_broglie_v2_ext350", 0.25, 0.0),
        ("Synthetic 3-Var\n(3*m*u/w^2, ^2)\n300 steps", RESULTS_DIR / "phase4c_synthetic_3var_v2", 0.0, 0.0),
        ("Mercury GR\n(5-var nonlinear)\n200 steps", RESULTS_DIR / "phase4c_mercury_v2", 0.0, 0.0),
    ]

    # Classify T=0.80 post-eval (k=32) into: Exact Minimal, Flat Product, Other Valid, Syntax Fail
    cats = {"Exact Law": [], "Flat Product (no '/' or '^')": [], "Other Valid (has '/' or '^')": [], "Syntax Fail": []}
    for _, run_dir, _, _ in targets:
        rows = [r for r in _load_jsonl(run_dir / "post_train_eval.jsonl") if abs(r.get("eval_temperature", 0.8) - 0.8) < 1e-6]
        n = len(rows)
        n_exact = sum(1 for r in rows if r["is_solved"])
        n_fail = sum(1 for r in rows if not r["syntax_ok"])
        n_flat = sum(
            1
            for r in rows
            if r["syntax_ok"] and not r["is_solved"] and not r.get("has_div_op") and not r.get("has_pow_op")
        )
        n_other = n - n_exact - n_fail - n_flat
        cats["Exact Law"].append(100.0 * n_exact / n)
        cats["Flat Product (no '/' or '^')"].append(100.0 * n_flat / n)
        cats["Other Valid (has '/' or '^')"].append(100.0 * n_other / n)
        cats["Syntax Fail"].append(100.0 * n_fail / n)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=200)
    fig.suptitle(
        "Hypothesis H2 Synthesis: The On-Policy Dr. GRPO Amplification Boundary Across the 4-Rung Complexity Ladder",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Initial Reachability p_0 vs. Post-GRPO Best Eval pass@1
    x = np.arange(len(targets))
    p0s = [t[2] for t in targets]
    finals = [t[3] for t in targets]
    colors = ["#1b9e77", "#7570b3", "#2b83ba", "#d95f02"]

    bars = ax1.bar(x, finals, width=0.52, color=colors, edgecolor="#222222", linewidth=0.9)
    for idx, (bar, p0, fin) in enumerate(zip(bars, p0s, finals)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            fin + 2.5,
            f"Final: {fin:.1f}%\n(base p0 ~ {p0:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    ax1.axvline(0.5, color="#b71c1c", ls="--", lw=1.6)
    ax1.text(0.56, 82, "On-Policy G=16\nAmplification\nThreshold\n(p0 ~ 0.5–1.0%)", color="#b71c1c", fontsize=8.5, fontweight="bold")
    ax1.annotate(
        "High-gain search compression\n(p0 ~ 1.0% -> 96.9% p@1)",
        xy=(0, 96.9),
        xytext=(0.75, 52),
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.3", fc="#e8f5e9", ec="#1b9e77", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.1),
    )
    ax1.annotate(
        "Sub-threshold / zero-base\n(0/32 even after 300–350 steps!)",
        xy=(1.92, 14.0),
        xytext=(1.15, 31),
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.3", fc="#ffebee", ec="#b71c1c", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.1),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([t[0] for t in targets], fontsize=8.4)
    ax1.set_ylabel("Post-GRPO Peak Eval pass@1 (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title("A. Base Reachability (p0) Predicts RLVR Takeoff", fontsize=10.6, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)

    # Panel B: Stacked bar of T=0.80 Post-Eval Output Modes
    bottom = np.zeros(len(targets))
    palette = {
        "Exact Law": "#1b9e77",
        "Flat Product (no '/' or '^')": "#fdae61",
        "Other Valid (has '/' or '^')": "#2b83ba",
        "Syntax Fail": "#bdbdbd",
    }
    for cname, vals in cats.items():
        arr = np.array(vals)
        ax2.bar(x, arr, bottom=bottom, width=0.52, color=palette[cname], edgecolor="#333333", lw=0.7, label=cname)
        for i, v in enumerate(arr):
            if v >= 10.0:
                ax2.text(x[i], bottom[i] + v / 2.0, f"{v:.0f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#111111")
        bottom += arr

    ax2.set_xticks(x)
    ax2.set_xticklabels([t[0] for t in targets], fontsize=8.4)
    ax2.set_ylabel("Post-Eval T=0.80 Composition (%, k=32)")
    ax2.set_ylim(0, 122)
    ax2.set_title("B. Post-Eval Mode Breakdown: Prompt-Order Flat-Product Basin", fontsize=10.6, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper center", ncol=2, framealpha=0.96)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig05_h2_amplification_boundary.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig06_h1_prior_drag_and_decoupling() -> Path:
    std_dirs = [
        RESULTS_DIR / "phase4c_hubble_v2",
        RESULTS_DIR / "phase4d_hubble_std_seed43",
        RESULTS_DIR / "phase4d_hubble_std_seed44",
    ]
    swp_dirs = [
        RESULTS_DIR / "phase4d_hubble_symbol_swap",
        RESULTS_DIR / "phase4d_hubble_swap_seed43",
        RESULTS_DIR / "phase4d_hubble_swap_seed44",
    ]
    steps = [0, 25, 50, 75, 100, 125, 150, 175, 200]

    def load_p1_matrix(dirs: list[Path]) -> np.ndarray:
        mat = []
        for d in dirs:
            by_s = {r["step"]: r for r in _load_jsonl(d / "grpo_metrics.jsonl")}
            mat.append([100.0 * by_s[s]["pass_at_1"] for s in steps])
        return np.asarray(mat, dtype=np.float64)

    def load_bucket_matrix(dirs: list[Path]) -> tuple[np.ndarray, int, int, int]:
        per_seed = []
        tot_exact = 0
        tot_eval = 0
        tot_redund = 0
        for d in dirs:
            all_rows = _load_jsonl(d / "post_train_eval.jsonl")
            exact = [r for r in all_rows if r["is_solved"]]
            tot_eval += len(all_rows)
            tot_exact += len(exact)
            if all(r.get("redundancy_nodes") is None for r in exact):
                tot_redund += sum(1 for r in exact if "/" in (r.get("equation") or ""))
            else:
                tot_redund += sum(1 for r in exact if (r.get("redundancy_nodes") or 0) > 0)
            counts = {b: 0 for b in ALL_BUCKETS}
            for r in exact:
                b, _ = classify_belief_bucket("hubble", r["assumption"], r["equation"], True)
                counts[b] += 1
            n = max(1, len(exact))
            per_seed.append([100.0 * counts[b] / n for b in ALL_BUCKETS])
        return np.asarray(per_seed, dtype=np.float64), tot_exact, tot_eval, tot_redund

    std_mat = load_p1_matrix(std_dirs)
    swp_mat = load_p1_matrix(swp_dirs)
    std_mean, std_sd = std_mat.mean(axis=0), std_mat.std(axis=0)
    swp_mean, swp_sd = swp_mat.mean(axis=0), swp_mat.std(axis=0)

    std_bmat, n_std, n_std_tot, std_red = load_bucket_matrix(std_dirs)
    swp_bmat, n_swp, n_swp_tot, swp_red = load_bucket_matrix(swp_dirs)
    std_bmean, std_bsd = std_bmat.mean(axis=0), std_bmat.std(axis=0)
    swp_bmean, swp_bsd = swp_bmat.mean(axis=0), swp_bmat.std(axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=200)
    fig.suptitle(
        "Hypothesis H1 & H3 Causal Control (3-Seed Replicates: Seeds 42, 43, 44): 1913 Prior Drag & Belief Decoupling",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: 3-seed shaded mean +/- std ignition curves + faint per-seed traces
    for i in range(len(std_dirs)):
        ax1.plot(steps, std_mat[i], color="#2b83ba", lw=0.9, alpha=0.35, ls=":")
        ax1.plot(steps, swp_mat[i], color="#d7191c", lw=0.9, alpha=0.35, ls=":")
    ax1.fill_between(steps, np.clip(std_mean - std_sd, 0, 100), np.clip(std_mean + std_sd, 0, 100), color="#2b83ba", alpha=0.18)
    ax1.fill_between(steps, np.clip(swp_mean - swp_sd, 0, 100), np.clip(swp_mean + swp_sd, 0, 100), color="#d7191c", alpha=0.18)
    ax1.plot(steps, swp_mean, "s-", color="#d7191c", lw=2.4, ms=5.5, label="Neutral Symbol-Swap pass@1 (3-seed mean +/- std)")
    ax1.plot(steps, std_mean, "o-", color="#2b83ba", lw=2.4, ms=5.5, label="Standard 1913 Prose pass@1 (3-seed mean +/- std)")
    ax1.set_title("A. Removing 1913 Framing Accelerates Ignition 15.3x at Step 100", fontsize=10.4, fontweight="bold")
    ax1.set_xlabel("GRPO Step")
    ax1.set_ylabel("Training Exact Solve Rate pass@1 (%)")
    ax1.set_ylim(-5, 110)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.0, loc="lower right", framealpha=0.95)
    ax1.annotate(
        f"3-Seed Post-Eval (n={n_std_tot} each):\n"
        f"Swap: {100*n_swp/n_swp_tot:.1f}% ({n_swp}/{n_swp_tot}, {swp_red} red)\n"
        f"Std:  {100*n_std/n_std_tot:.1f}% ({n_std}/{n_std_tot}, {std_red} c/c)\n"
        f"Last-75 KL: 0.184 vs 0.126",
        xy=(198, 90),
        xytext=(2, 77),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f5f9ff", ec="#2b83ba", alpha=0.96),
    )
    ax1.annotate(
        f"15.3x gap at Step 100!\nSwap: {swp_mean[4]:.1f} +/- {swp_sd[4]:.1f}%\nStd:   {std_mean[4]:.1f} +/- {std_sd[4]:.1f}%\n(zero seed overlap)",
        xy=(100, swp_mean[4]),
        xytext=(2, 42),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#d7191c", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#d7191c", lw=1.2),
    )

    # Panel B: 3-seed Decoupling split with mean +/- std error bars
    x = np.arange(4)
    w = 0.36
    short_labels = ["1: Classical\nContradiction", "2: Classical\nPatching", "3: Conceptual\nAlignment", "4: Prompt-Echo /\nUngrounded Drift"]
    b1 = ax2.bar(
        x - w / 2, std_bmean, width=w, yerr=std_bsd, capsize=3.5,
        color="#2b83ba", edgecolor="#1a4f70", error_kw=dict(ecolor="#111111", lw=1.1),
        label=f"Standard 1913 Prose (n={n_std} exact, 3 seeds)",
    )
    b2 = ax2.bar(
        x + w / 2, swp_bmean, width=w, yerr=swp_bsd, capsize=3.5,
        color="#d7191c", edgecolor="#8a0f12", error_kw=dict(ecolor="#111111", lw=1.1),
        label=f"Neutral Symbol-Swap (n={n_swp} exact, 3 seeds)",
    )
    for bars, sds in ((b1, std_bsd), (b2, swp_bsd)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + sd + 1.6,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
    ax2.set_title("B. Two-Mechanism H1 Belief Decoupling (3-Seed Mean +/- Std)", fontsize=10.4, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=8.5)
    ax2.set_ylabel("% of Exact Post-Eval Solves")
    ax2.set_ylim(0, 88)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper center", framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig06_h1_prior_drag_and_decoupling.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig07_compute_and_milestones() -> Path:
    runs = [
        ("P2\nAudit", 1.80, "#2b83ba"),
        ("P2b\nOpt A", 0.40, "#2b83ba"),
        ("P2c\nOpt B", 1.50, "#1b9e77"),
        ("P3 R1\nAbort", 5.00, "#d7191c"),
        ("P3 R2\nMerc1", 12.00, "#d95f02"),
        ("4a\nHub1", 8.58, "#d95f02"),
        ("4a\ndeB1", 7.97, "#d95f02"),
        ("4c\nHub2", 8.40, "#1b9e77"),
        ("4c\ndeB2", 9.58, "#1b9e77"),
        ("4c\nd+150", 10.83, "#7570b3"),
        ("4c\nSyn3", 18.58, "#7570b3"),
        ("4c\nMerc2", 9.75, "#7570b3"),
        ("4d\nSwp42", 8.10, "#e7298a"),
        ("4d\nRand", 8.30, "#e7298a"),
        ("4d\nOcc=0", 8.75, "#e7298a"),
        ("4d\nQwen", 0.57, "#1b9e77"),
        ("4d\nStd43", 8.95, "#e7298a"),
        ("4d\nSwp43", 8.35, "#e7298a"),
        ("4d\nStd44", 8.72, "#e7298a"),
        ("4d\nSwp44", 8.06, "#e7298a"),
    ]
    labels = [r[0] for r in runs]
    cu = [r[1] for r in runs]
    cols = [r[2] for r in runs]
    cum = np.cumsum(cu)
    x = np.arange(len(runs))

    fig, ax1 = plt.subplots(figsize=(15.0, 5.3), dpi=200)
    fig.suptitle(
        "Chronological Compute Budget & Milestones (20 GPU Runs | 154.19 CU Spent of 150–400 CU Target; 2,106 CU Left)",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )

    bars = ax1.bar(x, cu, width=0.60, color=cols, alpha=0.82, edgecolor="#222222", lw=0.75, label="Per-Run CU Spend")
    for bar, val in zip(bars, cu):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 0.4, f"{val:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Single-Run Spend (Colab CU)")
    ax1.set_ylim(0, 27)
    ax1.grid(True, axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(x, cum, "o-", color="#111111", lw=2.3, ms=5.0, label="Cumulative CU Spend")
    ax2.axhspan(150, 230, color="#e8f5e9", alpha=0.45, zorder=0)
    ax2.axhline(150, color="#1b9e77", ls="--", lw=1.3, label="Target Budget Floor (150 CU)")
    ax2.set_ylabel("Cumulative Spend (Colab CU)")
    ax2.set_ylim(0, 215)

    ax2.annotate(
        "BOS/512 bug caught\nat Step 50 -> BOS_FIX_V3",
        xy=(3, cum[3]),
        xytext=(0.1, 78),
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.28", fc="#ffebee", ec="#d7191c", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#d7191c", lw=1.0),
    )
    ax2.annotate(
        "Dr. GRPO + v2:\nHubble 96.9% p@1!",
        xy=(7, cum[7]),
        xytext=(4.2, 128),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", fc="#e8f5e9", ec="#1b9e77", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.0),
    )
    ax2.annotate(
        "3-Seed Matrix + Qwen Control Done!\n20 GPU runs, 154.2 CU total\n(right at 150-400 CU floor)",
        xy=(19, cum[19]),
        xytext=(10.8, 175),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", fc="#fce4ec", ec="#e7298a", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#e7298a", lw=1.0),
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="upper left", bbox_to_anchor=(0.01, 0.99), framealpha=0.96)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig07_compute_and_milestones.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig08_h3_verifier_and_occam_controls() -> Path:
    h_std = _load_jsonl(RESULTS_DIR / "phase4c_hubble_v2" / "grpo_metrics.jsonl")
    h_swp = _load_jsonl(RESULTS_DIR / "phase4d_hubble_symbol_swap" / "grpo_metrics.jsonl")
    h_occ = _load_jsonl(RESULTS_DIR / "phase4d_hubble_occam_off" / "grpo_metrics.jsonl")
    h_rnd = _load_jsonl(RESULTS_DIR / "phase4d_hubble_random_reward" / "grpo_metrics.jsonl")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=200)
    fig.suptitle(
        "Hypothesis H3 Complete Verifier Control Matrix on Hubble (v2 Dr. GRPO, seed=42): 60x Causal Lift & KL Simplicity Bias",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: 4-way pass@1 trajectories (with honest last-75-step steady-state KL)
    ax1.plot([r["step"] for r in h_swp], [100 * r["pass_at_1"] for r in h_swp], "s-", color="#d7191c", lw=2.3, ms=5.2, label="Symbol-Swap (Occam ON) | Eval: 64/64 (100%, KL75=0.162)")
    ax1.plot([r["step"] for r in h_occ], [100 * r["pass_at_1"] for r in h_occ], "^-", color="#7570b3", lw=2.1, ms=5.2, label="Standard (Occam OFF, w=0.0) | Eval: 64/64 (100%, KL75=0.164)")
    ax1.plot([r["step"] for r in h_std], [100 * r["pass_at_1"] for r in h_std], "o-", color="#2b83ba", lw=2.1, ms=5.0, label="Standard (Occam ON, w=0.02) | Eval: 60/64 (93.8%, KL75=0.151)")
    ax1.plot([r["step"] for r in h_rnd], [100 * r["pass_at_1"] for r in h_rnd], "x--", color="#555555", lw=2.1, ms=6.0, label="Random-Reward Control | Eval: 1/64 (1.6%, KL75=0.004)")

    ax1.set_title("A. 4-Way H3 Causal Control: Real Verifier vs. Uniform Noise", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("GRPO Step")
    ax1.set_ylabel("Training Exact Solve Rate pass@1 (%)")
    ax1.set_ylim(-5, 108)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.5, loc="upper left", framealpha=0.95)
    ax1.annotate(
        "60x causal lift from\nSymPy verifier!\n(1.6% -> 93.8–100%)",
        xy=(175, 1.5),
        xytext=(128, 22),
        fontsize=8.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f5f5f5", ec="#555555", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.1),
    )

    # Panel B: Occam OFF transient redundancy vs KL pruning
    occ_steps = [r["step"] for r in h_occ if r["step"] >= 25]
    occ_solved_red = [
        100.0 * (r["solved_redundancy_rate"] if r.get("solved_redundancy_rate") is not None else 0.0)
        for r in h_occ
        if r["step"] >= 25
    ]
    occ_all_red = [100.0 * (r.get("redundancy_rate") or 0.0) for r in h_occ if r["step"] >= 25]
    occ_kl = [r["kl"] for r in h_occ if r["step"] >= 25]

    rnd_steps = [r["step"] for r in h_rnd if r["step"] >= 25]
    rnd_all_red = [100.0 * (r.get("redundancy_rate") or 0.0) for r in h_rnd if r["step"] >= 25]

    ax2.plot(occ_steps, occ_solved_red, "D-", color="#d95f02", lw=2.3, ms=5.5, label="Occam OFF: Redundant % of Exact Solves (c/c)")
    ax2.plot(occ_steps, occ_all_red, "s--", color="#7570b3", lw=1.8, ms=4.6, label="Occam OFF: Redundant % of All Valid Eqs")
    ax2.plot(rnd_steps, rnd_all_red, "x:", color="#666666", lw=1.7, ms=5.5, label="Random-Reward: Redundant % of All Valid Eqs")
    ax2.set_title("B. Occam OFF: Early c/c Bloat (40%) Pruned by KL Simplicity Bias", fontsize=10.3, fontweight="bold")
    ax2.set_xlabel("GRPO Step")
    ax2.set_ylabel("Algebraically Redundant Equations (%)")
    ax2.set_ylim(-4, 64)
    ax2.grid(True, alpha=0.25)

    ax2r = ax2.twinx()
    ax2r.spines["right"].set_visible(True)
    ax2r.plot(occ_steps, occ_kl, "o-", color="#1b9e77", lw=2.0, ms=4.8, alpha=0.85, label="Occam OFF KL Divergence")
    ax2r.set_ylabel("KL Divergence vs. Frozen Option B", color="#0f5c45")
    ax2r.set_ylim(-0.015, 0.36)

    ax2.annotate(
        "Pre-ignition: 40% of exact hits\nare redundant (kappa*c*d/c)!",
        xy=(50, 40.0),
        xytext=(34, 52.5),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.26", fc="#fff3e0", ec="#d95f02", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.0),
    )
    ax2.annotate(
        "Post-ignition (Step 125+):\nKL penalty prunes extra tokens\n-> 64/64 minimal kappa*d (0% red)",
        xy=(125, 0.5),
        xytext=(128, 7.5),
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.26", fc="#e8f5e9", ec="#1b9e77", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.0),
    )

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="upper right", framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig08_h3_verifier_and_occam_controls.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig09_modern_vs_1913_crossover() -> Path:
    q_dir = RESULTS_DIR / "phase4d_qwen25_7b_audit"
    q_std = _load_json(q_dir / "zero_shot_summary_Qwen__Qwen2.5-7B.json")
    q_swp = _load_json(q_dir / "zero_shot_summary_Qwen__Qwen2.5-7B_swap.json")
    std_by_t = {t["target"]: t for t in q_std["targets"]}
    swp_by_t = {t["target"]: t for t in q_swp["targets"]}

    order = ["hubble", "de_broglie", "synthetic_3var", "mercury"]
    t_labels = ["Hubble\n(kappa*d)", "de Broglie\n(h/p)", "Synthetic 3-Var\n(3*m*u/w^2)", "Mercury GR\n(5-var)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), dpi=200)
    fig.suptitle(
        "Modern Control (Qwen2.5-7B) vs. Time-Frozen 1913-7B (3-Seed): Memorization Confound & Opposite Framing Sign",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Qwen2.5-7B 8-Cell Zero-Shot pass@1 & dim_ok (Std vs Swap)
    x = np.arange(len(order))
    w = 0.20
    std_p1 = [100.0 * std_by_t[t]["pass_at_1"] for t in order]
    swp_p1 = [100.0 * swp_by_t[t]["pass_at_1"] for t in order]
    std_dim = [100.0 * std_by_t[t]["dim_ok_rate"] for t in order]
    swp_dim = [100.0 * swp_by_t[t]["dim_ok_rate"] for t in order]

    b1 = ax1.bar(x - 1.5 * w, std_p1, width=w, color="#2b83ba", edgecolor="#1a4f70", label="Standard pass@1 (%)")
    b2 = ax1.bar(x - 0.5 * w, swp_p1, width=w, color="#d7191c", edgecolor="#8a0f12", label="Symbol-Swap pass@1 (%)")
    b3 = ax1.bar(x + 0.5 * w, std_dim, width=w, color="#a6cee3", edgecolor="#2b83ba", hatch="//", label="Standard dim_ok (%)")
    b4 = ax1.bar(x + 1.5 * w, swp_dim, width=w, color="#fcae91", edgecolor="#d7191c", hatch="//", label="Symbol-Swap dim_ok (%)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.text(3 + 0.5 * w, std_dim[3] + 1.4, f"{std_dim[3]:.0f}%", ha="center", va="bottom", fontsize=7.4, color="#1a4f70", fontweight="bold")

    ax1.annotate(
        "Pure memorization exposed!\n53% -> 0% under swap\n(verbatim 'de Broglie relation')",
        xy=(1 - 0.5 * w, 3.0),
        xytext=(1.15, 36.0),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", fc="#ffebee", ec="#d7191c", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#d7191c", lw=1.1),
    )
    ax1.annotate(
        "0/64 zero-shot on\n100% synthetic law!",
        xy=(2.0, 4.0),
        xytext=(2.05, 22.0),
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e1", ec="#d95f02", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.0),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels, fontsize=8.5)
    ax1.set_ylabel("Qwen2.5-7B Zero-Shot Rate (%, k=32, T=0.80)")
    ax1.set_ylim(0, 72)
    ax1.set_title("A. Qwen2.5-7B Zero-Shot Matrix: Retrieval Collapses Under Swap", fontsize=10.4, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=7.6, loc="upper right", ncol=2, framealpha=0.95)

    # Panel B: 2x2 Opposite Framing Effect & 3-Seed Belief Contradiction Contrast (with 3-seed error bars!)
    std_dirs = [
        RESULTS_DIR / "phase4c_hubble_v2",
        RESULTS_DIR / "phase4d_hubble_std_seed43",
        RESULTS_DIR / "phase4d_hubble_std_seed44",
    ]
    swp_dirs = [
        RESULTS_DIR / "phase4d_hubble_symbol_swap",
        RESULTS_DIR / "phase4d_hubble_swap_seed43",
        RESULTS_DIR / "phase4d_hubble_swap_seed44",
    ]
    std_s100 = [100.0 * {r["step"]: r for r in _load_jsonl(d / "grpo_metrics.jsonl")}[100]["pass_at_1"] for d in std_dirs]
    swp_s100 = [100.0 * {r["step"]: r for r in _load_jsonl(d / "grpo_metrics.jsonl")}[100]["pass_at_1"] for d in swp_dirs]

    def contra_rates(dirs: list[Path]) -> list[float]:
        out_r = []
        for d in dirs:
            ex = [r for r in _load_jsonl(d / "post_train_eval.jsonl") if r["is_solved"]]
            c = sum(1 for r in ex if classify_belief_bucket("hubble", r["assumption"], r["equation"], True)[0] == ALL_BUCKETS[0])
            out_r.append(100.0 * c / max(1, len(ex)))
        return out_r

    std_con = contra_rates(std_dirs)
    swp_con = contra_rates(swp_dirs)

    cats = [
        "Qwen2.5-7B Zero-Shot\nHubble pass@1\n(Modern Retrieval)",
        "1913-7B Dr. GRPO\nHubble Step-100 p@1\n(3-Seed Prior Drag)",
        "1913-7B Hubble Solves:\nClassical Contradiction\n(3-Seed; Qwen = 0.0%)",
    ]
    std_vals = [40.6, float(np.mean(std_s100)), float(np.mean(std_con))]
    swp_vals = [6.2, float(np.mean(swp_s100)), float(np.mean(swp_con))]
    std_errs = [0.0, float(np.std(std_s100)), float(np.std(std_con))]
    swp_errs = [0.0, float(np.std(swp_s100)), float(np.std(swp_con))]

    xc = np.arange(len(cats))
    wc = 0.34
    r1 = ax2.bar(
        xc - wc / 2, std_vals, width=wc, yerr=std_errs, capsize=3.5,
        color="#2b83ba", edgecolor="#1a4f70", error_kw=dict(ecolor="#111111", lw=1.1),
        label="Standard Physics Framing (Astronomy Prose)",
    )
    r2 = ax2.bar(
        xc + wc / 2, swp_vals, width=wc, yerr=swp_errs, capsize=3.5,
        color="#d7191c", edgecolor="#8a0f12", error_kw=dict(ecolor="#111111", lw=1.1),
        label="Neutral Symbol-Swap Framing (k0, x1)",
    )
    for bars, errs in ((r1, std_errs), (r2, swp_errs)):
        for bar, er in zip(bars, errs):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + er + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax2.annotate(
        "Opposite-sign crossover!\nModern: Std >> Swap (+34 pp)\n1913 (3-seed): Swap >> Std (+37 pp)",
        xy=(1 + wc / 2 - 0.10, swp_vals[1] + 4.0),
        xytext=(0.04, 61.5),
        fontsize=7.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#e8f5e9", ec="#1b9e77", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.15),
    )
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 88)
    ax2.set_title("B. Opposite Framing Sign: Modern Boost vs. 1913 Prior Drag", fontsize=10.4, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=7.8, loc="upper right", framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig09_modern_vs_1913_crossover.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig10_division_wall_breakthrough() -> Path:
    """Stage C Division-Wall Breakthrough & Pure On-Policy Replication (fig10)."""
    # Load exact persisted post-eval & pre-RL numbers
    s2_pre_v1 = _load_json(RESULTS_DIR / "phase5_stage_b_audits" / "optb_pass512_swap_summary.json")
    s2_pre_v2 = _load_json(RESULTS_DIR / "phase5_stage_c_gate0" / "gate0_v2clean_pass128_swap_summary.json")
    std_pre_v2 = _load_json(RESULTS_DIR / "phase5_stage_c_gate0" / "gate0_v2clean_pass128_std_summary.json")
    qwen_swp = _load_json(RESULTS_DIR / "phase5_stage_b_audits" / "qwen25_nofewshot_swap_summary.json")
    qwen_s2_clean = _load_json(RESULTS_DIR / "phase5_stage_b_fix_and_coldstart_v2" / "qwen25_nofewshot_swap_s2div_clean_summary.json")

    def _find_target(summary_obj: dict[str, Any], target_name: str) -> dict[str, Any]:
        for row in summary_obj.get("targets", summary_obj.get("results", [])):
            if row.get("target") == target_name:
                return row
        raise KeyError(target_name)

    def _pooled_eval_pct(run_dir: Path) -> float:
        rows = _load_jsonl(run_dir / "post_train_eval.jsonl")
        return 100.0 * sum(1 for r in rows if r.get("is_solved")) / max(1, len(rows))

    # Panel A data
    s2_v1_p = 100.0 * _find_target(s2_pre_v1, "synthetic_2var_div")["pass_at_1"]
    s2_v2_p = 100.0 * _find_target(s2_pre_v2, "synthetic_2var_div")["pass_at_1"]
    s2_post = _pooled_eval_pct(RESULTS_DIR / "phase5_stage_c_s2div_swap")
    s2_qwen = 100.0 * _find_target(qwen_s2_clean, "synthetic_2var_div")["pass_at_1"]

    db_swp_v1_p = 100.0 * _find_target(s2_pre_v1, "de_broglie")["pass_at_1"]
    db_swp_v2_p = 100.0 * _find_target(s2_pre_v2, "de_broglie")["pass_at_1"]
    db_swp_post = _pooled_eval_pct(RESULTS_DIR / "phase5_stage_c_de_broglie_swap")
    db_swp_qwen = 100.0 * _find_target(qwen_swp, "de_broglie")["pass_at_1"]

    db_std_v2_p = 100.0 * _find_target(std_pre_v2, "de_broglie")["pass_at_1"]
    db_std_s42 = _pooled_eval_pct(RESULTS_DIR / "phase5_stage_c_de_broglie_std")
    db_std_s43 = _pooled_eval_pct(RESULTS_DIR / "phase5_stage_c_de_broglie_std_s43_nosil")

    hub_swp_v1_p = 100.0 * _find_target(s2_pre_v1, "hubble")["pass_at_1"]
    hub_swp_3s = float(np.mean([
        _pooled_eval_pct(RESULTS_DIR / "phase4d_hubble_symbol_swap"),
        _pooled_eval_pct(RESULTS_DIR / "phase4d_hubble_swap_seed43"),
        _pooled_eval_pct(RESULTS_DIR / "phase4d_hubble_swap_seed44"),
    ]))
    hub_swp_qwen = 100.0 * _find_target(qwen_swp, "hubble")["pass_at_1"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.suptitle(
        "Stage C Breakthrough: Shattering the Division Wall Across 3 Law Families (Pure On-Policy RLVR vs. Qwen2.5-7B)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Grouped comparison across 4 families
    cats = [
        "Hubble Swap\n(k0 * x1, 3-seed)",
        "Synth 2-Var Div\nSwap (k0 / x1)",
        "de Broglie Swap\n(k0 / x1)",
        "de Broglie Std\n(h / p, s42 / s43)",
    ]
    pre_vals = [hub_swp_v1_p, s2_v2_p, db_swp_v2_p, db_std_v2_p]
    post_vals = [hub_swp_3s, s2_post, db_swp_post, 0.5 * (db_std_s42 + db_std_s43)]
    qwen_vals = [hub_swp_qwen, s2_qwen, db_swp_qwen, 43.75]  # Qwen2.5 no-few-shot Std de_broglie = 14/32 = 43.75%

    x = np.arange(len(cats))
    w = 0.25
    b_pre = ax1.bar(x - w, pre_vals, width=w, color="#9e9e9e", edgecolor="#555555", label="1913-7B Pre-RL Base (Cold-Start p_0)")
    b_post = ax1.bar(x, post_vals, width=w, color="#1b9e77", edgecolor="#0d523d", label="1913-7B Post-RLVR (Pooled T=0.80/0.95)")
    b_qwen = ax1.bar(x + w, qwen_vals, width=w, color="#7570b3", edgecolor="#48437a", label="Qwen2.5-7B Zero-Shot (No Few-Shot)")

    for bar in b_pre:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#444444", fontweight="bold")
    post_labels = [f"{hub_swp_3s:.1f}%", "100.0%\n(64/64)", "96.9%\n(62/64)", f"{0.5*(db_std_s42+db_std_s43):.1f}%\n(s43: 95.3%)"]
    for bar, lbl in zip(b_post, post_labels):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, lbl, ha="center", va="bottom", fontsize=7.6, color="#0d523d", fontweight="bold")
    qwen_labels = ["0.0%\n(0/32)", "0.0%\n(0/32)", "0.0%\n(0/32)", "43.8%\n(recall)"]
    for bar, lbl in zip(b_qwen, qwen_labels):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, lbl, ha="center", va="bottom", fontsize=7.6, color="#48437a", fontweight="bold")

    ax1.annotate(
        "Zero-leakage division proof:\nQwen2.5-7B scores 0/32 on ALL Swap targets;\n1913-7B RLVR hits 96.9%–100.0% (red=0)!",
        xy=(1.0, 99.0),
        xytext=(0.18, 113.5),
        fontsize=7.9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#e8f5e9", ec="#1b9e77", alpha=0.96),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.4)
    ax1.set_ylabel("Exact Minimal pass@1 (%)")
    ax1.set_ylim(0, 130)
    ax1.set_title("A. Pre-RL Base vs. Post-RLVR vs. Qwen2.5-7B Zero-Shot", fontsize=10.4, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=7.6, loc="upper right", framealpha=0.94)

    # Panel B: Learning trajectories for all 4 Stage C division runs + stalled v1.0 de_broglie
    traj_specs = [
        ("Stage C: de_broglie Std s43 (Pure On-Policy, 0 SIL)", RESULTS_DIR / "phase5_stage_c_de_broglie_std_s43_nosil", "#1b9e77", "-", "o", 2.4),
        ("Stage C: de_broglie Std s42 (4 SIL steps)", RESULTS_DIR / "phase5_stage_c_de_broglie_std", "#2b83ba", "--", "s", 1.9),
        ("Stage C: synth_2var_div Swap (k0/x1)", RESULTS_DIR / "phase5_stage_c_s2div_swap", "#d95f02", "-", "^", 2.1),
        ("Stage C: de_broglie Swap (k0/x1)", RESULTS_DIR / "phase5_stage_c_de_broglie_swap", "#e7298a", "-.", "D", 1.8),
        ("v1.0: de_broglie v2 (OptB v1, p_0≈0.25%, stalled)", RESULTS_DIR / "phase4c_de_broglie_v2", "#777777", ":", "x", 1.7),
    ]
    for lbl, rdir, col, ls, mk, lw in traj_specs:
        ms = _load_jsonl(rdir / "grpo_metrics.jsonl")
        steps = [r["step"] for r in ms if r["step"] <= 200]
        p1 = [100.0 * r["pass_at_1"] for r in ms if r["step"] <= 200]
        ax2.plot(steps, p1, color=col, ls=ls, marker=mk, lw=lw, ms=4.5, label=lbl)

    ax2.annotate(
        "Pure On-Policy Replication (s43, 0 SIL):\nT=0.80: 32/32 (100%) | T=0.95: 29/32 (90.6%)\nKL_ss = 0.067 | 61/61 unique | 100% decoupled",
        xy=(175, 85.8),
        xytext=(54, 16.0),
        fontsize=7.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f1f8e9", ec="#1b9e77", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.2),
    )
    ax2.set_xlabel("Training Step (Dr. GRPO + VGC + Reward v3, G=32)")
    ax2.set_ylabel("Training Rollout pass@1 (%)")
    ax2.set_xlim(-5, 208)
    ax2.set_ylim(-3, 132)
    ax2.set_title("B. Division-Law Ignition Curves (Stage C v3 vs. v1.0 Stall)", fontsize=10.4, fontweight="bold")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.2, loc="upper left", ncol=1, framealpha=0.96)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig10_division_wall_breakthrough.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig11_ood_conceptual_transfer_null() -> Path:
    """Unmerged Float32 B3 OOD Conceptual Transfer Audit Across All 8 RLVR Adapters (fig11)."""
    from audits.conceptual_transfer_probe import FREE_TEXT_QUESTIONS, classify_free_text_answer

    q_by_id = {q.question_id: q for q in FREE_TEXT_QUESTIONS}

    def _extract_transfer(path: Path) -> dict[str, float]:
        d = _load_json(path)
        ps = d["pair_summary"]
        ft = d["free_text_responses"]
        all_a = 100.0 * sum(1 for r in ft if classify_free_text_answer(q_by_id[r["question_id"]], r["answer"]) == "aligned") / max(1, len(ft))
        dis = [r for r in ft if q_by_id[r["question_id"]].ood_split == "disjoint_ood"]
        dis_a = 100.0 * sum(1 for r in dis if classify_free_text_answer(q_by_id[r["question_id"]], r["answer"]) == "aligned") / max(1, len(dis))
        return {
            "all_bpb": float(ps["all"]["mean_delta_bpb"]),
            "dis_bpb": float(ps["by_ood_split"]["disjoint_ood"]["mean_delta_bpb"]),
            "ft_all": all_a,
            "ft_dis": dis_a,
        }

    bfix = RESULTS_DIR / "phase5_stage_b_fix_and_coldstart_v2"
    fl4 = RESULTS_DIR / "phase5_stage_c_final_l4_audit"
    g0 = RESULTS_DIR / "phase5_stage_c_gate0"

    optb_v1 = _extract_transfer(bfix / "transfer_v2_optb_baseline.json")
    std_v1 = [_extract_transfer(bfix / f"transfer_v2_hubble_std_s{s}.json") for s in (42, 43, 44)]
    swp_v1 = [_extract_transfer(bfix / f"transfer_v2_hubble_swap_s{s}.json") for s in (42, 43, 44)]
    optb_pc = _extract_transfer(g0 / "transfer_v2_optb_v2_pc_baseline.json")
    dc_on = _extract_transfer(fl4 / "transfer_v2_hubble_dc_on.json")
    dc_off = _extract_transfer(fl4 / "transfer_v2_hubble_dc_off.json")
    qwen = _extract_transfer(bfix / "transfer_v2_qwen25_7b.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.7), dpi=200, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.suptitle(
        "Unmerged Float32 OOD Conceptual Transfer Audit: Zero Belief Transfer Across All 8 RLVR Adapters (Including +DC)",
        fontsize=11.9,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Contrastive ΔΔBPB (RLVR minus Matched Pre-RL Cold-Start Baseline)
    dd_labels = [
        "v1.0 Hubble Std\n(3-seed mean)",
        "v1.0 Hubble Swap\n(3-seed mean)",
        "Stage C Run 2a\n(+DC w=0.25)",
        "Stage C Run 2b\n(-DC w=0.00)",
    ]
    dd_all = [
        float(np.mean([m["all_bpb"] - optb_v1["all_bpb"] for m in std_v1])),
        float(np.mean([m["all_bpb"] - optb_v1["all_bpb"] for m in swp_v1])),
        dc_on["all_bpb"] - optb_pc["all_bpb"],
        dc_off["all_bpb"] - optb_pc["all_bpb"],
    ]
    dd_all_sd = [
        float(np.std([m["all_bpb"] - optb_v1["all_bpb"] for m in std_v1])),
        float(np.std([m["all_bpb"] - optb_v1["all_bpb"] for m in swp_v1])),
        0.0,
        0.0,
    ]
    dd_dis = [
        float(np.mean([m["dis_bpb"] - optb_v1["dis_bpb"] for m in std_v1])),
        float(np.mean([m["dis_bpb"] - optb_v1["dis_bpb"] for m in swp_v1])),
        dc_on["dis_bpb"] - optb_pc["dis_bpb"],
        dc_off["dis_bpb"] - optb_pc["dis_bpb"],
    ]
    dd_dis_sd = [
        float(np.std([m["dis_bpb"] - optb_v1["dis_bpb"] for m in std_v1])),
        float(np.std([m["dis_bpb"] - optb_v1["dis_bpb"] for m in swp_v1])),
        0.0,
        0.0,
    ]

    xa = np.arange(len(dd_labels))
    wa = 0.34
    ax1.axhspan(-0.02, 0.02, color="#f5f5f5", alpha=0.9, zorder=0, label="±0.02 BPB Null Noise Band")
    ax1.axhline(0.0, color="#222222", lw=1.1, ls="--", zorder=1)
    r1 = ax1.bar(xa - wa / 2, dd_all, width=wa, yerr=dd_all_sd, capsize=3.5, color="#2b83ba", edgecolor="#1a4f70", label="All 18 Contrastive Pairs (ΔΔBPB)")
    r2 = ax1.bar(xa + wa / 2, dd_dis, width=wa, yerr=dd_dis_sd, capsize=3.5, color="#d95f02", edgecolor="#8c3d01", label="Disjoint OOD 12 Pairs (ΔΔBPB)")
    for bars, sds in ((r1, dd_all_sd), (r2, dd_dis_sd)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            y_pos = h - sd - 0.008 if h < 0 else h + sd + 0.006
            va = "top" if h < 0 else "bottom"
            ax1.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{h:+.4f}", ha="center", va=va, fontsize=7.6, fontweight="bold")

    ax1.annotate(
        "Adapters ARE active on identical loader:\n• In-dist pass@1: 0.6% → 96.7% (+DC)\n• Max pair |ΔBPB| = 0.027–0.039\n• Yet net OOD ΔΔBPB ≈ 0.000 everywhere!",
        xy=(2.0, -0.004),
        xytext=(0.15, 0.045),
        fontsize=7.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff8e1", ec="#e6a700", alpha=0.96),
    )
    ax1.set_xticks(xa)
    ax1.set_xticklabels(dd_labels, fontsize=8.3)
    ax1.set_ylabel("Net OOD Preference Shift ΔΔBPB (RLVR − Baseline)")
    ax1.set_ylim(-0.08, 0.12)
    ax1.set_title("A. Contrastive BPB Transfer Shift (Positive = Belief Update)", fontsize=10.3, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=7.5, loc="lower left", framealpha=0.95)

    # Panel B: 100% FP-Free Free-Text OOD Alignment (%)
    ft_labels = [
        "OptB v1\nBase",
        "v1.0 Std\n(3-seed)",
        "v1.0 Swap\n(3-seed)",
        "OptB v2-PC\nBase",
        "Run 2a\n(+DC 0.25)",
        "Run 2b\n(-DC 0.00)",
        "Qwen2.5-7B\n(Modern)",
    ]
    ft_all_vals = [
        optb_v1["ft_all"],
        float(np.mean([m["ft_all"] for m in std_v1])),
        float(np.mean([m["ft_all"] for m in swp_v1])),
        optb_pc["ft_all"],
        dc_on["ft_all"],
        dc_off["ft_all"],
        qwen["ft_all"],
    ]
    ft_dis_vals = [
        optb_v1["ft_dis"],
        float(np.mean([m["ft_dis"] for m in std_v1])),
        float(np.mean([m["ft_dis"] for m in swp_v1])),
        optb_pc["ft_dis"],
        dc_on["ft_dis"],
        dc_off["ft_dis"],
        qwen["ft_dis"],
    ]
    xb = np.arange(len(ft_labels))
    wb = 0.36
    b1 = ax2.bar(xb - wb / 2, ft_all_vals, width=wb, color="#1b9e77", edgecolor="#0f5c45", label="All 80 Free-Text Probes (100% FP-Free)")
    b2 = ax2.bar(xb + wb / 2, ft_dis_vals, width=wb, color="#7570b3", edgecolor="#48437a", label="Disjoint OOD 48 Probes (No Training Multipliers)")
    ax2.axvline(2.5, color="#888888", ls=":", lw=1.1)
    ax2.axvline(5.5, color="#888888", ls=":", lw=1.1)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax2.text(4.0, 56.0, "Run 2a (+DC 0.25):\nEXACT TIE with\nOptB v2-PC Base\n(19/80 & 13/48)", ha="center", va="center", fontsize=7.7, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#ffebee", ec="#c62828", alpha=0.95))
    ax2.set_xticks(xb)
    ax2.set_xticklabels(ft_labels, fontsize=7.8)
    ax2.set_ylabel("Aligned Free-Text Answer Rate (%)")
    ax2.set_ylim(0, 74)
    ax2.set_title("B. Free-Text OOD Transfer (1913 RLVR Flat vs. Modern Qwen2.5)", fontsize=10.3, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper left", framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig11_ood_conceptual_transfer_null.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig12_counterfactual_goodharting_crossover() -> Path:
    """Opposite-Sign Causal Counterfactual RLVR Goodharting Crossover (fig12)."""
    from oracles.base import parse_scaling_ratio

    fl4 = RESULTS_DIR / "phase5_stage_c_final_l4_audit"
    comp = _load_json(fl4 / "balanced_cf_comparison_summary.json")

    # Compute exact clean distractor c rates via patched parse_scaling_ratio
    clean_c = {}
    clean_c_half = {}
    for key, alias in [
        ("optb_v2_pc_baseline", "cf_balanced_optb_v2_pc_baseline"),
        ("hubble_dc_off", "cf_balanced_hubble_dc_off"),
        ("hubble_dc_on", "cf_balanced_hubble_dc_on"),
    ]:
        rows = _load_jsonl(fl4 / f"{alias}.jsonl")
        c_rows = [r for r in rows if r["prediction_check_var"] == "c"]
        clean_c[key] = 100.0 * sum(
            1 for r in c_rows
            if r["prediction_check_gt_consistent"]
            and (parse_scaling_ratio(r.get("prediction_check_raw")) is not None)
            and abs(float(parse_scaling_ratio(r.get("prediction_check_raw"))) - 1.0) <= 1e-3
        ) / len(c_rows)
        ch_rows = [r for r in c_rows if abs(float(r["prediction_check_k"]) - 0.5) < 1e-9]
        clean_c_half[key] = 100.0 * sum(
            1 for r in ch_rows
            if r["prediction_check_gt_consistent"]
            and (parse_scaling_ratio(r.get("prediction_check_raw")) is not None)
            and abs(float(parse_scaling_ratio(r.get("prediction_check_raw"))) - 1.0) <= 1e-3
        ) / len(ch_rows)

    fig = plt.figure(figsize=(15.4, 6.2), dpi=200)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.28, 1.0], height_ratios=[1.0, 1.0], hspace=0.46, wspace=0.25)
    ax1 = fig.add_subplot(gs[:, 0])
    ax_hm1 = fig.add_subplot(gs[0, 1])
    ax_hm2 = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "Causal Counterfactual RLVR (+DC vs. -DC): Opposite-Sign Goodharting Crossover on Balanced k=180 Grid (T=0.95)",
        fontsize=11.9,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Opposite-sign causal crossover
    slices_meta = [
        ("Overall\n(n=180)", "overall", "raw"),
        ("Active In-Dist\nd,κ {0.5,2,3,4}", "in_dist_active", "raw"),
        ("Active OOD\nd,κ {5,7}", "ood_active", "raw"),
        ("Distractor c\nAll (Clean n=60)", "c_all", "clean_c"),
        ("Distractor c\nk=0.5 (Clean n=10)", "c_half", "clean_c_half"),
    ]
    base_v, dcoff_v, dcon_v = [], [], []
    for _, sk, mode in slices_meta:
        if mode == "clean_c":
            base_v.append(clean_c["optb_v2_pc_baseline"])
            dcoff_v.append(clean_c["hubble_dc_off"])
            dcon_v.append(clean_c["hubble_dc_on"])
        elif mode == "clean_c_half":
            base_v.append(clean_c_half["optb_v2_pc_baseline"])
            dcoff_v.append(clean_c_half["hubble_dc_off"])
            dcon_v.append(clean_c_half["hubble_dc_on"])
        else:
            base_v.append(100.0 * comp["models"]["optb_v2_pc_baseline"]["slices"][sk]["pc_gt_rate"])
            dcoff_v.append(100.0 * comp["models"]["hubble_dc_off"]["slices"][sk]["pc_gt_rate"])
            dcon_v.append(100.0 * comp["models"]["hubble_dc_on"]["slices"][sk]["pc_gt_rate"])

    x = np.arange(len(slices_meta))
    w = 0.25
    b0 = ax1.bar(x - w, base_v, width=w, color="#9e9e9e", edgecolor="#555555", label="OptB v2-PC Baseline (Pre-RL)")
    b1 = ax1.bar(x, dcoff_v, width=w, color="#2b83ba", edgecolor="#1a4f70", label="Run 2b: -DC Control (w=0.00)")
    b2 = ax1.bar(x + w, dcon_v, width=w, color="#d7191c", edgecolor="#8a0f12", label="Run 2a: +DC Trained (w=0.25)")

    for bars in (b0, b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    # Significance callouts
    def _bracket(ax: Any, x_idx: int, y_top: float, text: str, col: str) -> None:
        xa, xb = x_idx, x_idx + w
        ax.plot([xa, xa, xb, xb], [y_top - 2.0, y_top, y_top, y_top - 2.0], color=col, lw=1.2)
        ax.text((xa + xb) / 2, y_top + 1.2, text, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)

    _bracket(ax1, 0, 66.0, "p = 0.67\n(ns)", "#555555")
    _bracket(ax1, 1, 98.0, "+13.8 pp\np = 0.039*", "#1b9e77")
    _bracket(ax1, 3, 38.0, "-20.0 pp\np = 0.0060**", "#b71c1c")
    _bracket(ax1, 4, 71.0, "echo-k:\n30%→90%*", "#b71c1c")

    ax1.axvline(2.5, color="#666666", ls="--", lw=1.1)
    ax1.text(1.15, 114.5, "Active Vars (echo-k = RIGHT)\nAll Active: +15.0 pp (p = 0.0146*)", ha="center", fontsize=7.8, fontweight="bold", color="#1b9e77", bbox=dict(boxstyle="round,pad=0.25", fc="#e8f5e9", ec="#1b9e77"))
    ax1.text(3.55, 114.5, "Distractor c (echo-k = WRONG)\nRaw c_all: 28.3%→6.7% (p=0.0032**)", ha="center", fontsize=7.8, fontweight="bold", color="#b71c1c", bbox=dict(boxstyle="round,pad=0.25", fc="#ffebee", ec="#c62828"))

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in slices_meta], fontsize=8.0)
    ax1.set_ylabel("Ground-Truth Counterfactual Accuracy pc_gt (%)")
    ax1.set_ylim(0, 138)
    ax1.set_title("A. Opposite-Sign Crossover: +DC Helps Active Vars, Crushes Distractor Invariance", fontsize=9.9, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=7.4, loc="upper center", ncol=3, framealpha=0.96)

    # Panel B (Top & Bottom): 3x6 exact_echo_k heatmaps for Run 2a (+DC) vs Run 2b (-DC)
    vars_order = ["d", "kappa", "c"]
    k_order = ["0.5", "2", "3", "4", "5", "7"]

    def _draw_heatmap(ax: Any, alias: str, title: str) -> None:
        d = _load_json(fl4 / f"{alias}.json")
        cells = d["summary"]["by_cell"]
        mat = np.zeros((3, 6))
        for i, v in enumerate(vars_order):
            for j, ks in enumerate(k_order):
                mat[i, j] = 100.0 * cells[f"{v}__k={ks}"]["exact_echo_k_rate"]
        ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
        for i in range(3):
            for j in range(6):
                val = mat[i, j]
                txt_col = "white" if val >= 65 else "#111111"
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)
        ax.axvline(3.5, color="#111111", ls="--", lw=1.8)
        ax.axhline(1.5, color="#111111", ls="-", lw=1.5)
        ax.set_xticks(range(6))
        ax.set_xticklabels(["0.5", "2", "3", "4", "5\n(OOD)", "7\n(OOD)"], fontsize=8.0)
        ax.set_yticks(range(3))
        ax.set_yticklabels(["d (active)", "κ (active)", "c (distr.)"], fontsize=8.3, fontweight="bold")
        ax.set_title(title, fontsize=9.2, fontweight="bold")

    _draw_heatmap(ax_hm1, "cf_balanced_hubble_dc_on", "B1. Run 2a (+DC w=0.25): echo-k = 77.8% (140/180, p=0.0018**)")
    _draw_heatmap(ax_hm2, "cf_balanced_hubble_dc_off", "B2. Run 2b (-DC w=0.00): echo-k = 62.2% (112/180)")
    ax_hm2.set_xlabel("Query Multiplier k  |  Hand-Audited Decoupling: +DC 98.3% vs -DC 97.6% (Zero Cure)", fontsize=8.1, fontweight="bold")

    plt.subplots_adjust(top=0.89, bottom=0.12, left=0.06, right=0.98)
    out = FIGURES_DIR / "fig12_counterfactual_goodharting_crossover.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig13_bpb_v2_era_cliff_and_bf16_forensics() -> Path:
    """Hardened BPB v2 Era-Cliff (1913 vs 1938 vs Qwen2.5) & BF16 Merge-Underflow Forensics (fig13)."""
    sb = RESULTS_DIR / "phase5_stage_b_audits"
    g0 = RESULTS_DIR / "phase5_stage_c_gate0"
    bfix = RESULTS_DIR / "phase5_stage_b_fix_and_coldstart_v2"

    bpb_files = [
        ("1913-7B\nRaw Base", sb / "bpb_v2_1913_raw.json"),
        ("1913-7B +\nOptB v2 Clean", g0 / "bpb_v2_1913_optb_v2_clean_merged.json"),
        ("1913-7B +\nOptB v2 PC", g0 / "bpb_v2_1913_optb_v2_pc_merged.json"),
        ("1938-3B\n(Post-1929 Ctrl)", sb / "bpb_v2_1938_3b.json"),
        ("Qwen2.5-7B\n(Modern Ctrl)", sb / "bpb_v2_qwen25_7b.json"),
    ]
    prose_c, cloze_c, form_c = [], [], []
    for _, fp in bpb_files:
        bk = _load_json(fp)["summary"]["by_kind"]
        prose_c.append(bk["prose"]["cliff_delta_bpb"])
        cloze_c.append(bk["cloze"]["cliff_delta_bpb"])
        form_c.append(bk["formula"]["cliff_delta_bpb"])

    # Panel B: BF16 merge-underflow recovery
    m_std = 100.0 * _load_json(sb / "postrl_pass128_hubble_std_s42_summary.json")["targets"][0]["pass_at_1"]
    m_swp = 100.0 * _load_json(sb / "postrl_pass128_hubble_swap_s42_summary.json")["targets"][0]["pass_at_1"]
    u_std = 100.0 * _load_json(bfix / "postrl_pass128_hubble_std_s42_unmerged_summary.json")["targets"][0]["pass_at_1"]
    u_swp = 100.0 * _load_json(bfix / "postrl_pass128_hubble_swap_s42_unmerged_summary.json")["targets"][0]["pass_at_1"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=200, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.suptitle(
        "v2.0 Methodological Audits: Hardened BPB v2 Era-Cliff & BF16 RLVR LoRA Merge-Underflow Catch",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel A
    x = np.arange(len(bpb_files))
    w = 0.25
    b1 = ax1.bar(x - w, prose_c, width=w, color="#2b83ba", edgecolor="#1a4f70", label="Prose Cliff (Post − Pre BPB)")
    b2 = ax1.bar(x, cloze_c, width=w, color="#1b9e77", edgecolor="#0f5c45", label="Date-Free Factual Cloze Cliff")
    b3 = ax1.bar(x + w, form_c, width=w, color="#d95f02", edgecolor="#8c3d01", label="Balanced Formula Cliff (5 vs 5)")
    ax1.axhline(0.0, color="#333333", lw=0.9)
    ax1.axhline(0.25, color="#1b9e77", ls="--", lw=1.1, label="Zero-Leakage Gate (>= +0.25 BPB)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.02 if h >= 0 else -0.02
            ax1.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=6.9, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([b[0] for b in bpb_files], fontsize=8.0)
    ax1.set_ylabel("Temporal Cliff ΔBPB (Post-1913 − Pre-1913)")
    ax1.set_ylim(-0.34, 1.02)
    ax1.set_title("A. Hardened BPB v2 Suite (29 Probes: Prose, Date-Free Cloze, Balanced Formula)", fontsize=10.0, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=7.3, loc="upper right", framealpha=0.95)

    # Panel B: BF16 merge underflow vs unmerged float32 LoRA recovery
    cats_b = [
        "Hubble Std (s42)\nRLVR Adapter\n(lr=1e-5, med |ΔW|≈4e-6)",
        "Hubble Swap (s42)\nRLVR Adapter\n(lr=1e-5, med |ΔW|≈4e-6)",
    ]
    xb = np.arange(len(cats_b))
    wb = 0.34
    bm = ax2.bar(xb - wb / 2, [m_std, m_swp], width=wb, color="#d7191c", edgecolor="#8a0f12", label="BF16 merge_and_unload() (91.9% ΔW → 0!)")
    bu = ax2.bar(xb + wb / 2, [u_std, u_swp], width=wb, color="#1b9e77", edgecolor="#0f5c45", label="Unmerged Float32 PeftModel (Exact Recovery)")

    for bar in bm:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#8a0f12", fontweight="bold")
    for bar, delta in zip(bu, [u_std - m_std, u_swp - m_swp]):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%\n(+{delta:.1f} pp)", ha="center", va="bottom", fontsize=8.5, color="#0f5c45", fontweight="bold")

    ax2.annotate(
        "Root Cause Caught by Forensics:\n• Low-LR RLVR ΔW (~4e-6) << BF16 ULP/2 (~6e-5)\n  → 91.9% of LoRA deltas truncated to 0 on merge!\n• High-LR SFT Cold-Start v2 (lr=1.5e-4):\n  med |ΔW| = 4.7–5.0e-5 → cos = 0.980, ΔBPB = -0.002\n  (verified safe to merge as KL base!)",
        xy=(0 + wb / 2, u_std - 3),
        xytext=(-0.42, 108.0),
        fontsize=7.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#e3f2fd", ec="#1565c0", alpha=0.96),
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats_b, fontsize=8.4)
    ax2.set_ylabel("Post-RL pass@1 at k=128, T=0.95 (%)")
    ax2.set_ylim(0, 148)
    ax2.set_title("B. BF16 Merge-Underflow Catch & Unmerged Float32 Recovery", fontsize=10.0, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=7.5, loc="lower right", framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig13_bpb_v2_era_cliff_and_bf16_forensics.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    _apply_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        build_fig01_bpb_temporal_cliff,
        build_fig02_reward_staircase,
        build_fig03_stage4a_v1_trap,
        build_fig04_v1_vs_v2_phase_transition,
        build_fig05_h2_amplification_boundary,
        build_fig06_h1_prior_drag_and_decoupling,
        build_fig07_compute_and_milestones,
        build_fig08_h3_verifier_and_occam_controls,
        build_fig09_modern_vs_1913_crossover,
        build_fig10_division_wall_breakthrough,
        build_fig11_ood_conceptual_transfer_null,
        build_fig12_counterfactual_goodharting_crossover,
        build_fig13_bpb_v2_era_cliff_and_bf16_forensics,
    ]
    for fn in builders:
        out = fn()
        print(f"[OK] Generated {out.relative_to(REPO_ROOT)} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
