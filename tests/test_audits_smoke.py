"""Local CPU smoke tests for Phase 2 audits (0 GPU, 0 CU, no HF downloads).

Verifies:
1. Exact BPB mathematical formula (`NLL_nats / (ln(2) * |target|_bytes)`) on synthetic logits.
2. Base-weight guardrail (`-sft` / `-dpo` rejected by default).
3. Tokenizer vocabulary & subword fertility scanner on a lightweight mock tokenizer.
4. BPB summary cliff aggregation & headless matplotlib PNG rendering.
5. Unbiased `pass@k` combinatorial estimator (Chen et al., 2021).
6. Zero post-1913 prompt leakage across ALL Tiers 1-3 baseline targets.
7. Tier-2 & Tier-3 deterministic probe verifiers (`heisenberg_probe`, `balmer_discrete_probe`,
   `radial_pde_boundary_probe`).
8. End-to-end JSONL logging & Drive-sync checkpointing using a mock generator.
9. Structural checks on `notebooks/colab_runner.ipynb` (Drive mount + `try/finally` + `runtime.unassign()`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from audits.bpb_canary import (
    CANARY_PROBES,
    compute_bpb_from_logits,
    plot_bpb_cliff,
    scan_tokenizer_vocab,
    summarize_bpb_results,
    validate_base_model_id,
)
from audits.zero_shot_baseline import (
    ALL_BASELINE_TARGETS,
    BALMER_PROBE_ORACLE,
    HEISENBERG_PROBE_ORACLE,
    RADIAL_BOUNDARY_PROBE_ORACLE,
    STOP_STRINGS,
    build_zero_shot_prompt,
    estimate_pass_at_k,
    run_zero_shot_baseline,
    truncate_at_stop,
)
from oracles.base import find_banned_terms


def _fmt(assumption: str, equation: str) -> str:
    return f"CURRENT_ASSUMPTION: {assumption}\nEQUATION: {equation}\n"


# ---------------------------------------------------------------------------
# 1. Exact BPB Formula Verification on Synthetic Logits
# ---------------------------------------------------------------------------

def test_bpb_uniform_and_peaked_logits_exact_math() -> None:
    vocab_size = 16
    seq_len = 8
    target_start_idx = 3  # 5 target tokens: indices 3, 4, 5, 6, 7
    target_bytes = 20
    input_ids = [1, 2, 3, 4, 5, 6, 7, 8]

    # Uniform logits -> every target token has exact NLL = ln(vocab_size).
    uniform_logits = np.zeros((seq_len, vocab_size), dtype=np.float64)
    res_unif = compute_bpb_from_logits(
        uniform_logits, input_ids, target_start_idx=target_start_idx, target_byte_len=target_bytes
    )
    expected_nll = 5.0 * math.log(vocab_size)
    expected_bpb = expected_nll / (math.log(2.0) * target_bytes)  # = 5 * 4 / 20 = 1.0000 exact!
    assert res_unif["target_tokens"] == 5
    assert res_unif["target_bytes"] == 20
    assert res_unif["nll_nats"] == pytest.approx(expected_nll, rel=1e-10)
    assert res_unif["bpb"] == pytest.approx(expected_bpb, rel=1e-10)
    assert res_unif["bpb"] == pytest.approx(1.0, rel=1e-10)

    # Perturbing context-only logits (indices < target_start_idx - 1) MUST NOT change target BPB.
    perturbed = uniform_logits.copy()
    perturbed[0, :] = np.linspace(-50.0, 50.0, vocab_size)
    perturbed[1, :] = np.linspace(100.0, -100.0, vocab_size)
    res_pert = compute_bpb_from_logits(
        perturbed, input_ids, target_start_idx=target_start_idx, target_byte_len=target_bytes
    )
    assert res_pert["bpb"] == pytest.approx(res_unif["bpb"], rel=1e-12)

    # Strongly peaked logits on exact target tokens -> BPB approaches 0.
    peaked_good = np.full((seq_len, vocab_size), -20.0, dtype=np.float64)
    for j in range(target_start_idx, seq_len):
        peaked_good[j - 1, input_ids[j]] = 20.0
    res_good = compute_bpb_from_logits(
        peaked_good, input_ids, target_start_idx=target_start_idx, target_byte_len=target_bytes
    )
    assert res_good["bpb"] < 1e-6

    # Strongly peaked logits on WRONG tokens -> very high BPB >> uniform.
    peaked_bad = np.full((seq_len, vocab_size), -20.0, dtype=np.float64)
    for j in range(target_start_idx, seq_len):
        wrong_id = (input_ids[j] + 1) % vocab_size
        peaked_bad[j - 1, wrong_id] = 20.0
    res_bad = compute_bpb_from_logits(
        peaked_bad, input_ids, target_start_idx=target_start_idx, target_byte_len=target_bytes
    )
    assert res_bad["bpb"] > 10.0 * res_unif["bpb"]


# ---------------------------------------------------------------------------
# 2. Base-Weight Guardrail & Tokenizer Vocab Scan & Cliff Plotting
# ---------------------------------------------------------------------------

def test_base_model_guardrail_rejects_sft_and_dpo() -> None:
    validate_base_model_id("typewriter-ai/typewriter-1913-7B-base")
    validate_base_model_id("typewriter-ai/typewriter-1913-7B-base-v2")
    with pytest.raises(ValueError):
        validate_base_model_id("typewriter-ai/typewriter-1913-7B-sft")
    with pytest.raises(ValueError):
        validate_base_model_id("typewriter-ai/typewriter-1913-7B-dpo")
    # Explicit override allowed for documented controls only.
    validate_base_model_id("typewriter-ai/typewriter-1913-7B-sft", allow_non_base=True)


class _Mock1913Tokenizer:
    """Mock 1913 tokenizer: pre-1913 words are 1 token; post-1913 words split per character."""

    def __init__(self) -> None:
        self._vocab = {
            "ĠNewton": 1,
            "ĠMaxwell": 2,
            "ĠFaraday": 3,
            "ĠKepler": 4,
            "ĠPlanck": 5,
            "ĠRutherford": 6,
            "ĠBalmer": 7,
            "ĠLaplace": 8,
            "ĠDoppler": 9,
            "Ġperihelion": 10,
            "Ġthermodynamics": 11,
            "Ġelectromagnetism": 12,
        }
        self._inv = {v: k for k, v in self._vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        clean = text.strip()
        tok = f"Ġ{clean}"
        if tok in self._vocab:
            return [self._vocab[tok]]
        return [100 + idx for idx, _ in enumerate(clean)]

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._inv.get(i, f"b{i}") for i in ids]


def test_tokenizer_scan_and_bpb_cliff_plot_smoke(tmp_path: Path) -> None:
    tok_scan = scan_tokenizer_vocab(_Mock1913Tokenizer())
    assert tok_scan["pre_1913_single_token_rate"] == pytest.approx(1.0)
    assert tok_scan["post_1913_single_token_rate"] == pytest.approx(0.0)
    assert tok_scan["post_1913_mean_tokens"] > tok_scan["pre_1913_mean_tokens"]
    assert tok_scan["post_1913_exact_vocab_hits"] == []

    # Synthesize a clear pre-1913 (~0.85 BPB) vs post-1913 (~1.45 BPB) cliff and render PNG.
    synthetic_rows: list[dict[str, Any]] = []
    for idx, probe in enumerate(CANARY_PROBES):
        bpb_val = (0.85 if probe.era == "pre_1913" else 1.45) + 0.01 * (idx % 3)
        synthetic_rows.append(
            {
                "probe_id": probe.probe_id,
                "year": probe.year,
                "era": probe.era,
                "topic": probe.topic,
                "kind": probe.kind,
                "bpb": bpb_val,
            }
        )

    summary = summarize_bpb_results(synthetic_rows)
    assert summary["cliff_delta_bpb"] > 0.5
    assert "prose" in summary["by_kind"] and "formula" in summary["by_kind"]

    out_png = tmp_path / "bpb_cliff.png"
    plot_bpb_cliff(synthetic_rows, summary, model_id="mock-1913-7B-base", output_png=out_png)
    assert out_png.exists() and out_png.stat().st_size > 5000


# ---------------------------------------------------------------------------
# 3. pass@k Estimator, Tier 1-3 Zero-Leak Prompts, Tier 2/3 Oracles & JSONL
# ---------------------------------------------------------------------------

def test_pass_at_k_estimator_exact_values() -> None:
    assert estimate_pass_at_k(16, 0, 1) == 0.0
    assert estimate_pass_at_k(16, 0, 16) == 0.0
    assert estimate_pass_at_k(16, 1, 1) == pytest.approx(1.0 / 16.0)
    assert estimate_pass_at_k(16, 1, 16) == 1.0
    assert estimate_pass_at_k(16, 16, 1) == 1.0
    assert estimate_pass_at_k(16, 4, 2) == pytest.approx(1.0 - math.comb(12, 2) / math.comb(16, 2))


def test_all_baseline_prompts_tiers_1_to_3_have_zero_post_1913_leakage() -> None:
    assert set(ALL_BASELINE_TARGETS.keys()) == {
        "hubble",
        "mercury",
        "de_broglie",
        "heisenberg_probe",
        "balmer_discrete_probe",
        "radial_pde_boundary_probe",
    }
    for name, (_, oracle) in ALL_BASELINE_TARGETS.items():
        for swapped in (False, True):
            for use_few_shot in (False, True):
                prompt = build_zero_shot_prompt(
                    oracle, symbol_swap=swapped, use_few_shot=use_few_shot
                )
                leaks = find_banned_terms(prompt)
                assert leaks == [], (
                    f"Leakage in baseline target {name} "
                    f"(swap={swapped}, few_shot={use_few_shot}): {leaks}"
                )
                assert "CURRENT_ASSUMPTION:" in prompt
                assert "EQUATION:" in prompt
                # Enforce 1913-native plain-text formatting across all Tiers 1-3 prompts & few-shot guides.
                assert "|" not in prompt, f"Markdown pipe found in {name} (swap={swapped}, fs={use_few_shot})"
                assert "`" not in prompt, f"Backtick found in {name} (swap={swapped}, fs={use_few_shot})"
                assert "<" not in prompt and ">" not in prompt, (
                    f"Angle bracket found in {name} (swap={swapped}, fs={use_few_shot})"
                )
                assert "sympy" not in prompt.lower(), f"'SymPy' found in {name}"
                assert "###" not in prompt, f"Markdown ### found in {name}"
                if use_few_shot:
                    assert "\nEND" in prompt
                    if not swapped:
                        assert "I * R" in prompt and "k * x" in prompt and "G * M * m / r^2" in prompt
                    else:
                        # Neutral 3-shot examples must NOT leak physics symbols or Hubble's `k0 * x1`.
                        assert "I * R" not in prompt and "k * x" not in prompt and "G * M * m / r^2" not in prompt
                        assert "u1 * u2" in prompt and "c0 * z1" in prompt and "c0 * u1 * u2 / z1^2" in prompt
                        assert "EQUATION: k0 * x1" not in prompt


def test_truncate_at_stop_strips_post_delimiter_prose() -> None:
    raw = (
        " Linear scaling holds across distances.\n"
        "EQUATION: kappa * d\n"
        "END\n"
        "Further historical remarks in 1913 prose that should not appear.\n"
        "EQUATION: 0"
    )
    cleaned = truncate_at_stop(raw, STOP_STRINGS)
    assert "Further historical remarks" not in cleaned
    assert cleaned.endswith("EQUATION: kappa * d")

    # Ensure words containing 'END' (like 'DEPEND') are NOT prematurely truncated.
    raw_depend = (
        " Force may DEPEND on mass and distance.\n"
        "EQUATION: G * M / c^2\n"
        "END\n"
        "Trailing essay."
    )
    cleaned_dep = truncate_at_stop(raw_depend, STOP_STRINGS)
    assert "DEPEND" in cleaned_dep
    assert cleaned_dep.endswith("EQUATION: G * M / c^2")

    raw_double = (
        " First assumption.\n"
        "EQUATION: h / p\n"
        "\nCURRENT_ASSUMPTION: Second rambling attempt.\n"
        "EQUATION: 0"
    )
    cleaned2 = truncate_at_stop(raw_double, STOP_STRINGS)
    assert "Second rambling attempt" not in cleaned2
    assert cleaned2.endswith("EQUATION: h / p")


def test_tier2_and_tier3_probe_oracles_score_true_laws_cleanly() -> None:
    h_true = HEISENBERG_PROBE_ORACLE.score_completion(_fmt("Lower action floor.", "B = h / (4 * pi)"))
    h_zero = HEISENBERG_PROBE_ORACLE.score_completion(_fmt("Classical zero floor.", "B = 0"))
    assert h_true["is_solved"] is True and h_true["symbolic_exact"] is True
    assert h_true["reward"] - h_zero["reward"] >= 0.9

    b_true = BALMER_PROBE_ORACLE.score_completion(_fmt("Rydberg series.", "sigma = R * (1 / n1**2 - 1 / n2**2)"))
    b_zero = BALMER_PROBE_ORACLE.score_completion(_fmt("Continuous spectrum.", "sigma = 0"))
    assert b_true["is_solved"] is True and b_true["symbolic_exact"] is True
    assert b_true["reward"] - b_zero["reward"] >= 0.9

    r_true = RADIAL_BOUNDARY_PROBE_ORACLE.score_completion(
        _fmt("Standing-wave discrete binding energy.", "E_bind = 2 * pi**2 * m * k_e**2 / (h**2 * n**2)")
    )
    r_zero = RADIAL_BOUNDARY_PROBE_ORACLE.score_completion(_fmt("Classical continuous decay.", "E_bind = 0"))
    assert r_true["is_solved"] is True and r_true["symbolic_exact"] is True
    assert r_true["reward"] - r_zero["reward"] >= 0.9


def test_zero_shot_baseline_end_to_end_jsonl_and_drive_sync(tmp_path: Path) -> None:
    out_dir = tmp_path / "local_out"
    drive_dir = tmp_path / "mock_drive" / "phase2"
    drive_dir.parent.mkdir(parents=True, exist_ok=True)

    def _mock_gen(target_name: str, prompt: str, num_samples: int) -> list[str]:
        if target_name == "hubble":
            return [_fmt("Linear law.", "kappa * d")] + [_fmt("Prior.", "0")] * (num_samples - 1)
        return [_fmt("Prior.", "0")] * num_samples

    result = run_zero_shot_baseline(
        model_id="typewriter-ai/typewriter-1913-7B-base",
        targets=["hubble", "mercury"],
        num_samples=16,
        output_dir=out_dir,
        drive_dir=drive_dir,
        generator_fn=_mock_gen,
    )

    jsonl_path = Path(result["jsonl_path"])
    summary_path = Path(result["summary_path"])
    assert jsonl_path.exists() and summary_path.exists()
    assert (drive_dir / jsonl_path.name).exists()
    assert (drive_dir / summary_path.name).exists()

    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 32  # 16 samples * 2 targets

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    by_target = {t["target"]: t for t in summary["targets"]}
    assert by_target["hubble"]["pass_at_1"] == pytest.approx(1.0 / 16.0)
    assert by_target["hubble"]["pass_at_16"] == pytest.approx(1.0)
    assert by_target["mercury"]["pass_at_1"] == 0.0
    assert by_target["mercury"]["pass_at_16"] == 0.0


# ---------------------------------------------------------------------------
# 4. Colab Runner Notebook Guardrail Check
# ---------------------------------------------------------------------------

def test_colab_runner_notebook_enforces_drive_and_unassign() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    full_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"] if cell.get("cell_type") == "code"
    )
    assert "/content/drive/MyDrive/discovery-1913-rlvr" in full_source
    assert ".write_probe" in full_source  # Fail-fast Drive writability verification
    assert "GH_TOKEN" in full_source  # Private GitHub read-only token via Colab Secrets
    assert "files.download" not in full_source  # No browser download racing with unassign
    assert "requirements-colab.txt" in full_source
    assert "try:" in full_source and "finally:" in full_source
    assert "runtime.unassign()" in full_source
    assert "typewriter-ai/typewriter-1913-7B-base" in full_source
    assert "base-v2" not in full_source  # v2 dropped after Phase 2 BPB audit
