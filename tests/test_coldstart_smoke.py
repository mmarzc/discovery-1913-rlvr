"""Local CPU smoke & scientific-guardrail tests for Phase 2c (Option B) Cold-Start SFT.

Verifies (0 GPU, 0 CU):
1. Exactly 80 train + 20 held-out val strictly pre-1913 examples with disjoint law IDs.
2. Zero post-1913 terms, zero structural priming (`h`, `e`, `1 - e^2`, `6*pi`, perihelion,
   recession, nebula, diffraction, Balmer, Rydberg, Planck), zero Tier 1-3 target overlap.
3. 100% of examples pass `safe_parse_equation`, `dim_ok == True`, allowed-symbol compliance,
   and numerical table agreement (< 1e-9).
4. Completion-only loss masking (`-100` on all prompt tokens, unmasked completion + EOS).
5. Unseen validation symbol-binding evaluator rejects memorized wrong symbols.
6. `--adapter-path` CLI parsing, distinct output slugs, and missing-adapter failure check
   for both `audits/bpb_canary.py` and `audits/zero_shot_baseline.py`.
7. `notebooks/colab_runner.ipynb` enforces Drive adapter weight assertion, post-SFT BPB
   re-audit, Tier-1 zero-shot check, and `drive.flush_and_unmount()` strictly BEFORE
   `runtime.unassign()`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from audits.bpb_canary import model_slug, parse_args as bpb_parse_args
from audits.zero_shot_baseline import (
    ALL_BASELINE_TARGETS,
    parse_args as zs_parse_args,
    run_zero_shot_baseline,
)
from scripts.coldstart_sft import (
    _assert_adapter_weights_present,
    build_sft_tokens_and_labels,
    evaluate_val_completions,
)
from scripts.pre1913_coldstart_data import (
    PRE1913_LAWS,
    build_coldstart_examples,
    verify_coldstart_example,
)


def test_coldstart_dataset_size_disjointness_and_zero_structural_priming() -> None:
    train_examples, val_examples = build_coldstart_examples(seed=42)
    assert len(PRE1913_LAWS) == 50
    assert len(train_examples) == 80
    assert len(val_examples) == 20

    train_laws = {r["law_id"] for r in train_examples}
    val_laws = {r["law_id"] for r in val_examples}
    assert len(train_laws) == 40
    assert len(val_laws) == 10
    assert train_laws.isdisjoint(val_laws)

    # Confirm both standard and symbol-swap variants exist for every law.
    assert sum(1 for r in train_examples if not r["symbol_swap"]) == 40
    assert sum(1 for r in train_examples if r["symbol_swap"]) == 40
    assert sum(1 for r in val_examples if not r["symbol_swap"]) == 10
    assert sum(1 for r in val_examples if r["symbol_swap"]) == 10

    # Verify every single example passes all anti-leakage, parsing, dimensional, & numerical checks.
    target_equations_norm = {
        oracle.spec.true_equation.replace(" ", "").replace("**", "^")
        for _, oracle in ALL_BASELINE_TARGETS.values()
    }
    saw_paren_add = False
    saw_rational_denom_add = False
    saw_rational_denom_sub = False

    for rec in (*train_examples, *val_examples):
        verify_coldstart_example(rec)
        eq_norm = rec["equation"].replace(" ", "").replace("**", "^")
        assert eq_norm not in target_equations_norm, (
            f"Cold-start example {rec['id']} overlaps Tier 1-3 target equation {eq_norm!r}"
        )
        if "(1+" in eq_norm:
            saw_paren_add = True
        if "/(" in eq_norm and "+" in eq_norm.split("/(")[1]:
            saw_rational_denom_add = True
        if "/(" in eq_norm and "-" in eq_norm.split("/(")[1]:
            saw_rational_denom_sub = True

    # Ensure parentheses & rational fractions ARE demonstrated via unrelated pre-1913 laws.
    assert saw_paren_add is True
    assert saw_rational_denom_add is True
    assert saw_rational_denom_sub is True


class _CharTokenizer:
    """Minimal deterministic character tokenizer for CPU completion-masking tests."""

    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [1] if add_special_tokens else []
        ids.extend([10 + (ord(ch) % 200) for ch in text])
        return ids


def test_completion_only_loss_masking() -> None:
    tok = _CharTokenizer()
    prompt = "Dynamics Note\nCURRENT_ASSUMPTION:"
    completion = " Force equals mass times acceleration.\nEQUATION: m * acc\nEND"

    enc = build_sft_tokens_and_labels(tok, prompt, completion, max_length=512)
    assert len(enc["input_ids"]) == len(enc["labels"]) == len(enc["attention_mask"])
    p_len = enc["prompt_tokens"]
    c_len = enc["completion_tokens"]

    # Every prompt token is strictly masked (-100); every completion token + EOS is unmasked.
    assert p_len == len(tok.encode(prompt, add_special_tokens=True))
    assert c_len == len(completion) + 1  # completion chars + EOS
    assert all(lbl == -100 for lbl in enc["labels"][:p_len])
    assert enc["labels"][p_len:] == enc["input_ids"][p_len:]
    assert enc["input_ids"][-1] == tok.eos_token_id


def test_val_completion_evaluator_verifies_symbol_binding() -> None:
    _, val_examples = build_coldstart_examples(seed=42)
    perfect_comps = [f"CURRENT_ASSUMPTION:{r['completion']}" for r in val_examples]
    perfect = evaluate_val_completions(val_examples, perfect_comps)
    assert perfect["overall"]["syntax_rate"] == pytest.approx(1.0)
    assert perfect["overall"]["dim_ok_rate"] == pytest.approx(1.0)
    assert perfect["standard"]["syntax_rate"] == pytest.approx(1.0)
    assert perfect["symbol_swap"]["syntax_rate"] == pytest.approx(1.0)

    # Memorized training formula `I * R` MUST fail symbol-binding on unseen val laws.
    leaked_comps = ["CURRENT_ASSUMPTION: Memorized Ohm law.\nEQUATION: I * R\nEND"] * len(val_examples)
    failed = evaluate_val_completions(val_examples, leaked_comps)
    assert failed["overall"]["syntax_rate"] == 0.0
    assert failed["overall"]["dim_ok_rate"] == 0.0


def test_adapter_path_cli_slugs_and_weights_assertion(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "option_b_coldstart" / "adapter"
    adapter_dir.mkdir(parents=True)

    # Missing weights -> fail fast.
    with pytest.raises(FileNotFoundError):
        _assert_adapter_weights_present(adapter_dir)

    # Empty file -> still fail fast.
    weights_file = adapter_dir / "adapter_model.safetensors"
    weights_file.write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        _assert_adapter_weights_present(adapter_dir)

    # Non-empty weights -> passes.
    weights_file.write_bytes(b"dummy-safetensors-bytes")
    assert _assert_adapter_weights_present(adapter_dir) == weights_file

    # CLI flags parse --adapter-path cleanly on both audits.
    bpb_args = bpb_parse_args(["--adapter-path", str(adapter_dir)])
    zs_args = zs_parse_args(["--adapter-path", str(adapter_dir), "--no-few-shot"])
    assert bpb_args.adapter_path == str(adapter_dir)
    assert zs_args.adapter_path == str(adapter_dir)
    assert zs_args.no_few_shot is True

    # Slug distinguishes adapter outputs from raw base outputs.
    base_slug = model_slug("typewriter-ai/typewriter-1913-7B-base")
    adap_slug = model_slug("typewriter-ai/typewriter-1913-7B-base", adapter_path=str(adapter_dir))
    assert adap_slug != base_slug
    assert "__adapter_option_b_coldstart" in adap_slug

    # Zero-shot runner records adapter_path in summary JSON and filenames cleanly.
    out_dir = tmp_path / "zs_out"
    res = run_zero_shot_baseline(
        model_id="typewriter-ai/typewriter-1913-7B-base",
        targets=["hubble"],
        num_samples=4,
        use_few_shot=False,
        output_dir=out_dir,
        adapter_path=str(adapter_dir),
        generator_fn=lambda target_name, prompt, num_samples: [
            "CURRENT_ASSUMPTION: Linear scaling.\nEQUATION: kappa * d\n"
        ] * num_samples,
    )
    summary_path = Path(res["summary_path"])
    assert "__adapter_option_b_coldstart" in summary_path.name
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["adapter_path"] == str(adapter_dir)
    assert summary["use_few_shot"] is False


def test_colab_notebook_phase2c_coldstart_and_flush_before_unassign() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    full_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"] if cell.get("cell_type") == "code"
    )
    assert "phase2c_coldstart" in full_source
    assert "scripts.coldstart_sft" in full_source
    assert "adapter_model.safetensors" in full_source
    assert "--adapter-path" in full_source
    assert "--no-few-shot" in full_source
    assert "audits.bpb_canary" in full_source
    assert "audits.zero_shot_baseline" in full_source
    assert "drive.flush_and_unmount()" in full_source
    assert "runtime.unassign()" in full_source
    # Verify Drive flush strictly precedes runtime.unassign() in Cell 3 finally block.
    flush_idx = full_source.index("drive.flush_and_unmount()")
    unassign_idx = full_source.index("runtime.unassign()")
    assert flush_idx < unassign_idx
