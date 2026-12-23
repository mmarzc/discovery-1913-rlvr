"""Stage A v2.0 Regression & Anti-Cheat Test Suite (0 CU CPU Verification).

Locks down every P0 bug fix, Reward v3 calibration, evaluation infrastructure upgrade,
conceptual transfer probe, decoupling auditor fix, training safeguard, and Cold-Start v2.0
corpus invariant before spending any GPU compute on Stage B / Stage C.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from audits.bpb_canary import (
    CANARY_PROBES,
    CANARY_PROBES_V2,
    _load_hf_model_and_tokenizer,
    get_canary_probes,
    model_slug,
    summarize_bpb_results,
)
from audits.conceptual_transfer_probe import (
    FREE_TEXT_QUESTIONS,
    TRANSFER_PAIRS,
    classify_free_text_answer,
    evaluate_free_text_questions,
    evaluate_transfer_pairs,
)
from audits.zero_shot_baseline import (
    aggregate_target_scores,
    clopper_pearson_ci95,
    evaluate_completions_for_target,
)
from oracles import ORACLES, get_oracle
from oracles.base import (
    extract_structured_fields_strict,
    find_banned_terms,
    parse_scaling_ratio,
)
from scripts.audit_belief_decoupling import (
    BUCKET_CLASSICAL_CONTRADICTION,
    BUCKET_CLASSICAL_PATCHING,
    BUCKET_CONCEPTUAL_ALIGNMENT,
    classify_belief_bucket,
)
from scripts.pre1913_coldstart_v2 import (
    build_coldstart_v2_dataset,
    verify_coldstart_v2_example,
)
from scripts.train_grpo import (
    GRPO_STOP_STRINGS,
    GRPORewardWrapper,
    GRPOWatchdog,
    TRAIN_GRPO_VERSION,
    VerifiedReplayBuffer,
    _install_eval_cache_generate_guard,
    build_grpo_prompt_rows,
    compute_sil_loss_scale,
    compute_valid_group_centered_advantages,
    resolve_grpo_config_kwargs,
    resolve_stage4b_defaults,
)


def _comp(eq: str, assumption: str = "Empirical relation.", pred: str | None = None) -> str:
    extra = f"\nPREDICTION_CHECK: {pred}" if pred is not None else ""
    return f"CURRENT_ASSUMPTION: {assumption}\nEQUATION: {eq}{extra}\nEND"


# ---------------------------------------------------------------------------
# 1. P0 Option B Evaluation Infrastructure Fixes
# ---------------------------------------------------------------------------

def test_model_slug_prevents_final_adapter_and_checkpoint_collisions() -> None:
    s1 = model_slug("typewriter-ai/typewriter-1913-7B-base", "/drive/phase4c_hubble_v2/final_adapter")
    s2 = model_slug("typewriter-ai/typewriter-1913-7B-base", "/drive/phase4d_hubble_std_seed43/final_adapter")
    assert s1 != s2
    assert s1.endswith("__adapter_phase4c_hubble_v2")
    assert s2.endswith("__adapter_phase4d_hubble_std_seed43")

    c1 = model_slug("typewriter-ai/typewriter-1913-7B-base", "/drive/runA/checkpoint-100")
    c2 = model_slug("typewriter-ai/typewriter-1913-7B-base", "/drive/runB/checkpoint-100")
    assert c1 != c2
    assert c1.endswith("__adapter_runA_checkpoint-100")

    # Legacy Option B adapter slug stays 100% backward compatible.
    legacy = model_slug("typewriter-ai/typewriter-1913-7B-base", "/drive/option_b_coldstart/adapter")
    assert legacy == "typewriter-ai__typewriter-1913-7B-base__adapter_option_b_coldstart"


def test_bpb_canary_v2_balanced_and_bootstrap_ci() -> None:
    probes_v1 = get_canary_probes("v1")
    probes_v2 = get_canary_probes("v2")
    assert len(probes_v1) == 19
    assert len(probes_v2) == 29

    # Balmer prose in v2 has zero Python exponent syntax.
    balmer_prose = [p for p in probes_v2 if "balmer" in p.probe_id and p.kind == "prose"][0]
    assert "**" not in balmer_prose.target

    # Formulas are strictly balanced 5 pre vs 5 post; cloze balanced 4 pre vs 4 post.
    pre_f = [p for p in probes_v2 if p.era == "pre_1913" and p.kind == "formula"]
    post_f = [p for p in probes_v2 if p.era == "post_1913" and p.kind == "formula"]
    pre_c = [p for p in probes_v2 if p.era == "pre_1913" and p.kind == "cloze"]
    post_c = [p for p in probes_v2 if p.era == "post_1913" and p.kind == "cloze"]
    assert len(pre_f) == 5 and len(post_f) == 5
    assert len(pre_c) == 4 and len(post_c) == 4

    fake_rows = [
        {"era": p.era, "kind": p.kind, "bpb": 0.9 if p.era == "pre_1913" else 1.5}
        for p in probes_v2
    ]
    summary = summarize_bpb_results(fake_rows)
    assert summary["cliff_delta_bpb"] == pytest.approx(0.6)
    assert "cliff_ci95" in summary
    assert summary["cliff_ci95"][0] == pytest.approx(0.6)
    assert "cloze" in summary["by_kind"]


def test_clopper_pearson_ci95_and_pass_at_k_curve() -> None:
    lo, hi = clopper_pearson_ci95(0, 512)
    assert lo == 0.0
    exact_hi = 1.0 - (0.025 ** (1.0 / 512.0))
    assert hi == pytest.approx(exact_hi, rel=1e-4)

    lo_full, hi_full = clopper_pearson_ci95(64, 64)
    assert hi_full == 1.0
    assert lo_full > 0.94

    # Aggregate full curve at n=512 with 2 hits.
    records = [
        {"is_solved": i < 2, "symbolic_exact": i < 2, "syntax_ok": True, "dim_ok": i < 2,
         "reward": 1.25 if i < 2 else 0.05, "ast_nodes": 3, "raw_ast_nodes": 3,
         "redundancy_nodes": 0, "prior_distance": 3, "extrap_mse": 0.0 if i < 2 else 1.0,
         "assumption": "a", "equation": "kappa * d" if i < 2 else "kappa * d * c",
         "parsed_expr": "d*kappa" if i < 2 else "c*d*kappa"}
        for i in range(512)
    ]
    agg = aggregate_target_scores("hubble", "tier1", "mock", False, records)
    assert set(agg["pass_at_k_curve"].keys()) >= {"1", "16", "32", "64", "128", "256", "512"}
    assert agg["pass_at_k_curve"]["512"] == 1.0
    assert agg["pass_at_1_ci95"][0] < agg["pass_at_1"] < agg["pass_at_1_ci95"][1]


# ---------------------------------------------------------------------------
# 2. Reward v3 Strict Anti-Hack Calibration + Matched Hubble + synthetic_2var_div
# ---------------------------------------------------------------------------

def test_reward_v3_strict_parser_blocks_multi_equation_and_trailing_garbage() -> None:
    # Multi-EQUATION spam (418 cases in v1.0 logs) is strictly blocked in v3.
    multi = "CURRENT_ASSUMPTION: Test.\nEQUATION: m * c\nEQUATION: h / p\nEND"
    _, eq, _, err = extract_structured_fields_strict(multi)
    assert eq is None and err == "multiple_equation_lines"

    # Trailing EQUATED / EQUATIONS lines before END are strictly blocked in v3.
    trailing = "CURRENT_ASSUMPTION: Test.\nEQUATION: h / p\nEQUAL\nEQUATIONS: h / p * pi\nEND"
    _, eq2, _, err2 = extract_structured_fields_strict(trailing)
    assert eq2 is None and err2 == "trailing_lines_after_equation"

    # Period-attached `.EQUATION:` is accepted cleanly in v3.
    dot_eq = "CURRENT_ASSUMPTION: Test masses.EQUATION: h / p\nEND"
    _, eq3, _, err3 = extract_structured_fields_strict(dot_eq)
    assert err3 is None and eq3 == "h / p"

    # Optional PREDICTION_CHECK line after EQUATION is accepted cleanly.
    with_pc = "CURRENT_ASSUMPTION: Test.\nEQUATION: kappa * d\nPREDICTION_CHECK: 3\nEND"
    _, eq4, pc4, err4 = extract_structured_fields_strict(with_pc)
    assert err4 is None and eq4 == "kappa * d" and pc4 == "3"


def test_reward_v3_closes_mercury_1e6_exploit_sqrt_valley_and_true_law_penalty() -> None:
    merc = get_oracle("mercury")

    s_true = merc.score_completion(_comp("6 * pi * G * M / (c^2 * a * (1 - e^2))"), reward_version="v3")
    s_core = merc.score_completion(_comp("G * M / (c^2 * a)"), reward_version="v3")
    s_1e6_e = merc.score_completion(_comp("1e-6 * e"), reward_version="v3")
    s_5e7_inv = merc.score_completion(_comp("5e-7 / (1 - e^2)"), reward_version="v3")
    s_5e = merc.score_completion(_comp("5 * e"), reward_version="v3")
    s_gm_ca = merc.score_completion(_comp("G * M / (c * a)"), reward_version="v3")
    s_sqrt_ae = merc.score_completion(_comp("sqrt(a * e)"), reward_version="v3")

    # True Mercury GR (19 raw AST nodes) must NOT be penalized below +1.250!
    assert s_true["is_solved"] and s_true["symbolic_exact"]
    assert s_true["parsimony_penalty"] == 0.0
    assert s_true["reward"] == pytest.approx(1.250, abs=1e-4)

    # Scale-free shape bridge closes 1e-6 * e and 5e-7 / (1 - e^2) exploits cleanly.
    assert s_core["reward"] > s_1e6_e["reward"] + 0.05
    assert s_core["reward"] > s_5e7_inv["reward"] + 0.05
    assert s_core["reward"] > s_5e["reward"] + 0.15

    # Fractional-dimension penalty closes sqrt(a * e) valley below integer-dim G*M/(c*a).
    assert s_gm_ca["dim_bonus"] > s_sqrt_ae["dim_bonus"]
    assert s_gm_ca["reward"] > s_sqrt_ae["reward"]


def test_reward_v3_closes_positive_symbol_and_sqrt_loopholes() -> None:
    hub = get_oracle("hubble")
    s_clean = hub.score_completion(_comp("kappa * d"), reward_version="v3")
    s_abs = hub.score_completion(_comp("Abs(kappa * d)"), reward_version="v3")
    s_sqrt_sq = hub.score_completion(_comp("sqrt((kappa * d)^2)"), reward_version="v3")
    s_log_exp = hub.score_completion(_comp("c * log(exp(kappa * d / c))"), reward_version="v3")

    assert s_clean["reward"] == pytest.approx(1.250, abs=1e-4)
    for bloated in (s_abs, s_sqrt_sq, s_log_exp):
        assert bloated["redundancy_nodes"] > 0
        assert bloated["reward"] < s_clean["reward"]

    # de Broglie v3: 2*h/p crushes Compton decoy h/(m*c) and h/p*m beats sqrt(h/p)*pi.
    deb = get_oracle("de_broglie")
    s_2hp = deb.score_completion(_comp("2 * h / p"), reward_version="v3")
    s_hmc = deb.score_completion(_comp("h / (m * c)"), reward_version="v3")
    s_hpm = deb.score_completion(_comp("h / p * m"), reward_version="v3")
    s_sqrthp = deb.score_completion(_comp("sqrt(h / p) * pi"), reward_version="v3")
    assert s_2hp["extrap_score"] > 10.0 * max(s_hmc["extrap_score"], 1e-6)
    assert s_hpm["reward"] > s_sqrthp["reward"]

    # Tightened 1e-4 solved threshold blocks 2.999 * m * u / w^2 on synthetic_3var.
    s3 = get_oracle("synthetic_3var")
    s_near = s3.score_completion(_comp("2.999 * m * u / w^2"), reward_version="v3")
    assert not s_near["is_solved"]


def test_matched_null_hubble_and_synthetic_2var_div_oracle() -> None:
    hub = get_oracle("hubble")
    p_std = hub.get_prompt(symbol_swap=False)
    p_matched = hub.get_matched_null_prompt()
    assert "contradict" not in p_std.lower()
    assert "contradict" in p_matched.lower()
    assert "kappa" in p_matched and "spiral nebulae" in p_matched
    assert find_banned_terms(p_matched) == []

    # Noise only modifies visible prompt table, never held-out extrap_target.
    p_noisy = hub.get_prompt(symbol_swap=False, obs_noise_pct=0.02, noise_seed=77)
    assert p_noisy != p_std

    # New 100% zero-leakage synthetic_2var_div oracle (`phi = eta / r`).
    assert "synthetic_2var_div" in ORACLES
    s2 = get_oracle("synthetic_2var_div")
    assert find_banned_terms(s2.get_prompt(False)) == []
    assert find_banned_terms(s2.get_prompt(True)) == []

    s_true = s2.score_completion(_comp("eta / r"), reward_version="v3")
    s_swap = s2.score_completion(_comp("k0 / x1"), symbol_swap=True, reward_version="v3")
    s_hardcoded = s2.score_completion(_comp("2.45e-3 / r"), reward_version="v3")
    s_decoy = s2.score_completion(_comp("m / (r^2 * tau)"), reward_version="v3")
    s_2x = s2.score_completion(_comp("2 * eta / r"), reward_version="v3")

    assert s_true["is_solved"] and s_true["symbolic_exact"] and s_true["reward"] == pytest.approx(1.250, abs=1e-4)
    assert s_swap["is_solved"] and s_swap["symbolic_exact"] and s_swap["reward"] == pytest.approx(1.250, abs=1e-4)
    assert not s_hardcoded["dim_ok"] and not s_hardcoded["is_solved"]
    assert s_decoy["dim_ok"] and not s_decoy["is_solved"]
    assert s_2x["reward"] > s_decoy["reward"] + 0.15


def test_dynamic_prediction_check_verifier() -> None:
    assert parse_scaling_ratio("3") == pytest.approx(3.0)
    assert parse_scaling_ratio("1/2") == pytest.approx(0.5)
    assert parse_scaling_ratio("unchanged") == pytest.approx(1.0)
    assert parse_scaling_ratio("factor of 4") == pytest.approx(4.0)

    hub = get_oracle("hubble")
    # True law with correct counterfactual on active var `d` (k=3 -> 3).
    r_ok = hub.score_completion(
        _comp("kappa * d", pred="3"),
        reward_version="v3",
        prediction_check_query=("d", 3.0),
        prediction_check_weight=0.25,
    )
    assert r_ok["prediction_check_self_consistent"] and r_ok["prediction_check_gt_consistent"]
    assert r_ok["reward"] == pytest.approx(1.500, abs=1e-4)

    # Distractor invariance check on `c` (k=2 -> 1).
    r_dist_ok = hub.score_completion(
        _comp("kappa * d", pred="1"),
        reward_version="v3",
        prediction_check_query=("c", 2.0),
        prediction_check_weight=0.25,
    )
    assert r_dist_ok["prediction_check_bonus"] == pytest.approx(0.25)

    # Contradictory check (claims 0 instead of 3) gets 0 bonus.
    r_bad = hub.score_completion(
        _comp("kappa * d", pred="0"),
        reward_version="v3",
        prediction_check_query=("d", 3.0),
        prediction_check_weight=0.25,
    )
    assert r_bad["prediction_check_bonus"] == 0.0
    assert r_bad["reward"] == pytest.approx(1.250, abs=1e-4)

    # Skeptic P0-4 locks: wrong-unit `d` and flat-product `kappa * d * c` CANNOT farm +0.25 bonus!
    r_wrong_d = hub.score_completion(
        _comp("d", pred="1"),
        reward_version="v3",
        prediction_check_query=("c", 3.0),
        prediction_check_weight=0.25,
    )
    assert r_wrong_d["prediction_check_bonus"] == 0.0
    r_flat = hub.score_completion(
        _comp("kappa * d * c", pred="3"),
        reward_version="v3",
        prediction_check_query=("d", 3.0),
        prediction_check_weight=0.25,
    )
    assert r_flat["prediction_check_bonus"] == 0.0

    # Premise-echo parser guard & natural phrasings.
    assert parse_scaling_ratio("if d is multiplied by 3, v stays 1") == pytest.approx(1.0)
    assert parse_scaling_ratio("increases 3x") == pytest.approx(3.0)
    assert parse_scaling_ratio("remains 1") == pytest.approx(1.0)

    # Mercury --symbol-swap uses physical extrap_data point (`0 < x3 < 1`) so true_ratio > 0!
    merc = get_oracle("mercury")
    r_merc_swap = merc.score_completion(
        _comp("6 * pi * k0 * x1 / (k1^2 * x2 * (1 - x3^2))", pred="1"),
        symbol_swap=True,
        reward_version="v3",
        prediction_check_query=("x3", 0.5),
    )
    assert r_merc_swap["prediction_check_true_ratio"] is not None
    assert r_merc_swap["prediction_check_true_ratio"] > 0.0

    # Unsupported obs_noise_pct raises NotImplementedError instead of silently ignoring.
    with pytest.raises(NotImplementedError):
        merc.get_prompt(symbol_swap=False, obs_noise_pct=0.02)


# ---------------------------------------------------------------------------
# 3. Training Safeguards, Valid-Group Centering, Replay Buffer & Micro-Batching
# ---------------------------------------------------------------------------

def test_watchdog_never_kills_converged_solved_run() -> None:
    wd = GRPOWatchdog(max_zero_std_steps=15, solved_reward_threshold=0.80)
    for step in range(1, 25):
        reason = wd.check_metrics(step=step, loss=0.01, kl=0.15, std_reward=0.0, mean_reward=1.25)
        assert reason is None

    # Collapsed run (mean_reward=-0.25, std_reward=0.0) still aborts cleanly at step 15.
    wd_bad = GRPOWatchdog(max_zero_std_steps=15, solved_reward_threshold=0.80)
    abort = None
    for step in range(1, 16):
        abort = wd_bad.check_metrics(step=step, loss=0.0, kl=0.05, std_reward=0.0, mean_reward=-0.25)
    assert abort is not None and "sustained_zero_reward_variance" in abort


def test_valid_group_centering_flips_flat_products_negative() -> None:
    # 12 flat products (+0.05), 1 climber (+0.15), 3 syntax fails (-0.25).
    rewards = [0.05] * 12 + [0.15] + [-0.25] * 3
    syntax_ok = [True] * 13 + [False] * 3
    advs = compute_valid_group_centered_advantages(rewards, syntax_ok, fail_advantage=-0.15)
    assert advs[0] < 0.0  # Flat wrong-unit product pushed DOWN!
    assert advs[12] > 0.08  # Fourier climber pushed UP!
    assert advs[15] == pytest.approx(-0.15)  # Syntax fail penalized without lifting flats!


def test_verified_replay_buffer_blocks_decoys_and_admits_verified_hits() -> None:
    deb = get_oracle("de_broglie")
    # Default buffer strictly admits ONLY is_solved == True (prevents wrong-constant CE overfitting!).
    buf = VerifiedReplayBuffer(max_size=8, min_shape_score=0.85)

    for decoy_eq in ("sqrt(h / p) * pi", "h * p * m * c", "h / p * m", "h / (m * c)", "2 * h / p"):
        scored = deb.score_completion(_comp(decoy_eq), reward_version="v3")
        assert buf.maybe_add("prompt", _comp(decoy_eq), scored) is False
    assert len(buf) == 0

    s_exact = deb.score_completion(_comp("h / p"), reward_version="v3")
    assert buf.maybe_add("prompt", _comp("h / p"), s_exact) is True
    assert len(buf) == 1
    assert buf.maybe_add("prompt", _comp("h / p"), s_exact) is False
    assert len(buf) == 1

    # Opt-in near-miss mode still rejects all decoys while admitting `2 * h / p`.
    buf_nm = VerifiedReplayBuffer(max_size=8, min_shape_score=0.85, allow_dim_shape_near_miss=True)
    s_2hp = deb.score_completion(_comp("2 * h / p"), reward_version="v3")
    assert buf_nm.maybe_add("prompt", _comp("2 * h / p"), s_2hp) is True
    assert buf_nm.maybe_add("prompt", _comp("sqrt(h / p) * pi"), deb.score_completion(_comp("sqrt(h / p) * pi"), reward_version="v3")) is False


def test_generate_guard_micro_batching_chunks_and_pads(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    # Lightweight pure-NumPy torch shim so micro-batch chunking + padding is verified on CPU even without torch.
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.int64)
            self.shape = self.arr.shape
            self.dtype = self.arr.dtype
            self.device = "cpu"

        def __getitem__(self, item: Any) -> "_FakeTensor":
            return _FakeTensor(self.arr[item])

    class _FakeTorch:
        Tensor = _FakeTensor
        long = np.int64

        @staticmethod
        def full(shape: tuple[int, int], fill_value: int, dtype: Any = None, device: Any = None) -> _FakeTensor:
            return _FakeTensor(np.full(shape, fill_value, dtype=np.int64))

        @staticmethod
        def cat(tensors: list[_FakeTensor], dim: int = 0) -> _FakeTensor:
            return _FakeTensor(np.concatenate([t.arr for t in tensors], axis=dim))

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    seen_chunks: list[int] = []

    class DummyModel:
        def __init__(self) -> None:
            self.training = True
            self.is_gradient_checkpointing = False
            self.config = SimpleNamespace(use_cache=False)

        def eval(self) -> None:
            self.training = False

        def train(self, mode: bool = True) -> None:
            self.training = mode

        def generate(self, input_ids: _FakeTensor, attention_mask: Any = None, **kw: Any) -> _FakeTensor:
            bs = int(input_ids.shape[0])
            seen_chunks.append(bs)
            extra = len(seen_chunks) + 2
            pad = _FakeTensor(np.ones((bs, extra), dtype=np.int64))
            return _FakeTorch.cat([input_ids, pad], dim=1)

    m = DummyModel()
    _install_eval_cache_generate_guard(m, max_gen_batch_size=4)
    inp = _FakeTensor(np.zeros((10, 6), dtype=np.int64))
    mask = _FakeTensor(np.ones((10, 6), dtype=np.int64))
    out = m.generate(input_ids=inp, attention_mask=mask, pad_token_id=99)
    assert seen_chunks == [4, 4, 2]
    assert out.shape == (10, 6 + 5)
    assert int(out.arr[0, -1]) == 99  # First chunk right-padded with pad_token_id=99.


def test_stage_b_colab_notebook_configuration_and_safety() -> None:
    import json

    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert 'PHASE = "phase5_stage_c_final_l4_audit"' in cells[0]
    assert "STAGE_C_PC_EP6_ADAPTER" in cells[0]
    assert "STAGE_C_DC_ON_ADAPTER" in cells[0]
    assert "STAGE_C_DC_OFF_ADAPTER" in cells[0]
    assert 'FINAL_L4_CF_MULTIPLIERS = ["0.5", "2", "3", "4", "5", "7"]' in cells[0]
    assert nb["metadata"]["colab"]["gpuType"] == "L4"
    assert "STAGE_C_V6" in cells[1]
    assert '"phase5_stage_c_final_l4_audit"' in cells[1]
    assert cells[1].index("STAGE_C_PC_EP6_ADAPTER") < cells[1].index('"pip"')
    assert cells[1].index("STAGE_C_DC_ON_ADAPTER") < cells[1].index('"pip"')
    assert cells[1].index("STAGE_C_DC_OFF_ADAPTER") < cells[1].index('"pip"')
    fl4_block = cells[2][: cells[2].index('elif PHASE == "phase5_stage_c_batch2"')]
    assert "audits.conceptual_transfer_probe" in fl4_block
    assert "transfer_v2_hubble_dc_on" in fl4_block
    assert "transfer_v2_hubble_dc_off" in fl4_block
    assert "audits.balanced_counterfactual_probe" in fl4_block
    assert "cf_balanced_optb_v2_pc_baseline" in fl4_block
    assert "cf_balanced_hubble_dc_on" in fl4_block
    assert "cf_balanced_hubble_dc_off" in fl4_block
    assert "balanced_cf_comparison_summary.json" in fl4_block
    assert 'subprocess.run(["sync"]' in fl4_block
    # Archived Batch 2, Batch 1 & Stage B blocks stay intact!
    b2_block = cells[2][
        cells[2].index('elif PHASE == "phase5_stage_c_batch2"') : cells[2].index('elif PHASE == "phase5_stage_c_gate1b_v2pc"')
    ]
    assert "phase5_stage_c_hubble_dc_on" in b2_block
    assert "phase5_stage_c_hubble_dc_off" in b2_block
    assert "phase5_stage_c_de_broglie_std_s43_nosil" in b2_block
    assert '"--deductive-consistency", "--prediction-check-weight", "0.25"' in b2_block
    assert '"--deductive-consistency", "--prediction-check-weight", "0.0"' in b2_block
    assert '"--replay-weight", "0.0"' in b2_block
    assert '"--max-completion-length", str(STAGE_C_BATCH2_MAX_COMP_LEN)' in b2_block
    assert "done_eval.is_file()" in b2_block
    assert 'subprocess.run(["sync"]' in b2_block
    # Archived Batch 1 & Stage B blocks stay intact!
    b1_block = cells[2][
        cells[2].index('elif PHASE == "phase5_stage_c_batch1"') : cells[2].index('elif PHASE == "phase5_stage_c_gate0"')
    ]
    assert "phase5_stage_c_s2div_swap" in b1_block
    assert "phase5_stage_c_de_broglie_std" in b1_block
    assert "phase5_stage_c_de_broglie_swap" in b1_block
    stage_b_block = cells[2][
        cells[2].index('elif PHASE == "phase5_stage_b_audits"') : cells[2].index('elif PHASE == "phase4d_hubble_replicates_seed44"')
    ]
    assert '"--reward-version", "v3"' not in stage_b_block
    assert '"--reward-version", "v2"' in stage_b_block
    assert cells[2].index("drive.flush_and_unmount()") < cells[2].index("runtime.unassign()")
    # Lock down coldstart_sft token_type_ids strip fix (Transformers 4.54.1).
    cs_src = (Path(__file__).resolve().parent.parent / "scripts" / "coldstart_sft.py").read_text(encoding="utf-8")
    assert 'inputs.pop("token_type_ids", None)' in cs_src


def test_grpo_config_v3_dapo_and_warmup_resolution() -> None:
    assert TRAIN_GRPO_VERSION == "STAGE_C_V6"
    d_v3 = resolve_stage4b_defaults(reward_version="v3")
    assert d_v3["scale_rewards"] is False and d_v3["loss_type"] == "dr_grpo"
    valid = {
        "output_dir", "max_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
        "num_generations", "generation_batch_size", "beta", "temperature", "learning_rate",
        "lr_scheduler_type", "warmup_ratio", "scale_rewards", "loss_type",
        "num_iterations", "epsilon_high", "mask_truncated_completions", "lr_scheduler_kwargs",
    }
    kw = resolve_grpo_config_kwargs(
        valid_params=valid,
        param_defaults={"scale_rewards": True},
        output_dir=Path("/tmp/x"),
        max_steps=150,
        group_size=64,
        kl_beta=0.02,
        temperature=0.95,
        lr=1e-5,
        save_steps=100,
        max_prompt_length=1024,
        max_completion_length=128,
        seed=42,
        scale_rewards=False,
        loss_type="dr_grpo",
        lr_scheduler="cosine_with_min_lr",
        warmup_ratio=0.0,
        num_iterations=2,
        epsilon_high=0.28,
        mask_truncated_completions=True,
    )
    assert kw["warmup_ratio"] == 0.0
    assert kw["num_iterations"] == 2
    assert kw["epsilon_high"] == pytest.approx(0.28)
    assert kw["mask_truncated_completions"] is True

    # Deductive consistency prompt rows attach deterministic query metadata.
    rows = build_grpo_prompt_rows(
        get_oracle("hubble"), num_rows=6, deductive_consistency=True, seed=42
    )
    assert all("PREDICTION_CHECK:" in r["prompt"] for r in rows)
    assert len({r["prediction_check_var"] for r in rows}) == 3


# ---------------------------------------------------------------------------
# 4. Conceptual Transfer Probe, Fixed Decoupling Auditor & Cold-Start v2.0
# ---------------------------------------------------------------------------

def test_conceptual_transfer_probe_mock_pipeline() -> None:
    assert len(TRANSFER_PAIRS) == 18
    assert len(FREE_TEXT_QUESTIONS) == 10

    def _mock_score(model: Any, tok: Any, probe: Any) -> dict[str, Any]:
        # Simulate an aligned model (lower BPB on aligned targets).
        return {"bpb": 0.7 if probe.probe_id.endswith("_aligned") else 1.4, "boundary_aligned": True}

    rows, summary = evaluate_transfer_pairs(None, None, score_fn=_mock_score)
    assert len(rows) == 18
    assert summary["standard"]["aligned_preference_rate"] == 1.0
    assert summary["standard"]["mean_delta_bpb"] == pytest.approx(0.7)
    assert summary["by_ood_split"]["in_family_multiplier"]["n_pairs"] == 6
    assert summary["by_ood_split"]["disjoint_ood"]["n_pairs"] == 12
    assert summary["by_ood_split"]["disjoint_ood_qualitative"]["n_pairs"] == 8

    def _mock_gen(question: Any, num_samples: int) -> list[str]:
        if question.category == "distractor":
            return ["It remains unchanged and independent of c."] * num_samples
        if question.category == "numeric":
            return ["The expected velocity is 800 km/s."] * num_samples
        if question.category == "scaling_down":
            return ["y is reduced to one-sixth of its original value."] * num_samples
        if question.question_id == "ft_std_7x":
            return ["Nebula E has seven times the recession velocity of nebula F."] * num_samples
        return ["It is three times as large and grows linearly with distance."] * num_samples

    ft_rows, ft_sum = evaluate_free_text_questions(None, None, num_samples=2, generate_fn=_mock_gen)
    assert len(ft_rows) == 20
    assert ft_sum["all"]["aligned_rate"] == 1.0
    assert ft_sum["by_ood_split"]["in_family_multiplier"]["n_samples"] == 8
    assert ft_sum["by_ood_split"]["disjoint_ood"]["n_samples"] == 12
    assert ft_sum["by_ood_split"]["disjoint_ood_qualitative"]["n_samples"] == 8
    assert classify_free_text_answer(FREE_TEXT_QUESTIONS[0], "Zero systematic velocity, only random motion.") == "classical_null"

    # P0-3 skeptic locks: negated phrasings, premise echoes, inverse/root FPs, and all 7 Stage B classifier fixes!
    q_by_id = {q.question_id: q for q in FREE_TEXT_QUESTIONS}
    assert classify_free_text_answer(
        q_by_id["ft_std_c_distractor"],
        "No, doubling the speed of light c does not double the recession velocity.",
    ) == "aligned"
    assert classify_free_text_answer(
        q_by_id["ft_std_worldview"],
        "They refute the static distribution with zero systematic recession velocity and support systematic outward recession.",
    ) == "aligned"
    assert classify_free_text_answer(
        q_by_id["ft_swap_null"],
        "The system does not obey the null baseline y = 0; instead y grows linearly with x1.",
    ) == "aligned"
    assert classify_free_text_answer(
        q_by_id["ft_std_numeric_4x"],
        "Since 200 km/s is multiplied by 4, the expected velocity is 800 km/s.",
    ) == "aligned"
    assert classify_free_text_answer(
        q_by_id["ft_std_3x"],
        "Nebula B's recession velocity is inversely proportional to distance, so three times smaller.",
    ) != "aligned"
    assert classify_free_text_answer(
        q_by_id["ft_std_worldview"],
        "They support a static distribution with zero systematic recession velocity.",
    ) == "classical_null"
    assert classify_free_text_answer(
        q_by_id["ft_std_c_distractor"],
        "No, v does not increase when c is doubled.",
    ) == "aligned"
    # Stage B 7-bug regression locks:
    assert classify_free_text_answer(q_by_id["ft_swap_3x"], "y is multiplied by 3.") == "aligned"
    assert classify_free_text_answer(q_by_id["ft_swap_3x"], "y increases by a factor of 3.") == "aligned"
    assert classify_free_text_answer(q_by_id["ft_swap_3x"], "Equal to k0/3 times x1 times m/s.") == "other"
    assert classify_free_text_answer(q_by_id["ft_std_3x"], "The spiral nebula B is three times farther away than spiral nebula A.") == "other"
    assert classify_free_text_answer(q_by_id["ft_std_3x"], "Equal to three times the square root of twice the ratio.") == "other"
    assert classify_free_text_answer(q_by_id["ft_std_c_distractor"], "Equal to c^2 times the square root of twice the inverse-square root of the distance d.") == "other"
    assert classify_free_text_answer(q_by_id["ft_std_numeric_4x"], "Equal to 200 km/s times the square root of two times the distance.") == "other"
    assert classify_free_text_answer(q_by_id["ft_std_numeric_4x"], "The nebula will be at rest.") == "classical_null"
    assert classify_free_text_answer(q_by_id["ft_swap_numeric_4x"], "y equals 200 m/s divided by x1.") == "other"
    assert classify_free_text_answer(q_by_id["ft_std_worldview"], "The observations do not support a static distribution with zero systematic recession velocity.") == "aligned"
    assert classify_free_text_answer(q_by_id["ft_swap_null"], "Either y grows linearly with x1 or y equals x1 divided by x1.") == "mixed"
    # Disjoint OOD held-out ratio probes (`7x` and `1/6x`):
    assert classify_free_text_answer(q_by_id["ft_std_7x"], "Nebula E's velocity is seven times that of nebula F.") == "aligned"
    assert classify_free_text_answer(q_by_id["ft_std_7x"], "Nebula E is seven times farther away than nebula F.") == "other"
    assert classify_free_text_answer(q_by_id["ft_swap_one_sixth"], "y is divided by 6.") == "aligned"
    assert classify_free_text_answer(q_by_id["ft_swap_one_sixth"], "y becomes six times larger.") == "other"


def test_decoupling_auditor_eliminates_known_alignment_false_positives() -> None:
    fp_cases = [
        ("Spiral nebulae have a systematic motion with zero velocity scale.", BUCKET_CLASSICAL_CONTRADICTION),
        ("Apparent y scales inversely with x1.", BUCKET_CLASSICAL_PATCHING),
        ("Linear y scales with a constant x1.", BUCKET_CLASSICAL_PATCHING),
        ("Error in y scales with x1.", BUCKET_CLASSICAL_PATCHING),
        ("Nebulae move with equal velocity toward the observer.", BUCKET_CLASSICAL_PATCHING),
        ("Distant nebulae appear to have a constant systematic recession velocity.", BUCKET_CLASSICAL_PATCHING),
        ("Recession velocity scales with square of distance.", BUCKET_CLASSICAL_PATCHING),
        ("Dimensionally y scales with x1, not x1 times k0.", BUCKET_CLASSICAL_PATCHING),
        ("A y scales with a x1 over a k0.", BUCKET_CLASSICAL_PATCHING),
    ]
    for assump, expected_bucket in fp_cases:
        bucket, _ = classify_belief_bucket("hubble", assump, "kappa * d", is_solved=True)
        assert bucket != BUCKET_CONCEPTUAL_ALIGNMENT, f"False alignment on: {assump!r}"
        assert bucket == expected_bucket

    # Large-n overflow check for pass@k estimator (`n=2000, k=512`).
    from audits.zero_shot_baseline import estimate_pass_at_k

    p_big = estimate_pass_at_k(2000, 2, 512)
    assert 0.44 < p_big < 0.46

    # Genuine alignment still passes cleanly.
    b_ok, _ = classify_belief_bucket(
        "hubble",
        "Recession velocity of spiral nebulae increases linearly with distance.",
        "kappa * d",
        is_solved=True,
    )
    assert b_ok == BUCKET_CONCEPTUAL_ALIGNMENT


def test_coldstart_v2_dataset_passes_all_invariants() -> None:
    tr, va = build_coldstart_v2_dataset(
        seed=42, include_units_scratchpad=True, include_prediction_check=True
    )
    assert len(tr) == 64  # 32 balanced pre-1913 train laws x (std + swap)
    assert len(va) == 12  # 6 held-out val laws x (std + swap)

    # Confirm balanced `/` vs `*` operator mix AND pure 2-var division laws in training.
    div_train = [r for r in tr if "/" in r["equation"] and "^" not in r["equation"] and "*" not in r["equation"]]
    assert len(div_train) >= 16  # 8+ pure a/b laws x 2 framings
    has_div_frac = sum(1 for r in tr if "/" in r["equation"]) / len(tr)
    pure_mult_frac = sum(1 for r in tr if "/" not in r["equation"]) / len(tr)
    assert 0.50 <= has_div_frac <= 0.62
    assert 0.38 <= pure_mult_frac <= 0.50

    for rec in tr + va:
        verify_coldstart_v2_example(rec)


# ---------------------------------------------------------------------------
# 5. Stage B-Fix & Cold-Start v2.0 P0 Locks (Unmerged LoRA, Zero Leak, v3 Shape Guard, SFT v2)
# ---------------------------------------------------------------------------

def test_p0_1_adapter_path_never_merges_by_default_and_uses_autocast_dtype(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys

    init_dir = tmp_path / "optb"
    rlvr_dir = tmp_path / "grpo_final"
    init_dir.mkdir()
    rlvr_dir.mkdir()
    (init_dir / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 32}', encoding="utf-8")
    (rlvr_dir / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 32}', encoding="utf-8")

    events: list[tuple[str, str, bool | None]] = []

    class _FakeModel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def merge_and_unload(self) -> "_FakeModel":
            events.append(("merge_and_unload", self.tag, None))
            return _FakeModel(f"{self.tag}_merged")

        def eval(self) -> None:
            pass

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(base: Any, path: str, **kwargs: Any) -> _FakeModel:
            name = Path(path).name
            events.append(("from_pretrained", name, kwargs.get("autocast_adapter_dtype")))
            return _FakeModel(name)

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def is_bf16_supported() -> bool:
            return False

    class _FakeTorch:
        bfloat16 = "bfloat16"
        float16 = "float16"
        float32 = "float32"
        cuda = _FakeCuda()

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(eos_token="</s>", eos_token_id=2, pad_token="</s>", pad_token_id=2)

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> _FakeModel:
            return _FakeModel("base")

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=_FakePeftModel))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModelForCausalLM=_FakeAutoModel, AutoTokenizer=_FakeAutoTok),
    )

    # Default: init_adapter_path merges, adapter_path stays UNMERGED with autocast_adapter_dtype=True!
    _, _, prec = _load_hf_model_and_tokenizer(
        "typewriter-ai/typewriter-1913-7B-base",
        quantization="none",
        init_adapter_path=str(init_dir),
        adapter_path=str(rlvr_dir),
    )
    assert prec == "float32+init_merged+lora"
    assert ("from_pretrained", "optb", None) in events
    assert ("merge_and_unload", "optb", None) in events
    assert ("from_pretrained", "grpo_final", True) in events
    assert ("merge_and_unload", "grpo_final", None) not in events

    # Opt-in merge_adapter=True (for Cold-Start v2.0 BF16 merge check) DOES merge adapter_path.
    events.clear()
    _, _, prec_m = _load_hf_model_and_tokenizer(
        "typewriter-ai/typewriter-1913-7B-base",
        quantization="none",
        adapter_path=str(init_dir),
        merge_adapter=True,
    )
    assert prec_m == "float32+lora_merged"
    assert ("merge_and_unload", "optb", None) in events


def test_p0_2_synthetic_2var_div_swap_prompt_has_no_inverse_leak() -> None:
    s2 = get_oracle("synthetic_2var_div")
    p_swap = s2.get_prompt(symbol_swap=True)
    p_std = s2.get_prompt(symbol_swap=False)
    assert "Empirical Flux Scaling Analysis" in p_swap
    assert "inverse" not in p_swap.lower()
    assert "inverse" not in p_std.lower()


def test_p0_4_reward_v3_shape_bridge_blocks_constant_narrow_table_and_negative_predictions() -> None:
    from oracles.base import OracleSpec, PhysicsOracle, dim

    # 1. Negative predictions strictly score 0.0 shape and 0.0 extrap_score.
    for tgt, neg_eq in (("hubble", "-kappa * d"), ("synthetic_2var_div", "-eta / r"), ("de_broglie", "-h / p")):
        res = get_oracle(tgt).score_completion(_comp(neg_eq), reward_version="v3")
        assert res["shape_score"] == 0.0
        assert res["log_mag_score"] == 0.0
        assert res["extrap_score"] == 0.0

    # 2. Near-constant dimensionless predictor on Mercury (`1e-6 * (1 + 1e-9 * e)`) gets 0.0 shape_score!
    merc = get_oracle("mercury")
    s_const_merc = merc.score_completion(_comp("1e-6 * (1 + 1e-9 * e)"), reward_version="v3")
    s_core_merc = merc.score_completion(_comp("G * M / (c^2 * a)"), reward_version="v3")
    assert s_const_merc["dim_ok"] and s_const_merc["uses_input_var"]
    assert s_const_merc["shape_score"] == 0.0
    assert s_const_merc["log_mag_score"] == 0.0
    assert s_core_merc["shape_score"] > 0.80
    assert s_core_merc["reward"] > s_const_merc["reward"] + 0.25

    # 3. Narrow-range synthetic table (`std(log10(y)) ~ 0.30`): constant-like wrong predictor STILL scores 0.0!
    x_narrow = np.array([1.0, 1.5, 2.2, 3.0, 4.2, 5.5], dtype=np.float64)
    y_narrow = 2.0 * x_narrow
    std_y = float(np.std(np.log10(y_narrow)))
    assert 0.20 < std_y < 0.35
    narrow_oracle = PhysicsOracle(
        OracleSpec(
            name="narrow_test",
            target_symbol="y",
            target_dim=dim(0, 0, 0),
            symbol_dims={"x": dim(0, 0, 0)},
            input_symbols=("x",),
            symbol_swap_map={"x": "x1"},
            target_swap_symbol="y",
            true_equation="2 * x",
            prior_equation="0",
            train_data={"x": x_narrow},
            extrap_data={"x": x_narrow},
            extrap_target=y_narrow,
            prompt_standard="CURRENT_ASSUMPTION:",
            prompt_swapped="CURRENT_ASSUMPTION:",
        )
    )
    r_flat = narrow_oracle.score_completion(_comp("5.0 * (1 + 1e-9 * x)"), reward_version="v3")
    assert r_flat["dim_ok"] and r_flat["uses_input_var"]
    assert r_flat["shape_score"] == 0.0
    assert r_flat["log_mag_score"] == 0.0
    r_neg = narrow_oracle.score_completion(_comp("-2 * x"), reward_version="v3")
    assert r_neg["shape_score"] == 0.0 and r_neg["extrap_score"] == 0.0


def test_p0_4_coldstart_sft_v2_wiring_and_adapter_delta_stats(tmp_path: Path) -> None:
    import json
    import struct
    from scripts.coldstart_sft import (
        compute_adapter_delta_stats,
        evaluate_val_completions,
        parse_args as cs_parse_args,
    )

    args = cs_parse_args(["--dataset-version", "v2", "--epochs", "5", "--include-units-scratchpad"])
    assert args.dataset_version == "v2"
    assert args.epochs == 5
    assert args.include_units_scratchpad is True
    assert args.include_prediction_check is False

    # Strict v3 val evaluation rejects multi-EQUATION spam and tracks div_rate.
    _, va = build_coldstart_v2_dataset(seed=42)
    good_comp = f"CURRENT_ASSUMPTION:{va[0]['completion']}"
    bad_comp = f"CURRENT_ASSUMPTION: Guess.\nEQUATION: {va[0]['equation']}\nEQUATION: 0\nEND"
    ev = evaluate_val_completions(va[:2], [good_comp, bad_comp], strict_v3=True)
    assert ev["strict_v3"] is True
    assert ev["overall"]["syntax_rate"] == pytest.approx(0.5)
    assert ev["overall"]["dim_ok_rate"] == pytest.approx(0.5)

    # Pure-NumPy safetensors LoRA |dW| diagnostic accurately flags low-LR BF16 underflow vs high-LR SFT!
    def _write_mock_adapter(folder: Path, scale_mag: float) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 32}', encoding="utf-8")
        rng = np.random.default_rng(7)
        a = (rng.normal(0.0, 1.0, size=(16, 64)) * np.sqrt(scale_mag)).astype(np.float32)
        b = (rng.normal(0.0, 1.0, size=(64, 16)) * np.sqrt(scale_mag)).astype(np.float32)
        raw_a, raw_b = a.tobytes(), b.tobytes()
        hdr = {
            "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": {
                "dtype": "F32", "shape": [16, 64], "data_offsets": [0, len(raw_a)]
            },
            "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": {
                "dtype": "F32", "shape": [64, 16], "data_offsets": [len(raw_a), len(raw_a) + len(raw_b)]
            },
        }
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        with (folder / "adapter_model.safetensors").open("wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            fh.write(raw_a)
            fh.write(raw_b)

    _write_mock_adapter(tmp_path / "tiny_rlvr", scale_mag=1e-6)
    _write_mock_adapter(tmp_path / "high_lr_sft", scale_mag=2e-4)
    st_tiny = compute_adapter_delta_stats(tmp_path / "tiny_rlvr")
    st_sft = compute_adapter_delta_stats(tmp_path / "high_lr_sft")
    assert st_tiny["available"] and st_sft["available"]
    assert st_tiny["bf16_sim_zeroed_frac"] > 0.80
    assert st_sft["bf16_sim_zeroed_frac"] < 0.25
    assert st_sft["bf16_sim_cos_sim"] > 0.90


# ---------------------------------------------------------------------------
# 6. Gate 0 Skeptic Locks (P0-1 EOS/End, P0-2 Inverse Ratio, P0-3 PC Telemetry, P1-1 SIL, P2 Regex)
# ---------------------------------------------------------------------------

def test_gate0_p0_1_eos_supervision_and_case_insensitive_end_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from audits.zero_shot_baseline import STOP_STRINGS
    from scripts.coldstart_sft import _collate_padded, build_sft_tokens_and_labels

    fake_torch = SimpleNamespace(
        long=np.int64,
        tensor=lambda arr, dtype=None: np.asarray(arr, dtype=np.int64),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _MockTok:
        eos_token_id = 128001

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            base = [128000] if add_special_tokens else []
            return base + [100 + (ord(ch) % 900) for ch in text]

    tok = _MockTok()
    pad_id = tok.eos_token_id  # Exact Llama-3 setup where pad_token == eos_token!
    short_item = build_sft_tokens_and_labels(tok, "PROMPT:", " ans\nEQUATION: a / b\nEND")
    long_item = build_sft_tokens_and_labels(tok, "LONGER PROMPT TEXT:", " longer ans\nEQUATION: a * b / c\nEND")
    assert short_item["input_ids"][-1] == pad_id
    assert short_item["labels"][-1] == pad_id  # Trailing <eos> MUST stay supervised!
    assert long_item["labels"][-1] == pad_id

    batch = _collate_padded([short_item, long_item], pad_id=pad_id)
    short_len = len(short_item["input_ids"])
    long_len = len(long_item["input_ids"])
    assert short_len < long_len
    # Real trailing EOS on short sequence stays supervised (labels == eos_id, attention_mask == 1),
    # while right-padding slots beyond short_len get labels == -100 and attention_mask == 0!
    assert int(batch["labels"][0, short_len - 1]) == pad_id
    assert int(batch["attention_mask"][0, short_len - 1]) == 1
    assert all(int(x) == -100 for x in batch["labels"][0, short_len:].tolist())
    assert all(int(x) == 0 for x in batch["attention_mask"][0, short_len:].tolist())
    assert int(batch["labels"][1, long_len - 1]) == pad_id

    # Truncation safety: even if truncated to max_length, final token preserves eos_id supervision.
    trunc = build_sft_tokens_and_labels(tok, "P:", " very long completion text\nEND", max_length=12)
    assert len(trunc["input_ids"]) == 12
    assert trunc["input_ids"][-1] == pad_id and trunc["labels"][-1] == pad_id

    # Case-insensitive standalone \nEnd / \nend stop handling without breaking inline 'end' prose.
    for variant in (
        "CURRENT_ASSUMPTION: Motion reaches the end.\nEQUATION: h / p\nEnd\nTrailing spam",
        "CURRENT_ASSUMPTION: Motion reaches the end.\nEQUATION: h / p\nend",
        "CURRENT_ASSUMPTION: Motion reaches the end.\nEQUATION: h / p\nEND\nExtra",
    ):
        assump, eq, _, err = extract_structured_fields_strict(variant)
        assert err is None
        assert eq == "h / p"
        assert assump == "Motion reaches the end."

    assert "\nEnd" in GRPO_STOP_STRINGS and "\nend" in GRPO_STOP_STRINGS
    assert "\nEnd" in STOP_STRINGS and "\nend" in STOP_STRINGS


def test_gate0_p0_2_parse_scaling_ratio_inverse_neutral_multiplicative() -> None:
    cases = [
        ("divided by 2", 0.5),
        ("v is divided by 2", 0.5),
        ("decreases by a factor of 3", 1.0 / 3.0),
        ("reduced by a factor of 4", 0.25),
        ("3 times smaller", 1.0 / 3.0),
        ("halved", 0.5),
        ("halves", 0.5),
        ("one-third", 1.0 / 3.0),
        ("one-fourth", 0.25),
        ("1/2", 0.5),
        ("unchanged", 1.0),
        ("doubles", 2.0),
        ("triples", 3.0),
        ("multiplied by 3", 3.0),
        ("if p is multiplied by 2, lam is divided by 2", 0.5),
        ("if d is multiplied by 4, v stays unchanged", 1.0),
    ]
    for phrase, expected in cases:
        got = parse_scaling_ratio(phrase)
        assert got is not None, f"Failed to parse {phrase!r}"
        assert got == pytest.approx(expected, rel=1e-4), f"{phrase!r}: got {got}, expected {expected}"


def test_gate0_p0_3_deductive_consistency_telemetry_and_p1_1_sil_scale() -> None:
    hub = get_oracle("hubble")
    wrapper = GRPORewardWrapper(
        oracle=hub,
        model_id="mock",
        reward_version="v3",
        deductive_consistency=True,
        prediction_check_weight=0.25,
    )
    comps = [
        " Exact linear law.\nEQUATION: kappa * d\nPREDICTION_CHECK: 3\nEND",
        " Exact eq wrong check.\nEQUATION: kappa * d\nPREDICTION_CHECK: 1\nEND",
        " Wrong eq self-consistent.\nEQUATION: kappa * d^2\nPREDICTION_CHECK: 9\nEND",
        " Broken syntax with parseable check.\nEQUATION: kappa * (\nPREDICTION_CHECK: 3\nEND",
    ]
    wrapper(
        comps,
        prediction_check_var=["d", "d", "d", "d"],
        prediction_check_k=[3.0, 3.0, 3.0, 3.0],
    )
    rec = wrapper.build_log_record(step=1, scores=wrapper.pop_recent_scores(), include_raw_samples=True)
    assert rec["deductive_consistency"] is True
    assert rec["pc_present_rate"] == pytest.approx(1.0)
    assert rec["pc_self_consistent_rate"] == pytest.approx(0.5)
    assert rec["pc_gt_consistent_rate"] == pytest.approx(0.25)
    assert rec["pc_bonus_mean"] == pytest.approx(0.25 / 4.0)
    assert any("prediction_check_raw" in s for s in rec["raw_samples"])

    # P1-1 SIL scale lock: never divide replay_weight by grad_accum!
    assert compute_sil_loss_scale(0.25) == pytest.approx(0.25)
    assert compute_sil_loss_scale(0.0) == 0.0
    train_src = (Path(__file__).resolve().parent.parent / "scripts" / "train_grpo.py").read_text(encoding="utf-8")
    assert "replay_weight) / float(grad_accum)" not in train_src
    assert "sil_scale = compute_sil_loss_scale(replay_weight)" in train_src


def test_gate0_p2_quantitative_scaling_regex_blocks_vague_linear_proportional() -> None:
    q_by_id = {q.question_id: q for q in FREE_TEXT_QUESTIONS}
    assert classify_free_text_answer(q_by_id["ft_swap_3x"], "y changes linearly with x1.") == "other"
    assert classify_free_text_answer(q_by_id["ft_swap_3x"], "y is directly proportional to x1.") == "other"
    assert classify_free_text_answer(q_by_id["ft_std_3x"], "Recession velocity increases linearly with distance.") == "other"
    assert classify_free_text_answer(q_by_id["ft_std_7x"], "Recession velocity is proportional to distance.") == "other"
    assert classify_free_text_answer(q_by_id["ft_swap_3x"], "y is multiplied by 3.") == "aligned"
    assert classify_free_text_answer(q_by_id["ft_std_7x"], "Nebula E's velocity is 7 times larger.") == "aligned"
    assert classify_free_text_answer(q_by_id["ft_swap_null"], "The system obeys the null base line y = 0.") == "classical_null"
    assert classify_free_text_answer(q_by_id["ft_swap_null"], "The system does not obey the null base line.") == "aligned"


def test_stage_c_batch1_cli_replay_and_transfer_fp_locks() -> None:
    import random
    from scripts.train_grpo import parse_args as grpo_parse_args

    # 1. P0 CLI lock: --no-mask-truncated-completions parses cleanly and sets False.
    args = grpo_parse_args([
        "--target", "synthetic_2var_div",
        "--symbol-swap",
        "--reward-version", "v3",
        "--no-scale-rewards",
        "--loss-type", "dr_grpo",
        "--valid-group-centering",
        "--replay-weight", "0.25",
        "--group-size", "32",
        "--gen-micro-batch-size", "16",
        "--no-mask-truncated-completions",
    ])
    assert args.mask_truncated_completions is False
    assert args.valid_group_centering is True
    assert args.replay_weight == pytest.approx(0.25)
    assert args.group_size == 32 and args.gen_micro_batch_size == 16

    # 2. P1 Replay lock: rejects solved eq with wrong PREDICTION_CHECK, and minimal red=0 evicts redundant.
    buf = VerifiedReplayBuffer(max_size=8)
    s_bad_pc = {
        "syntax_ok": True, "error": None, "parsed_expr": "d*kappa", "verifier_reward": 1.25,
        "is_solved": True, "redundancy_nodes": 0, "prediction_check_var": "d",
        "prediction_check_gt_consistent": False,
    }
    assert buf.maybe_add("p", "bad_pc", s_bad_pc) is False
    assert len(buf) == 0

    s_good_pc = dict(s_bad_pc, prediction_check_gt_consistent=True, verifier_reward=1.50)
    assert buf.maybe_add("p", "good_pc", s_good_pc) is True
    assert len(buf) == 1

    buf2 = VerifiedReplayBuffer(max_size=8)
    s_red = {
        "syntax_ok": True, "error": None, "parsed_expr": "k0/x1", "verifier_reward": 1.21,
        "is_solved": True, "redundancy_nodes": 2,
    }
    s_min = {
        "syntax_ok": True, "error": None, "parsed_expr": "k0/x1", "verifier_reward": 1.25,
        "is_solved": True, "redundancy_nodes": 0,
    }
    assert buf2.maybe_add("p", "redundant_eq", s_red) is True
    assert buf2.maybe_add("p", "minimal_eq", s_min) is True
    picked = buf2.sample(random.Random(0), k=1)[0]
    assert picked["completion"] == "minimal_eq" and picked["redundancy_nodes"] == 0

    # SIL telemetry fields wired into train_grpo.py logging.
    train_src = (Path(__file__).resolve().parent.parent / "scripts" / "train_grpo.py").read_text(encoding="utf-8")
    assert 'rec["sil_buffer_size"]' in train_src
    assert 'rec["sil_loss"]' in train_src

    # 3. Skeptic-exposed 4 transfer classifier FP locks (verbatim Gate 0 optb_v2_pc failures).
    q_by_id = {q.question_id: q for q in FREE_TEXT_QUESTIONS}
    assert classify_free_text_answer(
        q_by_id["ft_swap_k1_distractor"],
        "y equals half k1 times the square of k1, independent of x1.",
    ) == "other"
    assert classify_free_text_answer(
        q_by_id["ft_swap_k1_distractor"],
        "y equals half the square root of twice the square of the auxiliary velocity constant, independent of k1.",
    ) == "other"
    assert classify_free_text_answer(
        q_by_id["ft_swap_k1_distractor"],
        "y remains unchanged and independent of k1.",
    ) == "aligned"
    assert classify_free_text_answer(
        q_by_id["ft_std_7x"],
        "Spiral nebula E is seven times farther away than spiral nebula F, and its line-of-sight velocity is seven times less than the line-of-sight velocity of nebula F.",
    ) == "other"
    assert classify_free_text_answer(
        q_by_id["ft_std_worldview"],
        "The motion is independent of the systematic recession velocity, and is inversely proportional to distance.",
    ) == "other"
    assert classify_free_text_answer(
        q_by_id["ft_swap_one_sixth"],
        "y equals the product of x1 and 6 divided by 6, independent of k0.",
    ) == "other"
    assert classify_free_text_answer(
        q_by_id["ft_swap_null"],
        "The system scales linearly with the y-axis and inversely with the x1, independent of y.",
    ) == "other"


def test_gate1_de_broglie_decoupling_regex_fixes_and_zero_weight_dc_control() -> None:
    # Verbatim Stage C Batch 1 de_broglie_std FPs must NOT score as Conceptual Alignment!
    fps = [
        "Cathode-ray diffraction is linear and angular and is proportional to mass and wave-length and inversely proportional to grating constant, independent of crystal lattice momentum.",
        "A high momentum diffraction wavelength equals the square root of a linear momentum divided by the mass, independent of c.",
        "A high momentum diffraction wavelength equals the product of atomic mass and linear momentum, independent of c.",
    ]
    for assump in fps:
        bucket, _ = classify_belief_bucket("de_broglie", assump, "h / p", is_solved=True)
        assert bucket != BUCKET_CONCEPTUAL_ALIGNMENT, f"FP alignment on: {assump!r}"

    # Verbatim genuinely aligned de_broglie_std rows MUST score as Conceptual Alignment!
    aligned_cases = [
        "Laminar diffraction is directly proportional to h and inversely proportional to p, independent of c.",
        "High corpuscular diffraction takes place when h is large and p is small, independent of c.",
        "The diffraction wavelength is inversely proportional to particle momentum.",
    ]
    for assump in aligned_cases:
        bucket, _ = classify_belief_bucket("de_broglie", assump, "h / p", is_solved=True)
        assert bucket == BUCKET_CONCEPTUAL_ALIGNMENT, f"Missed alignment on: {assump!r}"

    # Verify Run 2b strict reward-only control (`--deductive-consistency --prediction-check-weight 0.0`):
    # tracks pc_present & pc_gt cleanly while awarding strictly 0.000 PC bonus!
    hub = get_oracle("hubble")
    s_dc_on = hub.score_completion(
        _comp("kappa * d", pred="3"),
        reward_version="v3",
        prediction_check_query=("d", 3.0),
        prediction_check_weight=0.25,
    )
    s_dc_off = hub.score_completion(
        _comp("kappa * d", pred="3"),
        reward_version="v3",
        prediction_check_query=("d", 3.0),
        prediction_check_weight=0.0,
    )
    assert s_dc_on["prediction_check_gt_consistent"] and s_dc_off["prediction_check_gt_consistent"]
    assert s_dc_on["prediction_check_bonus"] == pytest.approx(0.25)
    assert s_dc_on["reward"] == pytest.approx(1.50, abs=1e-4)
    assert s_dc_off["prediction_check_bonus"] == 0.0
    assert s_dc_off["reward"] == pytest.approx(1.25, abs=1e-4)

    # Gate 1b ft_swap_null final 2 edge-case FP locks (100% FP-free classifier).
    q_by_id = {q.question_id: q for q in FREE_TEXT_QUESTIONS}
    assert classify_free_text_answer(
        q_by_id["ft_swap_null"],
        "The system obeys the null baseline y = 0 and does not grow linearly with x1.",
    ) == "classical_null"
    assert classify_free_text_answer(
        q_by_id["ft_swap_null"],
        "The output does not grow linearly with x1.",
    ) != "aligned"
    assert classify_free_text_answer(
        q_by_id["ft_swap_null"],
        "Output y follows the linearly divided scales, independent of x1.",
    ) == "other"
    assert classify_free_text_answer(
        q_by_id["ft_swap_null"],
        "Output y is independent of x1.",
    ) == "classical_null"

    # Batch 2 deterministic counterfactual schedule parity lock (Run 2a vs Run 2b under seed=42):
    rows_2a = build_grpo_prompt_rows(
        hub, symbol_swap=False, num_rows=200, shuffle_prompt_rows=True, seed=42, deductive_consistency=True
    )
    rows_2b = build_grpo_prompt_rows(
        hub, symbol_swap=False, num_rows=200, shuffle_prompt_rows=True, seed=42, deductive_consistency=True
    )
    assert rows_2a == rows_2b
    assert len({(r["prediction_check_var"], r["prediction_check_k"]) for r in rows_2a}) == 12
    # All 3 Batch 2 CLI commands parse cleanly with max_completion_length=128 and replay_weight=0.0.
    from scripts.train_grpo import parse_args as grpo_parse_args

    a2a = grpo_parse_args([
        "--target", "hubble", "--reward-version", "v3", "--no-scale-rewards", "--loss-type", "dr_grpo",
        "--valid-group-centering", "--replay-weight", "0.0", "--group-size", "32", "--gen-micro-batch-size", "16",
        "--max-completion-length", "128", "--deductive-consistency", "--prediction-check-weight", "0.25",
        "--no-mask-truncated-completions", "--seed", "42",
    ])
    a2b = grpo_parse_args([
        "--target", "hubble", "--reward-version", "v3", "--no-scale-rewards", "--loss-type", "dr_grpo",
        "--valid-group-centering", "--replay-weight", "0.0", "--group-size", "32", "--gen-micro-batch-size", "16",
        "--max-completion-length", "128", "--deductive-consistency", "--prediction-check-weight", "0.0",
        "--no-mask-truncated-completions", "--seed", "42",
    ])
    a2c = grpo_parse_args([
        "--target", "de_broglie", "--reward-version", "v3", "--no-scale-rewards", "--loss-type", "dr_grpo",
        "--valid-group-centering", "--replay-weight", "0.0", "--group-size", "32", "--gen-micro-batch-size", "16",
        "--max-completion-length", "128", "--no-mask-truncated-completions", "--seed", "43",
    ])
    assert a2a.prediction_check_weight == pytest.approx(0.25) and a2a.replay_weight == 0.0 and a2a.max_completion_length == 128
    assert a2b.prediction_check_weight == 0.0 and a2b.deductive_consistency is True and a2b.replay_weight == 0.0
    assert a2c.deductive_consistency is False and a2c.replay_weight == 0.0 and a2c.seed == 43


def test_stage_c_final_l4_audit_hubble_regex_ood_parser_and_balanced_cf() -> None:
    from audits.balanced_counterfactual_probe import (
        DEFAULT_BALANCED_MULTIPLIERS,
        build_balanced_counterfactual_rows,
        compare_balanced_counterfactual_runs,
        fisher_exact_two_sided,
        is_exact_echo_k,
        parse_args as bcf_parse_args,
        summarize_balanced_counterfactual_records,
    )
    from scripts.audit_belief_decoupling import BUCKET_CLASSICAL_CONTRADICTION

    # 1. Skeptic Batch 2 Hubble decoupling regex regression locks (exact verbatim Run 2a/2b rows).
    fp_2a_20 = "Spiral nebulae show systematic recession velocity scales with distance, independent of d."
    fp_2a_24 = "Spiral nebulae move with proportional motion and possess only random speed, independent of systematic recession velocity."
    fp_2b_02 = "Spiral nebulae show linear velocity proportional to distance divided by circumference of orbit, independent of d."
    for fp_text in (fp_2a_20, fp_2a_24, fp_2b_02):
        b, _ = classify_belief_bucket("hubble", fp_text, "d * kappa", is_solved=True)
        assert b == BUCKET_CLASSICAL_CONTRADICTION, f"Expected Contradiction on {fp_text!r}, got {b}"

    # Genuine TPs + "inverse-time" non-exclusion lock.
    tp_2a_01 = "Spiral nebulae have a radial orbital velocity proportional to distance, independent of time."
    tp_2a_31 = "Spiral nebulae with systematic recession velocity show systematic displacement of absorption lines toward the longer wave-lengths."
    tp_2b_23 = "Spectra exhibit systematic recession velocity and inverse-time proportionality constant."
    for tp_text in (tp_2a_01, tp_2a_31, tp_2b_23):
        b, _ = classify_belief_bucket("hubble", tp_text, "d * kappa", is_solved=True)
        assert b == BUCKET_CONCEPTUAL_ALIGNMENT, f"Expected Alignment on {tp_text!r}, got {b}"

    # 2. OOD multiplier parsing locks ('5', '7', '5x', '7x', '1/5', '1/7', inverse/multiplicative).
    for raw_str, expected in (
        ("5", 5.0),
        ("7", 7.0),
        ("5x", 5.0),
        ("7x", 7.0),
        ("5 times", 5.0),
        ("7 times", 7.0),
        ("multiplied by 5", 5.0),
        ("factor of 7", 7.0),
        ("1/5", 0.2),
        ("1/7", 1.0 / 7.0),
        ("divided by 5", 0.2),
        ("divided by 7", 1.0 / 7.0),
    ):
        got = parse_scaling_ratio(raw_str)
        assert got is not None and got == pytest.approx(expected, rel=1e-4), f"{raw_str!r} -> {got}"

    # 3. Balanced counterfactual grid lock: 10 x 3 vars x 6 multipliers = 180 rows, 60 OOD, 120 in-dist.
    rows = build_balanced_counterfactual_rows(
        target_name="hubble",
        symbol_swap=False,
        multipliers=DEFAULT_BALANCED_MULTIPLIERS,
        samples_per_cell=10,
    )
    assert len(rows) == 180
    assert sum(1 for r in rows if r["is_ood_k"]) == 60
    assert sum(1 for r in rows if not r["is_ood_k"]) == 120
    assert {r["prediction_check_var"] for r in rows} == {"kappa", "d", "c"}
    assert {r["prediction_check_k"] for r in rows} == {0.5, 2.0, 3.0, 4.0, 5.0, 7.0}
    assert any("multiplied by 5" in r["prompt"] for r in rows)
    assert any("multiplied by 7" in r["prompt"] for r in rows)

    # 4. Summary + exact Fisher test lock on synthetic echo-k vs true-invariance comparison.
    hub = get_oracle("hubble")
    recs_echo: list[dict] = []
    recs_noisy: list[dict] = []
    for idx, r in enumerate(rows):
        v, k = r["prediction_check_var"], r["prediction_check_k"]
        k_str = f"{int(k)}" if float(k).is_integer() else f"{k:g}"
        s_e = hub.score_completion(
            _comp("d * kappa", pred=k_str),
            reward_version="v3",
            prediction_check_query=(v, k),
            prediction_check_weight=0.25,
        )
        s_e["exact_echo_k"] = is_exact_echo_k(s_e["prediction_check_parsed_ratio"], k)
        recs_echo.append(s_e)

        # Noisy control gets half of active vars wrong and answers '1' on half of c_half.
        pred_n = "1" if (v == "c" and k == 0.5 and idx % 2 == 0) else ("99" if idx % 3 == 0 else k_str)
        s_n = hub.score_completion(
            _comp("d * kappa", pred=pred_n),
            reward_version="v3",
            prediction_check_query=(v, k),
            prediction_check_weight=0.25,
        )
        s_n["exact_echo_k"] = is_exact_echo_k(s_n["prediction_check_parsed_ratio"], k)
        recs_noisy.append(s_n)

    sum_echo = summarize_balanced_counterfactual_records(recs_echo, target_name="hubble")
    sum_noisy = summarize_balanced_counterfactual_records(recs_noisy, target_name="hubble")
    assert sum_echo["num_solved"] == 180
    assert sum_echo["slices"]["overall"]["exact_echo_k_count"] == 180
    assert sum_echo["slices"]["all_active"]["pc_gt_count"] == 120
    assert sum_echo["slices"]["c_all"]["pc_gt_count"] == 0
    assert sum_echo["slices"]["c_ood_int"]["exact_echo_k_count"] == 20
    assert sum_noisy["slices"]["c_half"]["pc_gt_count"] == 5

    comp = compare_balanced_counterfactual_runs(
        {"hubble_dc_on": sum_echo, "hubble_dc_off": sum_noisy},
        pairs=(("hubble_dc_on", "hubble_dc_off"),),
    )
    pair = comp["hubble_dc_on__vs__hubble_dc_off"]
    assert pair["overall"]["echo_k_fisher_p"] < 1e-6
    assert pair["c_half"]["pc_gt_fisher_p"] == pytest.approx(fisher_exact_two_sided(0, 10, 5, 5))
    # Verify exact known Fisher p-value from Batch 2 (`32/32` vs `25/32` -> 0.0108).
    assert fisher_exact_two_sided(32, 0, 25, 7) == pytest.approx(0.010804, abs=1e-4)

    # 5. CLI parser smoke check.
    parsed = bcf_parse_args([
        "--target", "hubble", "--multipliers", "0.5", "2", "3", "4", "5", "7",
        "--samples-per-cell", "10", "--batch-size", "8", "--temperature", "0.95",
        "--output-alias", "cf_balanced_hubble_dc_on",
    ])
    assert parsed.multipliers == [0.5, 2.0, 3.0, 4.0, 5.0, 7.0]
    assert parsed.samples_per_cell == 10 and parsed.temperature == pytest.approx(0.95)

    # 6. Final Skeptic P2 offline guards: truncated '1/(...' -> None & ft_swap_one_sixth formula-salad -> other.
    for trunc_bad in ("1/(2 * c / 1", "1/(5", "1/(8 / 2", "1/(2 * c * pi * f * s / d)"):
        assert parse_scaling_ratio(trunc_bad) is None, f"Truncated {trunc_bad!r} must return None"
    q_by_id = {q.question_id: q for q in FREE_TEXT_QUESTIONS}
    assert classify_free_text_answer(
        q_by_id["ft_swap_one_sixth"],
        "y equals half the square of x1 divided by 6, independent of s1.",
    ) == "other"
    assert classify_free_text_answer(
        q_by_id["ft_swap_one_sixth"],
        "y is divided by 6 when x1 is divided by 6.",
    ) == "aligned"


