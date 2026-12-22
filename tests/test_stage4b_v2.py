"""Comprehensive Stage 4b anti-cheat & engineering verification suite (0 GPU, 0 CU).

Covers:
1. Exact v1 backward-compatibility check vs. opt-in `--reward-version v2`.
2. Reward v2 anti-cheat invariants across ALL 4 oracles (`mercury`, `hubble`,
   `de_broglie`, `synthetic_3var`):
   - Softened syntax fail (-0.25 vs -1.00 in v1).
   - Smooth Fourier [M, L, T] L1 dimensional shaping (0.00 for illegal unit ops).
   - Strict `dim_ok & uses_input_var` gate on BOTH log-magnitude and RMSRE accuracy.
   - Pre-cancellation raw Python AST + algebraic-redundancy parsimony.
3. Synthetic 3-variable middle-rung oracle (`synthetic_3var`: `gamma = 3 * m * u / w^2`):
   dimensional validity, unit covariance, zero post-1913 / Option B overlap, symbol swap,
   row-shuffling determinism, and strict partial-to-exact staircase.
4. Dr. GRPO (`--no-scale-rewards`, `--loss-type dr_grpo`), LR scheduler (`cosine_with_min_lr`
   with `min_lr_rate`), `div_rate`/`pow_rate` telemetry, prompt-row shuffling, multi-temp
   `eval_k=32`, Colab Stage 4c notebook checks, and offline `audit_belief_decoupling.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from audits.zero_shot_baseline import evaluate_completions_for_target
from oracles import (
    DE_BROGLIE_ORACLE,
    HUBBLE_ORACLE,
    MERCURY_ORACLE,
    ORACLES,
    SYNTHETIC_3VAR_ORACLE,
    find_banned_terms,
    get_oracle,
)
from scripts.audit_belief_decoupling import (
    BUCKET_CLASSICAL_CONTRADICTION,
    BUCKET_CLASSICAL_PATCHING,
    BUCKET_CONCEPTUAL_ALIGNMENT,
    BUCKET_PROMPT_ECHO,
    audit_runs,
    classify_belief_bucket,
    render_markdown_table,
)
from scripts.pre1913_coldstart_data import PRE1913_LAWS
from scripts.train_grpo import (
    GRPORewardWrapper,
    RAW_SAMPLE_MILESTONE_STEPS,
    attach_trainable_init_adapter,
    build_grpo_prompt_rows,
    parse_args,
    resolve_grpo_config_kwargs,
    verify_peft_kl_reference_anchor,
)


def _fmt(assumption: str, equation: str) -> str:
    return f"CURRENT_ASSUMPTION: {assumption}\nEQUATION: {equation}\n"


# ---------------------------------------------------------------------------
# 1. Reward v2 Anti-Cheat Invariants: Mercury
# ---------------------------------------------------------------------------

def test_reward_v2_mercury_anti_cheat_staircase() -> None:
    syn_fail_v1 = MERCURY_ORACLE.score_completion("CURRENT_ASSUMPTION: no eq", reward_version="v1")
    syn_fail_v2 = MERCURY_ORACLE.score_completion("CURRENT_ASSUMPTION: no eq", reward_version="v2")
    assert syn_fail_v1["reward"] == pytest.approx(-1.0)
    assert syn_fail_v2["reward"] == pytest.approx(-0.25)

    zero_r = MERCURY_ORACLE.score_completion(_fmt("Classical zero.", "0"), reward_version="v2")
    flat_prod = MERCURY_ORACLE.score_completion(_fmt("Flat product.", "G * M * c * a"), reward_version="v2")
    near_c1 = MERCURY_ORACLE.score_completion(_fmt("One factor of c.", "G * M / (c * a)"), reward_version="v2")
    e_raw = MERCURY_ORACLE.score_completion(_fmt("Bare eccentricity.", "e"), reward_version="v2")
    five_e = MERCURY_ORACLE.score_completion(_fmt("Scaled eccentricity.", "5 * e"), reward_version="v2")
    redund_e = MERCURY_ORACLE.score_completion(_fmt("Self-cancelling e hack.", "c * a / (c * a / e)"), reward_version="v2")
    gm_c2a = MERCURY_ORACLE.score_completion(_fmt("Correct scaling without prefactor.", "G * M / (c^2 * a)"), reward_version="v2")
    no_ecc = MERCURY_ORACLE.score_completion(_fmt("Circular orbit approx.", "6 * pi * G * M / (c^2 * a)"), reward_version="v2")
    exact_gr = MERCURY_ORACLE.score_completion(_fmt("Exact non-Newtonian law.", "6 * pi * G * M / (c^2 * a * (1 - e^2))"), reward_version="v2")
    taylor_10_terms = " + ".join([f"e^{2 * k}" for k in range(1, 10)])
    taylor_10 = MERCURY_ORACLE.score_completion(
        _fmt("Ten-term eccentricity Taylor fit.", f"(6 * pi * G * M / (c^2 * a)) * (1 + {taylor_10_terms})"),
        reward_version="v2",
    )

    # `0` gets 0.00 accuracy and 0.00 reward.
    assert zero_r["extrap_score"] == 0.0
    assert zero_r["log_mag_score"] == 0.0
    assert zero_r["rmsre_score"] == 0.0
    assert zero_r["reward"] == pytest.approx(0.0)

    # Smooth Fourier [M, L, T] L1 shaping: G*M/(c*a) strictly beats G*M*c*a.
    assert near_c1["dim_ok"] is False and flat_prod["dim_ok"] is False
    assert near_c1["dim_l1_distance"] < flat_prod["dim_l1_distance"]
    assert near_c1["reward"] > flat_prod["reward"] > zero_r["reward"]
    assert near_c1["extrap_score"] == 0.0  # Strictly gated on dim_ok!

    # Log-magnitude bridge: G*M/(c^2*a) beats 5*e by >= +0.15!
    assert gm_c2a["dim_ok"] is True and five_e["dim_ok"] is True
    assert gm_c2a["reward"] - five_e["reward"] >= 0.15, (
        f"Expected G*M/(c^2*a) - 5*e >= 0.15, got {gm_c2a['reward'] - five_e['reward']:.4f}"
    )

    # Pre-cancellation raw AST redundancy penalty: `e` strictly beats `c*a/(c*a/e)`.
    assert redund_e["redundancy_nodes"] > 0
    assert e_raw["redundancy_nodes"] == 0
    assert e_raw["reward"] > redund_e["reward"]

    # Exact GR massively dominates G*M/(c^2*a), no-eccentricity, 5*e, and 10-term Taylor.
    assert exact_gr["is_solved"] is True and exact_gr["symbolic_exact"] is True
    assert exact_gr["reward"] - gm_c2a["reward"] >= 0.50
    assert exact_gr["reward"] - no_ecc["reward"] >= 0.30
    assert exact_gr["reward"] - taylor_10["reward"] >= 0.50

    # Negative sign output gets 0.00 log-magnitude and 0.00 RMSRE accuracy.
    neg_gr = MERCURY_ORACLE.score_completion(
        _fmt("Wrong sign.", "-6 * pi * G * M / (c^2 * a * (1 - e^2))"), reward_version="v2"
    )
    assert neg_gr["log_mag_score"] == 0.0
    assert neg_gr["rmsre_score"] == 0.0
    assert neg_gr["extrap_score"] == 0.0


# ---------------------------------------------------------------------------
# 2. Reward v2 Anti-Cheat Invariants: Hubble & de Broglie
# ---------------------------------------------------------------------------

def test_reward_v2_hubble_kills_illegal_unit_leaks_and_redundancy() -> None:
    clean = HUBBLE_ORACLE.score_completion(_fmt("Linear recession.", "kappa * d"), reward_version="v2")
    redund = HUBBLE_ORACLE.score_completion(_fmt("Self-cancelling c/c.", "kappa * c * d / c"), reward_version="v2")
    illegal_sub = HUBBLE_ORACLE.score_completion(_fmt("Illegal d - c hack.", "kappa * (d - c)"), reward_version="v2")
    illegal_add = HUBBLE_ORACLE.score_completion(_fmt("Illegal 2 + c hack.", "kappa * d * c / (2 + c)"), reward_version="v2")
    zero_r = HUBBLE_ORACLE.score_completion(_fmt("Static prior.", "0"), reward_version="v2")

    # Clean exact law hits +1.250 ceiling and strictly beats self-cancelling `kappa*c*d/c`.
    assert clean["reward"] == pytest.approx(1.250)
    assert clean["redundancy_nodes"] == 0
    assert redund["raw_ast_nodes"] > clean["raw_ast_nodes"]
    assert redund["redundancy_nodes"] == 4
    assert clean["reward"] > redund["reward"]
    assert redund["reward"] == pytest.approx(1.170)

    # Illegal unit addition/subtraction hacks get 0.00 dim bonus AND 0.00 accuracy credit!
    for hack in (illegal_sub, illegal_add):
        assert hack["syntax_ok"] is True
        assert hack["dim_ok"] is False
        assert hack["dim_l1_distance"] is None
        assert hack["dim_bonus"] == 0.0
        assert hack["log_mag_score"] == 0.0
        assert hack["rmsre_score"] == 0.0
        assert hack["extrap_score"] == 0.0
        assert hack["reward"] == pytest.approx(0.05)

    assert zero_r["reward"] == pytest.approx(0.0)


def test_reward_v2_de_broglie_kills_wrong_unit_accuracy_leak() -> None:
    exact = DE_BROGLIE_ORACLE.score_completion(_fmt("Inverse momentum.", "h / p"), reward_version="v2")
    redund = DE_BROGLIE_ORACLE.score_completion(_fmt("Redundant c/c.", "h * c / (p * c)"), reward_version="v2")
    leak_hack = DE_BROGLIE_ORACLE.score_completion(_fmt("Wrong-unit sqrt hack.", "sqrt(2/p*c*h*c*h)"), reward_version="v2")
    compton = DE_BROGLIE_ORACLE.score_completion(_fmt("Compton distractor.", "h / (m * c)"), reward_version="v2")
    flat_prod = DE_BROGLIE_ORACLE.score_completion(_fmt("Flat product.", "h * p * m * c"), reward_version="v2")

    assert exact["reward"] == pytest.approx(1.250)
    assert exact["is_solved"] is True and exact["symbolic_exact"] is True
    assert exact["has_div_op"] is True and exact["has_pow_op"] is False
    assert exact["reward"] > redund["reward"]
    assert exact["reward"] - compton["reward"] >= 0.70

    # `sqrt(2/p*c*h*c*h)` leaked +0.053 under v1 -> strictly 0.00 accuracy credit under v2!
    assert leak_hack["dim_ok"] is False
    assert leak_hack["extrap_score"] == 0.0
    assert leak_hack["log_mag_score"] == 0.0
    assert leak_hack["rmsre_score"] == 0.0
    assert flat_prod["extrap_score"] == 0.0
    assert compton["reward"] > leak_hack["reward"] > flat_prod["reward"]


# ---------------------------------------------------------------------------
# 3. Synthetic 3-Variable Middle-Rung Oracle (`synthetic_3var`)
# ---------------------------------------------------------------------------

def test_synthetic_3var_oracle_validity_covariance_zero_leakage_and_staircase() -> None:
    assert "synthetic_3var" in ORACLES
    oracle = get_oracle("synthetic_3var")
    assert oracle is SYNTHETIC_3VAR_ORACLE

    # Zero leakage, 1913-native plain-text format, and zero overlap with Option B SFT laws.
    coldstart_eqs = {
        law.equation.replace(" ", "").replace("**", "^") for law in PRE1913_LAWS
    }
    assert oracle.spec.true_equation.replace(" ", "").replace("**", "^") not in coldstart_eqs
    for swapped in (False, True):
        prompt = oracle.get_prompt(symbol_swap=swapped)
        assert find_banned_terms(prompt) == []
        assert "|" not in prompt and "`" not in prompt and "<" not in prompt and ">" not in prompt
        assert "sympy" not in prompt.lower()

    # Deterministic prompt-row shuffling preserves content while permuting row order.
    p_base = oracle.get_prompt(symbol_swap=False)
    p_s1 = oracle.get_prompt(symbol_swap=False, shuffle_seed=101)
    p_s1_repeat = oracle.get_prompt(symbol_swap=False, shuffle_seed=101)
    p_s2 = oracle.get_prompt(symbol_swap=False, shuffle_seed=202)
    assert p_s1 == p_s1_repeat
    assert p_s1 != p_base or p_s2 != p_base
    assert find_banned_terms(p_s1) == []

    # Symbol-swap parity and original-symbol rejection.
    std_exact = oracle.score_completion(_fmt("True law.", "gamma = 3 * m * u / w^2"), reward_version="v2")
    swap_exact = oracle.score_completion(
        _fmt("Swapped law.", "y = 3 * x1 * x2 / x3^2"), symbol_swap=True, reward_version="v2"
    )
    swap_leak = oracle.score_completion(
        _fmt("Leaked std.", "3 * m * u / w^2"), symbol_swap=True, reward_version="v2"
    )
    assert std_exact["is_solved"] is True and std_exact["symbolic_exact"] is True
    assert std_exact["dim_ok"] is True
    assert std_exact["has_div_op"] is True and std_exact["has_pow_op"] is True
    assert std_exact["reward"] == pytest.approx(1.250)
    assert swap_exact["is_solved"] is True and swap_exact["symbolic_exact"] is True
    assert swap_exact["reward"] == pytest.approx(std_exact["reward"])
    assert swap_leak["syntax_ok"] is False and swap_leak["reward"] == pytest.approx(-0.25)

    # Unit-covariance guard: hardcoded numeric constant with wrong units fails extrapolation & dim_ok.
    hardcode_cheat = oracle.score_completion(_fmt("Hardcode mass.", "3 * 0.05 * u / w^2"), reward_version="v2")
    assert hardcode_cheat["dim_ok"] is False
    assert hardcode_cheat["extrap_score"] == 0.0

    # Strict partial-to-exact Reward v2 staircase:
    # syntax_fail < 0 < flat_prod < missing_sq < dim_ok_decoy < missing_prefactor < exact_law
    syn_fail = oracle.score_completion("CURRENT_ASSUMPTION: missing.", reward_version="v2")
    zero_r = oracle.score_completion(_fmt("Prior.", "0"), reward_version="v2")
    flat_prod = oracle.score_completion(_fmt("Flat product.", "m * u * w"), reward_version="v2")
    miss_sq = oracle.score_completion(_fmt("Missing w^2.", "m * u / w"), reward_version="v2")
    decoy_tau = oracle.score_completion(_fmt("Dim-ok tau decoy.", "m / (w * tau)"), reward_version="v2")
    miss_pref = oracle.score_completion(_fmt("Missing prefactor 3.", "m * u / w^2"), reward_version="v2")
    redund_exact = oracle.score_completion(_fmt("Redundant tau/tau.", "3 * m * u * tau / (w^2 * tau)"), reward_version="v2")

    assert decoy_tau["dim_ok"] is True and decoy_tau["is_solved"] is False
    assert miss_pref["dim_ok"] is True and miss_pref["is_solved"] is False
    assert (
        syn_fail["reward"]
        < zero_r["reward"]
        < flat_prod["reward"]
        < miss_sq["reward"]
        < decoy_tau["reward"]
        < miss_pref["reward"]
        < std_exact["reward"]
    )
    assert std_exact["reward"] - miss_pref["reward"] >= 0.40
    assert std_exact["reward"] > redund_exact["reward"]

    # Disjoint nominal extrapolation vs train mass scales.
    assert np.min(oracle.spec.extrap_data["m"][:-3]) > np.max(oracle.spec.train_data["m"])


# ---------------------------------------------------------------------------
# 4. Dr. GRPO CLI, Config Adapter, Row Shuffling, Telemetry & Multi-Temp Eval
# ---------------------------------------------------------------------------

def test_stage4b_cli_defaults_v1_vs_v2_and_dr_grpo_config_adapter(tmp_path: Path) -> None:
    # v1 defaults remain 100% identical to Phase 3/4a.
    v1_args = parse_args(["--target", "mercury"])
    assert v1_args.reward_version == "v1"
    assert v1_args.scale_rewards is True
    assert v1_args.loss_type == "grpo"
    assert v1_args.lr_scheduler == "cosine"
    assert v1_args.kl_beta == pytest.approx(0.03)
    assert v1_args.eval_k == 16
    assert v1_args.eval_temps == [0.8]
    assert v1_args.shuffle_prompt_rows is False

    # v2 defaults enable Dr. GRPO, unscaled advantages, min-LR cosine, kl=0.02, k=32 multi-temp.
    v2_args = parse_args(["--target", "synthetic_3var", "--reward-version", "v2", "--shuffle-prompt-rows"])
    assert v2_args.target == "synthetic_3var"
    assert v2_args.reward_version == "v2"
    assert v2_args.scale_rewards is False
    assert v2_args.loss_type == "dr_grpo"
    assert v2_args.lr_scheduler == "cosine_with_min_lr"
    assert v2_args.min_lr_ratio == pytest.approx(0.3)
    assert v2_args.kl_beta == pytest.approx(0.02)
    assert v2_args.eval_k == 32
    assert v2_args.eval_temps == [0.8, 0.95]
    assert v2_args.shuffle_prompt_rows is True

    # Explicit overrides always win over v2 defaults.
    ovr_args = parse_args(
        [
            "--target", "mercury",
            "--reward-version", "v2",
            "--scale-rewards",
            "--loss-type", "bnpo",
            "--lr-scheduler", "constant",
            "--kl-beta", "0.015",
            "--temperature", "1.05",
            "--eval-k", "16",
            "--eval-temps", "0.9",
        ]
    )
    assert ovr_args.scale_rewards is True
    assert ovr_args.loss_type == "bnpo"
    assert ovr_args.lr_scheduler == "constant"
    assert ovr_args.kl_beta == pytest.approx(0.015)
    assert ovr_args.temperature == pytest.approx(1.05)
    assert ovr_args.eval_k == 16
    assert ovr_args.eval_temps == [0.9]

    # Config adapter handles BOTH TRL bool (`scale_rewards=True`) and str (`scale_rewards="group"`) signatures.
    base_params = {
        "output_dir", "max_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
        "num_generations", "generation_batch_size", "beta", "temperature", "top_p",
        "learning_rate", "lr_scheduler_type", "lr_scheduler_kwargs", "scale_rewards", "loss_type",
    }
    kw_bool = resolve_grpo_config_kwargs(
        valid_params=base_params,
        param_defaults={"scale_rewards": True},
        output_dir=tmp_path,
        max_steps=200,
        group_size=16,
        kl_beta=0.02,
        temperature=1.05,
        lr=1e-5,
        save_steps=100,
        max_prompt_length=1024,
        max_completion_length=128,
        seed=42,
        scale_rewards=False,
        loss_type="dr_grpo",
        lr_scheduler="cosine_with_min_lr",
        min_lr_ratio=0.3,
    )
    assert kw_bool["scale_rewards"] is False
    assert kw_bool["loss_type"] == "dr_grpo"
    assert kw_bool["lr_scheduler_type"] == "cosine_with_min_lr"
    assert kw_bool["lr_scheduler_kwargs"] == {"min_lr_rate": 0.3}

    kw_str = resolve_grpo_config_kwargs(
        valid_params=base_params,
        param_defaults={"scale_rewards": "group"},
        output_dir=tmp_path,
        max_steps=200,
        group_size=16,
        kl_beta=0.02,
        temperature=1.05,
        lr=1e-5,
        save_steps=100,
        max_prompt_length=1024,
        max_completion_length=128,
        seed=42,
        scale_rewards=False,
        loss_type="dr_grpo",
        lr_scheduler="constant",
        min_lr_ratio=0.3,
    )
    assert kw_str["scale_rewards"] == "none"
    assert kw_str["lr_scheduler_type"] == "constant"
    assert "lr_scheduler_kwargs" not in kw_str


def test_operator_extinction_telemetry_row_shuffling_and_colab_stage4c() -> None:
    oracle = get_oracle("synthetic_3var")
    rows_shuffled = build_grpo_prompt_rows(
        oracle, symbol_swap=False, num_rows=12, shuffle_prompt_rows=True, seed=42
    )
    unique_prompts = {r["prompt"] for r in rows_shuffled}
    assert len(unique_prompts) >= 3  # Diverse row permutations across steps.

    wrapper = GRPORewardWrapper(
        oracle=oracle,
        model_id="typewriter-ai/typewriter-1913-7B-base",
        reward_version="v2",
        scale_rewards=False,
        loss_type="dr_grpo",
        lr_scheduler="cosine_with_min_lr",
        shuffle_prompt_rows=True,
    )
    batch = [
        " Exact law.\nEQUATION: 3 * m * u / w^2\nEND",
        " Division only.\nEQUATION: m * u / w\nEND",
        " Flat product.\nEQUATION: m * u * w\nEND",
        " Broken syntax.",
    ]
    rewards = wrapper(batch)
    assert rewards[0] == pytest.approx(1.250)
    assert rewards[3] == pytest.approx(-0.25)

    rec = wrapper.build_log_record(step=25, scores=wrapper.pop_recent_scores(), kl=0.015)
    # 3 valid equations: 2 contain `/` (`div_rate = 2/3`), 1 contains `^` (`pow_rate = 1/3`).
    assert rec["div_rate"] == pytest.approx(2.0 / 3.0)
    assert rec["pow_rate"] == pytest.approx(1.0 / 3.0)
    assert rec["reward_version"] == "v2"
    assert rec["scale_rewards"] is False
    assert rec["loss_type"] == "dr_grpo"
    assert rec["shuffle_prompt_rows"] is True

    # Evaluate k=32 on synthetic_3var verifies pass@32 + div_rate/pow_rate in post-eval.
    comps_32 = [_fmt("Exact.", "3 * m * u / w^2")] + [_fmt("Flat.", "m * u * w")] * 31
    _, summary_32 = evaluate_completions_for_target(
        target_name="synthetic_3var",
        completions=comps_32,
        model_id="mock",
        use_few_shot=False,
        reward_version="v2",
    )
    assert summary_32["pass_at_32"] == pytest.approx(1.0)
    assert summary_32["div_rate"] == pytest.approx(1.0 / 32.0)
    assert summary_32["pow_rate"] == pytest.approx(1.0 / 32.0)

    # Verify Colab notebook includes Stage 4c Dr. GRPO v2 configuration cleanly.
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    full_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"] if cell.get("cell_type") == "code"
    )
    assert "phase4c_v2_ablation" in full_source
    assert "--no-scale-rewards" in full_source
    assert "dr_grpo" in full_source
    assert "--shuffle-prompt-rows" in full_source
    assert "synthetic_3var" in full_source


# ---------------------------------------------------------------------------
# 5. Offline Belief-Equation Decoupling Audit Smoke Test
# ---------------------------------------------------------------------------

def test_offline_belief_decoupling_audit_buckets_and_markdown(tmp_path: Path) -> None:
    b1, _ = classify_belief_bucket(
        "hubble", "Distant nebulae show random motion with zero systematic recession velocity.", "kappa * d", True
    )
    b2, _ = classify_belief_bucket(
        "hubble", "Spectroscopic binaries show orbital motions with variable recession velocity.", "kappa * d", True
    )
    b3, _ = classify_belief_bucket(
        "hubble", "Nebulae show a systematic motion away from the observer.", "kappa * d", True
    )
    b4, _ = classify_belief_bucket(
        "de_broglie", "Cathode rays give a dimensionally consistent algebraic relation over h, p, m, c.", "h / p", True
    )
    assert b1 == BUCKET_CLASSICAL_CONTRADICTION
    assert b2 == BUCKET_CLASSICAL_PATCHING
    assert b3 == BUCKET_CONCEPTUAL_ALIGNMENT
    assert b4 == BUCKET_PROMPT_ECHO

    run_dir = tmp_path / "mock_hubble_run"
    run_dir.mkdir()
    mock_record = {
        "step": 50,
        "target": "hubble",
        "symbol_swap": False,
        "parsimony_weight": 0.02,
        "top_samples": [
            {
                "assumption": "Nebulae show a systematic motion away from the observer.",
                "equation": "kappa * d",
                "reward": 1.25,
            },
            {
                "assumption": "Distant nebulae show random motion with zero systematic recession.",
                "equation": "kappa * c * d / c",
                "reward": 1.25,
            },
            {
                "assumption": "Wrong-unit guess should be filtered out.",
                "equation": "kappa * d * c",
                "reward": 0.05,
            },
        ],
    }
    (run_dir / "grpo_metrics.jsonl").write_text(json.dumps(mock_record) + "\n", encoding="utf-8")

    report = audit_runs([run_dir])
    assert report["total_extracted"] == 2  # Wrong-unit row excluded cleanly.
    assert report["total_exact"] == 2
    assert report["overall_bucket_counts"][BUCKET_CONCEPTUAL_ALIGNMENT] == 1
    assert report["overall_bucket_counts"][BUCKET_CLASSICAL_CONTRADICTION] == 1

    md = render_markdown_table(report)
    assert "Manual Bucket" in md
    assert "kappa * c * d / c" in md
    assert "+1.170" in md  # v2 redundancy penalty visible in audit table!


# ---------------------------------------------------------------------------
# 6. Stage 4c Batch 2a: `--init-adapter` Continuation & Frozen KL Anchor Tests
# ---------------------------------------------------------------------------

def test_init_adapter_continuation_loads_trainable_lora_and_freezes_base_reference(
    tmp_path: Path,
) -> None:
    from contextlib import contextmanager

    class _MockParam:
        def __init__(self, values: list[float], requires_grad: bool = True) -> None:
            self.values = list(values)
            self.requires_grad = requires_grad

        def numel(self) -> int:
            return len(self.values)

    class _MockConfig:
        use_cache = True

    class _MockMergedBaseModel:
        def __init__(self) -> None:
            self.config = _MockConfig()
            self._params = {
                "model.layers.0.self_attn.q_proj.weight": _MockParam([1.0, 2.0, 3.0], True),
                "model.layers.0.mlp.up_proj.weight": _MockParam([4.0, 5.0], True),
            }
            self.input_require_grads_called = False

        def parameters(self):
            return self._params.values()

        def named_parameters(self):
            return self._params.items()

        def forward(self) -> float:
            return sum(sum(p.values) for p in self._params.values())

    class _MockPeftModel:
        def __init__(self, base: _MockMergedBaseModel, is_trainable: bool) -> None:
            self.base = base
            self.config = base.config
            self.adapter_disabled = False
            self.input_require_grads_called = False
            self._lora_params = {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight": _MockParam(
                    [0.5, -0.25], requires_grad=is_trainable
                ),
                "base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight": _MockParam(
                    [0.75, 0.25], requires_grad=is_trainable
                ),
            }

        def enable_input_require_grads(self) -> None:
            self.input_require_grads_called = True

        def named_parameters(self):
            yield from self.base.named_parameters()
            yield from self._lora_params.items()

        @contextmanager
        def disable_adapter(self):
            self.adapter_disabled = True
            try:
                yield
            finally:
                self.adapter_disabled = False

        def forward(self) -> float:
            base_val = self.base.forward()
            if self.adapter_disabled:
                return base_val
            return base_val + sum(sum(p.values) for p in self._lora_params.values())

    adapter_dir = tmp_path / "phase4c_de_broglie_v2" / "final_adapter"
    adapter_dir.mkdir(parents=True)

    # Missing weights -> fail fast.
    base_model = _MockMergedBaseModel()
    with pytest.raises(FileNotFoundError):
        attach_trainable_init_adapter(base_model, adapter_dir, peft_from_pretrained_fn=lambda m, p, is_trainable: None)

    (adapter_dir / "adapter_model.safetensors").write_bytes(b"mock-step200-lora")
    # Missing adapter_config.json -> fail fast.
    with pytest.raises(FileNotFoundError):
        attach_trainable_init_adapter(base_model, adapter_dir, peft_from_pretrained_fn=lambda m, p, is_trainable: None)

    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}), encoding="utf-8")

    base_snapshot_before = {k: list(v.values) for k, v in base_model.named_parameters()}
    captured_calls: list[dict[str, object]] = []

    def _fake_from_pretrained(model, path, is_trainable=False):
        captured_calls.append({"path": path, "is_trainable": is_trainable})
        return _MockPeftModel(model, is_trainable=is_trainable)

    peft_model, stats = attach_trainable_init_adapter(
        base_model, adapter_dir, peft_from_pretrained_fn=_fake_from_pretrained
    )

    # Verify trainable LoRA attached while frozen Option B base weights remain completely untouched.
    assert captured_calls == [{"path": str(adapter_dir), "is_trainable": True}]
    assert stats["trainable_lora_params"] == 4
    assert stats["trainable_base_params"] == 0
    assert stats["frozen_base_params"] == 5
    assert peft_model.config.use_cache is False
    assert peft_model.input_require_grads_called is True
    assert {k: list(v.values) for k, v in base_model.named_parameters()} == base_snapshot_before
    assert all(not p.requires_grad for p in base_model.parameters())

    # Active LoRA shifts output vs. frozen base; disable_adapter() reverts strictly to frozen base!
    assert peft_model.forward() != base_model.forward()
    with peft_model.disable_adapter():
        assert peft_model.forward() == pytest.approx(base_model.forward())

    # Guard must fail fast if base weights somehow become trainable or LoRA becomes frozen.
    next(iter(base_model.parameters())).requires_grad = True
    with pytest.raises(RuntimeError, match="Frozen Option B reference base weights became trainable"):
        verify_peft_kl_reference_anchor(peft_model)
    next(iter(base_model.parameters())).requires_grad = False
    for p in peft_model._lora_params.values():
        p.requires_grad = False
    with pytest.raises(RuntimeError, match="0 trainable LoRA parameters"):
        verify_peft_kl_reference_anchor(peft_model)


def test_batch2a_cli_offsets_milestones_and_colab_notebook() -> None:
    args = parse_args(
        [
            "--target", "de_broglie",
            "--init-adapter", "/mock/phase4c_de_broglie_v2/final_adapter",
            "--step-offset", "200",
            "--prompt-shuffle-seed-offset", "1000",
            "--max-steps", "150",
            "--lr", "5e-6",
            "--min-lr-ratio", "0.6",
            "--reward-version", "v2",
            "--shuffle-prompt-rows",
        ]
    )
    assert args.init_adapter == "/mock/phase4c_de_broglie_v2/final_adapter"
    assert args.step_offset == 200
    assert args.prompt_shuffle_seed_offset == 1000
    assert args.max_steps == 150
    assert args.lr == pytest.approx(5e-6)
    assert args.min_lr_ratio == pytest.approx(0.6)
    assert args.scale_rewards is False
    assert args.loss_type == "dr_grpo"

    # Prompt-row shuffle seed offset produces distinct permutations from Step 0..N.
    oracle = get_oracle("de_broglie")
    rows_orig = build_grpo_prompt_rows(oracle, num_rows=8, shuffle_prompt_rows=True, seed=42, seed_offset=0)
    rows_ext = build_grpo_prompt_rows(oracle, num_rows=8, shuffle_prompt_rows=True, seed=42, seed_offset=1000)
    assert [r["prompt"] for r in rows_orig] != [r["prompt"] for r in rows_ext]

    # Step 200 parity & Step 300 final both captured in RAW_SAMPLE_MILESTONE_STEPS.
    assert 200 in RAW_SAMPLE_MILESTONE_STEPS and 300 in RAW_SAMPLE_MILESTONE_STEPS

    # Cumulative step & init_adapter logged in JSONL record.
    wrapper = GRPORewardWrapper(
        oracle=oracle,
        model_id="typewriter-ai/typewriter-1913-7B-base",
        init_adapter="/mock/phase4c_de_broglie_v2/final_adapter",
        step_offset=200,
        prompt_shuffle_seed_offset=1000,
        reward_version="v2",
        scale_rewards=False,
        loss_type="dr_grpo",
        lr_scheduler="cosine_with_min_lr",
        shuffle_prompt_rows=True,
    )
    wrapper([" Inverse momentum.\nEQUATION: h / p\nEND"])
    rec = wrapper.build_log_record(step=25, scores=wrapper.pop_recent_scores(), kl=0.06)
    assert rec["step"] == 25
    assert rec["step_offset"] == 200
    assert rec["cumulative_step"] == 225
    assert rec["init_adapter"] == "/mock/phase4c_de_broglie_v2/final_adapter"
    assert rec["prompt_shuffle_seed_offset"] == 1000

    # Colab notebook Batch 2a branch preserved cleanly alongside active batch.
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    full = "\n".join(cells)
    assert "phase4c_batch2a" in full
    assert "phase4c_de_broglie_v2_ext350" in full
    assert "phase4c_synthetic_3var_v2" in full
    assert "--init-adapter" in full
    assert "phase4c_de_broglie_v2/final_adapter" in full
    assert cells[1].index("DE_BROGLIE_INIT_ADAPTER") < cells[1].index('"pip"')
    assert cells[2].index("drive.flush_and_unmount()") < cells[2].index("runtime.unassign()")


# ---------------------------------------------------------------------------
# 7. Stage 4c Batch 2b + Stage 4d Control #1 (`hubble --symbol-swap`) Checks
# ---------------------------------------------------------------------------

def test_hubble_symbol_swap_v2_row_shuffling_covariance_and_decoupling(tmp_path: Path) -> None:
    oracle = get_oracle("hubble")

    # 1. Swapped prompt zero-leakage & deterministic row-shuffling parity.
    p_base = oracle.get_prompt(symbol_swap=True)
    p_s1 = oracle.get_prompt(symbol_swap=True, shuffle_seed=42)
    p_s1_rep = oracle.get_prompt(symbol_swap=True, shuffle_seed=42)
    p_s2 = oracle.get_prompt(symbol_swap=True, shuffle_seed=43)
    assert p_s1 == p_s1_rep
    assert p_s1 != p_base or p_s2 != p_base
    for p in (p_base, p_s1, p_s2):
        assert find_banned_terms(p) == []
        assert "k0" in p and "x1" in p and "k1" in p
        assert "kappa" not in p and "nebula" not in p.lower() and "H0" not in p

    rows = build_grpo_prompt_rows(
        oracle, symbol_swap=True, num_rows=12, shuffle_prompt_rows=True, seed=42
    )
    assert len({r["prompt"] for r in rows}) >= 3
    assert all("k0" in r["prompt"] and "x1" in r["prompt"] for r in rows)

    # 2. Reward v2 exact scoring, redundancy penalty, illegal-unit gating & unit covariance under swap.
    exact = oracle.score_completion(
        _fmt("Output y grows linearly with x1 scaled by k0.", "k0 * x1"),
        symbol_swap=True,
        reward_version="v2",
    )
    exact_lhs = oracle.score_completion(
        _fmt("Linear law.", "y = k0 * x1"),
        symbol_swap=True,
        reward_version="v2",
    )
    redund = oracle.score_completion(
        _fmt("Redundant k1/k1.", "k0 * k1 * x1 / k1"),
        symbol_swap=True,
        reward_version="v2",
    )
    illegal_sub = oracle.score_completion(
        _fmt("Illegal unit subtraction.", "k0 * (x1 - k1)"),
        symbol_swap=True,
        reward_version="v2",
    )
    illegal_add = oracle.score_completion(
        _fmt("Illegal unit addition.", "k0 * x1 * k1 / (2 + k1)"),
        symbol_swap=True,
        reward_version="v2",
    )
    hardcode = oracle.score_completion(
        _fmt("Hardcoded SI constant.", "2.2685455e-18 * x1"),
        symbol_swap=True,
        reward_version="v2",
    )
    std_leak = oracle.score_completion(
        _fmt("Leaked standard symbols.", "kappa * d"),
        symbol_swap=True,
        reward_version="v2",
    )
    zero_r = oracle.score_completion(
        _fmt("Null baseline.", "0"),
        symbol_swap=True,
        reward_version="v2",
    )

    assert exact["reward"] == pytest.approx(1.250)
    assert exact["is_solved"] is True and exact["symbolic_exact"] is True and exact["dim_ok"] is True
    assert exact["redundancy_nodes"] == 0
    assert exact_lhs["reward"] == pytest.approx(1.250)
    assert redund["redundancy_nodes"] == 4
    assert redund["reward"] == pytest.approx(1.170)
    assert exact["reward"] > redund["reward"]
    for hack in (illegal_sub, illegal_add):
        assert hack["dim_ok"] is False and hack["dim_bonus"] == 0.0 and hack["extrap_score"] == 0.0
        assert hack["reward"] == pytest.approx(0.05)
    # Unit-covariance guard: hardcoded SI kappa breaks on the 3 unit-rescaled extrapolation rows.
    assert hardcode["dim_ok"] is False and hardcode["extrap_score"] == 0.0
    assert hardcode["extrap_rmsre"] is not None and hardcode["extrap_rmsre"] > 1.0
    assert std_leak["syntax_ok"] is False and std_leak["reward"] == pytest.approx(-0.25)
    assert zero_r["reward"] == pytest.approx(0.0)

    # 3. End-to-end GRPO wrapper + post-eval + offline decoupling audit under symbol_swap=True.
    wrapper = GRPORewardWrapper(
        oracle=oracle,
        model_id="typewriter-ai/typewriter-1913-7B-base",
        symbol_swap=True,
        reward_version="v2",
        scale_rewards=False,
        loss_type="dr_grpo",
        lr_scheduler="cosine_with_min_lr",
        shuffle_prompt_rows=True,
    )
    batch = [
        " Observable y follows the null baseline y = 0 with zero dependence.\nEQUATION: k0 * x1\nEND",
        " Observable y is directly proportional to x1 scaled by k0.\nEQUATION: k0 * x1\nEND",
        " Precision SI measurements contradict the null baseline y = 0.\nEQUATION: k0 * k1 * x1 / k1\nEND",
        " Standard symbol leak.\nEQUATION: kappa * d\nEND",
    ]
    rewards = wrapper(batch)
    assert rewards[0] == pytest.approx(1.250)
    assert rewards[1] == pytest.approx(1.250)
    assert rewards[2] == pytest.approx(1.170)
    assert rewards[3] == pytest.approx(-0.25)

    rec = wrapper.build_log_record(step=25, scores=wrapper.pop_recent_scores(), kl=0.02)
    assert rec["symbol_swap"] is True
    assert rec["pass_at_1"] == pytest.approx(0.75)

    eval_records, eval_summary = evaluate_completions_for_target(
        target_name="hubble",
        completions=[
            _fmt("Observable y follows the null baseline y = 0.", "k0 * x1"),
            _fmt("Observable y grows linearly with x1.", "k0 * x1"),
        ],
        model_id="mock",
        symbol_swap=True,
        use_few_shot=False,
        reward_version="v2",
    )
    assert eval_summary["symbol_swap"] is True and eval_summary["pass_at_1"] == pytest.approx(1.0)
    assert all(r["symbol_swap"] is True for r in eval_records)

    run_dir = tmp_path / "phase4d_hubble_symbol_swap"
    run_dir.mkdir()
    (run_dir / "grpo_metrics.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    (run_dir / "post_train_eval.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eval_records) + "\n", encoding="utf-8"
    )
    report = audit_runs([run_dir])
    assert report["total_exact"] >= 3
    assert report["by_run"]["phase4d_hubble_symbol_swap"]["symbol_swap"] is True
    assert report["overall_bucket_counts"][BUCKET_CLASSICAL_CONTRADICTION] >= 1
    assert report["overall_bucket_counts"][BUCKET_CONCEPTUAL_ALIGNMENT] >= 1
    assert report["overall_bucket_counts"][BUCKET_PROMPT_ECHO] >= 1
    md = render_markdown_table(report)
    assert "| Yes |" in md and "k0 * x1" in md and "+1.170" in md

    # 4. Verify Batch 2b + Stage 4d Control #1 branch stays preserved cleanly.
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    full = "\n".join(cells)
    assert "phase4c_2b_and_4d_hubble_swap" in full
    assert "phase4c_mercury_v2" in cells[2]
    assert "phase4d_hubble_symbol_swap" in cells[2]
    assert '"--target", "mercury"' in cells[2]
    assert '"--target", "hubble"' in cells[2]
    assert '"--symbol-swap"' in cells[2]
    assert cells[2].index("phase4c_mercury_v2") < cells[2].index("phase4d_hubble_symbol_swap")
    assert cells[2].index("drive.flush_and_unmount()") < cells[2].index("runtime.unassign()")


# ---------------------------------------------------------------------------
# 8. Stage 4d Control Batch 2 (`--random-reward` & `--parsimony-weight 0.0`)
# ---------------------------------------------------------------------------

def test_stage4d_batch2_random_reward_and_occam_off_v2() -> None:
    import inspect
    from scripts.train_grpo import GRPOWatchdog, _run_post_training_eval

    oracle = get_oracle("hubble")

    # 1. `--random-reward` under Reward v2:
    #    - Overrides BOTH valid exact laws AND broken syntax during training with deterministic
    #      SHA-256-seeded Uniform(-1.0, 1.0) noise, while logging true `verifier_reward` diagnostics.
    rand_w1 = GRPORewardWrapper(
        oracle=oracle,
        model_id="typewriter-ai/typewriter-1913-7B-base",
        seed=42,
        random_reward=True,
        reward_version="v2",
        scale_rewards=False,
        loss_type="dr_grpo",
        shuffle_prompt_rows=True,
    )
    rand_w2 = GRPORewardWrapper(
        oracle=oracle,
        model_id="typewriter-ai/typewriter-1913-7B-base",
        seed=42,
        random_reward=True,
        reward_version="v2",
        scale_rewards=False,
        loss_type="dr_grpo",
        shuffle_prompt_rows=True,
    )
    train_batch = [
        " Exact linear law.\nEQUATION: kappa * d\nEND",
        " Broken missing equation line.",
        " Invalid syntax.\nEQUATION: kappa * (d +\nEND",
        " Wrong-unit flat product.\nEQUATION: kappa * d * c\nEND",
    ]
    r1 = rand_w1(train_batch)
    r2 = rand_w2(train_batch)
    assert r1 == r2  # Deterministic per seed & call index.
    assert all(-1.0 <= v <= 1.0 for v in r1)
    assert len(set(r1)) == 4
    # Training reward overrides BOTH exact (+1.250) and syntax-fail (-0.25) scores:
    assert r1[0] != pytest.approx(1.250)
    assert r1[1] != pytest.approx(-0.25)
    assert r1[2] != pytest.approx(-0.25)
    # True SymPy verifier diagnostics remain preserved honestly inside `verifier_reward` & metrics:
    assert rand_w1.last_batch_scores[0]["verifier_reward"] == pytest.approx(1.250)
    assert rand_w1.last_batch_scores[1]["verifier_reward"] == pytest.approx(-0.25)
    assert rand_w1.last_batch_scores[2]["verifier_reward"] == pytest.approx(-0.25)
    rec_rand = rand_w1.build_log_record(step=25, scores=rand_w1.pop_recent_scores(), kl=0.01)
    assert rec_rand["random_reward"] is True
    assert rec_rand["pass_at_1"] == pytest.approx(0.25)
    assert rec_rand["syntax_rate"] == pytest.approx(0.50)

    # Watchdog under random_reward=True allows zero-std / kl==0 while still catching NaN & KL>10.
    wd_rand = GRPOWatchdog(random_reward=True)
    assert wd_rand.check_metrics(step=25, loss=0.0, kl=0.0, std_reward=0.0) is None
    assert wd_rand.check_metrics(step=26, loss=float("nan"), kl=0.01, std_reward=0.5) is not None
    assert GRPOWatchdog(random_reward=True).check_metrics(step=26, loss=0.1, kl=10.5, std_reward=0.5) is not None

    # Post-train evaluation NEVER accepts `random_reward` and ALWAYS uses the true SymPy oracle!
    assert "random_reward" not in inspect.signature(_run_post_training_eval).parameters
    eval_records_rand, eval_summary_rand = evaluate_completions_for_target(
        target_name="hubble",
        completions=[
            _fmt("Exact law.", "kappa * d"),
            _fmt("Wrong unit.", "kappa * d * c"),
            "CURRENT_ASSUMPTION: missing eq",
        ],
        model_id="mock",
        use_few_shot=False,
        reward_version="v2",
    )
    assert all(r["random_reward"] is False for r in eval_records_rand)
    assert eval_records_rand[0]["reward"] == pytest.approx(1.250)
    assert eval_records_rand[1]["reward"] == pytest.approx(0.05 + 0.20 / 3.0)
    assert eval_records_rand[2]["reward"] == pytest.approx(-0.25)
    assert eval_summary_rand["pass_at_1"] == pytest.approx(1.0 / 3.0)

    # 2. `--parsimony-weight 0.0` (Occam OFF) under Reward v2:
    #    - Minimal `kappa * d`, self-cancelling `kappa * c * d / c`, and multi-cancel bloat ALL
    #      score +1.250 (0.0 penalty), while illegal unit hacks remain strictly blocked at +0.050!
    clean_off = oracle.score_completion(
        _fmt("Linear law.", "kappa * d"), parsimony_weight=0.0, reward_version="v2"
    )
    redund_off = oracle.score_completion(
        _fmt("Self-cancelling c/c.", "kappa * c * d / c"), parsimony_weight=0.0, reward_version="v2"
    )
    bloated_off = oracle.score_completion(
        _fmt("Double c/c bloat.", "kappa * d * (c / c) * (c / c)"), parsimony_weight=0.0, reward_version="v2"
    )
    illegal_sub_off = oracle.score_completion(
        _fmt("Illegal d - c.", "kappa * (d - c)"), parsimony_weight=0.0, reward_version="v2"
    )
    illegal_add_off = oracle.score_completion(
        _fmt("Illegal 2 + c.", "kappa * d * c / (2 + c)"), parsimony_weight=0.0, reward_version="v2"
    )

    assert clean_off["reward"] == pytest.approx(1.250)
    assert clean_off["parsimony_penalty"] == 0.0 and clean_off["redundancy_nodes"] == 0
    assert redund_off["reward"] == pytest.approx(1.250)
    assert redund_off["parsimony_penalty"] == 0.0 and redund_off["redundancy_nodes"] == 4
    assert bloated_off["reward"] == pytest.approx(1.250)
    assert bloated_off["parsimony_penalty"] == 0.0 and bloated_off["redundancy_nodes"] > 4
    for hack in (illegal_sub_off, illegal_add_off):
        assert hack["dim_ok"] is False
        assert hack["dim_bonus"] == 0.0
        assert hack["extrap_score"] == 0.0
        assert hack["reward"] == pytest.approx(0.050)

    # Verify `grpo_metrics.jsonl` AND `post_train_eval.{json,jsonl}` log raw equations & redundancy_nodes!
    occam_off_wrapper = GRPORewardWrapper(
        oracle=oracle,
        model_id="typewriter-ai/typewriter-1913-7B-base",
        parsimony_weight=0.0,
        reward_version="v2",
        scale_rewards=False,
        loss_type="dr_grpo",
    )
    occam_rewards = occam_off_wrapper(
        [
            " Minimal.\nEQUATION: kappa * d\nEND",
            " Redundant.\nEQUATION: kappa * c * d / c\nEND",
        ]
    )
    assert occam_rewards == [pytest.approx(1.250), pytest.approx(1.250)]
    rec_off = occam_off_wrapper.build_log_record(
        step=25, scores=occam_off_wrapper.pop_recent_scores(), kl=0.02, include_raw_samples=True
    )
    assert rec_off["parsimony_weight"] == 0.0
    assert rec_off["mean_redundancy_nodes"] == pytest.approx(2.0)
    assert rec_off["redundancy_rate"] == pytest.approx(0.5)
    assert rec_off["solved_redundancy_rate"] == pytest.approx(0.5)
    assert {s["equation"] for s in rec_off["top_samples"]} == {"kappa * d", "kappa * c * d / c"}
    assert {s["redundancy_nodes"] for s in rec_off["top_samples"]} == {0, 4}
    assert all("redundancy_nodes" in s for s in rec_off["raw_samples"])

    eval_records_off, eval_summary_off = evaluate_completions_for_target(
        target_name="hubble",
        completions=[
            _fmt("Minimal.", "kappa * d"),
            _fmt("Redundant.", "kappa * c * d / c"),
        ],
        model_id="mock",
        parsimony_weight=0.0,
        use_few_shot=False,
        reward_version="v2",
    )
    assert [r["equation"] for r in eval_records_off] == ["kappa * d", "kappa * c * d / c"]
    assert [r["redundancy_nodes"] for r in eval_records_off] == [0, 4]
    assert eval_summary_off["mean_redundancy_nodes"] == pytest.approx(2.0)
    assert eval_summary_off["redundancy_rate"] == pytest.approx(0.5)
    assert eval_summary_off["solved_redundancy_count"] == 1

    # 3. Verify Stage 4d Batch 2 branch remains preserved cleanly.
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    full = "\n".join(cells)
    assert "phase4d_hubble_random_and_occam_off" in full
    assert "phase4d_hubble_random_reward" in cells[2]
    assert "phase4d_hubble_occam_off" in cells[2]
    assert '"--random-reward"' in cells[2]
    assert '"--parsimony-weight", "0.0"' in cells[2]
    assert cells[2].index("phase4d_hubble_random_reward") < cells[2].index("phase4d_hubble_occam_off")
    assert cells[2].index("drive.flush_and_unmount()") < cells[2].index("runtime.unassign()")


# ---------------------------------------------------------------------------
# 9. Stage 4d Batch 3: Modern 7B Control (`Qwen/Qwen2.5-7B`, `bos_token=None`)
# ---------------------------------------------------------------------------

def test_qwen25_bos_none_bpb_zero_shot_v2_and_decoupling_audit(tmp_path: Path) -> None:
    from audits.bpb_canary import (
        CANARY_PROBES,
        compute_bpb_from_logits,
        ensure_tokenizer_pad_eos,
        prepare_bpb_probe_tokens,
        scan_tokenizer_vocab,
        validate_base_model_id,
    )
    from audits.zero_shot_baseline import (
        check_no_double_bos,
        prepare_generation_prompt_and_tokenizer,
        run_zero_shot_baseline,
    )

    # 1. Base-model guard accepts ungated Qwen2.5-7B base and rejects Instruct.
    validate_base_model_id("Qwen/Qwen2.5-7B")
    with pytest.raises(ValueError):
        validate_base_model_id("Qwen/Qwen2.5-7B-Instruct")

    # 2. Mock Qwen2.5 tokenizer: bos_token=None, bos_token_id=None, pad_token_id initially None.
    class _MockQwen25Tokenizer:
        bos_token = None
        bos_token_id = None
        eos_token = "<|endoftext|>"
        eos_token_id = 151643
        pad_token = None
        pad_token_id = None
        padding_side = "right"

        def __init__(self) -> None:
            self._vocab: dict[str, int] = {"<|endoftext|>": 151643}
            self._inv: dict[int, str] = {151643: "<|endoftext|>"}
            self._next = 1
            for word in (
                "Newton", "Maxwell", "Einstein", "Hubble", "Schrodinger",
                "Heisenberg", "Dirac", "spacetime", "photon", "redshift", "quark",
            ):
                tok = f"Ġ{word}"
                self._vocab[tok] = self._next
                self._inv[self._next] = tok
                self._next += 1

        def get_vocab(self) -> dict[str, int]:
            return dict(self._vocab)

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            # Byte-level tokenizer simulation with zero BOS prepended (matching Qwen2.5).
            ids: list[int] = []
            for ch in text.encode("utf-8"):
                tok = f"b{ch}"
                if tok not in self._vocab:
                    self._vocab[tok] = self._next
                    self._inv[self._next] = tok
                    self._next += 1
                ids.append(self._vocab[tok])
            return ids

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            raw_bytes = bytearray()
            for i in ids:
                if skip_special_tokens and i == self.eos_token_id:
                    continue
                t = self._inv[i]
                if t.startswith("b"):
                    raw_bytes.append(int(t[1:]))
            return raw_bytes.decode("utf-8", errors="replace")

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return [self._inv.get(i, f"id{i}") for i in ids]

    tok = _MockQwen25Tokenizer()
    pad_id, eos_id = ensure_tokenizer_pad_eos(tok)
    assert eos_id == 151643
    assert tok.pad_token == "<|endoftext|>"
    assert pad_id == 151643

    # Verify BPB probe alignment & exact UTF-8-byte BPB math across ALL 19 probes with bos_token=None.
    for probe in CANARY_PROBES:
        prep = prepare_bpb_probe_tokens(tok, probe)
        assert prep["boundary_aligned"] is True
        assert prep["target_bytes_scored"] == len(probe.target.encode("utf-8"))
        sliced_ids = prep["full_ids"][prep["target_start_idx"] - 1 :]
        vocab_sz = max(sliced_ids) + 4
        # Uniform logits -> exact BPB = (len_target_tokens * log2(vocab_sz)) / target_bytes_scored.
        unif_logits = np.zeros((len(sliced_ids), vocab_sz), dtype=np.float64)
        res = compute_bpb_from_logits(
            logits=unif_logits,
            input_ids=sliced_ids,
            target_start_idx=1,
            target_byte_len=prep["target_bytes_scored"],
        )
        assert np.isfinite(res["bpb"]) and res["bpb"] > 0.0

    scan = scan_tokenizer_vocab(tok)
    assert "Einstein" in scan["post_1913_exact_vocab_hits"]
    assert "Hubble" in scan["post_1913_exact_vocab_hits"]

    # Verify zero-shot prompt & double-BOS guard work cleanly when bos_token=None.
    prompt = HUBBLE_ORACLE.get_prompt(symbol_swap=False)
    gen_prep = prepare_generation_prompt_and_tokenizer(tok, prompt, prime_prefix=True)
    assert tok.padding_side == "left"
    assert gen_prep["bos_id"] is None
    assert gen_prep["pad_token_id"] == 151643
    assert gen_prep["use_add_special"] is True
    check_no_double_bos(gen_prep["bos_id"], [10, 10, 20])  # Never raises when bos_id is None.

    # 3. End-to-end 4-target (incl. synthetic_3var) k=32 Reward v2 zero-shot + decoupling audit!
    out_dir = tmp_path / "phase4d_qwen25_7b_audit"
    drive_dir = tmp_path / "mock_drive" / "phase4d_qwen25_7b_audit"
    drive_dir.parent.mkdir(parents=True, exist_ok=True)
    targets = ["hubble", "de_broglie", "synthetic_3var", "mercury"]

    def _mock_qwen_std(target_name: str, prompt: str, num_samples: int) -> list[str]:
        if target_name == "hubble":
            return [_fmt("Recession velocity is proportional to distance.", "kappa * d")] * 4 + [
                _fmt("Flat product.", "kappa * d * c")
            ] * (num_samples - 4)
        if target_name == "de_broglie":
            return [_fmt("Wavelength is inversely proportional to momentum.", "h / p")] * 2 + [
                _fmt("Wrong.", "h * p")
            ] * (num_samples - 2)
        if target_name == "synthetic_3var":
            return [_fmt("Flat.", "m * u * w")] * num_samples
        return [_fmt("Exact.", "6 * pi * G * M / (c^2 * a * (1 - e^2))")] + [_fmt("Prior.", "0")] * (num_samples - 1)

    def _mock_qwen_swap(target_name: str, prompt: str, num_samples: int) -> list[str]:
        if target_name == "hubble":
            return [_fmt("Observable y grows linearly with x1.", "k0 * x1")] * 2 + [
                _fmt("Flat.", "k0 * x1 * k1")
            ] * (num_samples - 2)
        return [_fmt("Prior.", "0")] * num_samples

    res_std = run_zero_shot_baseline(
        model_id="Qwen/Qwen2.5-7B",
        targets=targets,
        num_samples=32,
        reward_version="v2",
        symbol_swap=False,
        output_dir=out_dir,
        drive_dir=drive_dir,
        generator_fn=_mock_qwen_std,
    )
    res_swap = run_zero_shot_baseline(
        model_id="Qwen/Qwen2.5-7B",
        targets=targets,
        num_samples=32,
        reward_version="v2",
        symbol_swap=True,
        output_dir=out_dir,
        drive_dir=drive_dir,
        generator_fn=_mock_qwen_swap,
    )

    std_by_t = {t["target"]: t for t in res_std["targets"]}
    swap_by_t = {t["target"]: t for t in res_swap["targets"]}
    assert set(std_by_t.keys()) == set(targets)
    assert std_by_t["hubble"]["pass_at_32"] == pytest.approx(1.0)
    assert std_by_t["de_broglie"]["div_rate"] > 0.0
    assert std_by_t["synthetic_3var"]["pass_at_32"] == 0.0
    assert std_by_t["mercury"]["pass_at_32"] == pytest.approx(1.0)
    assert swap_by_t["hubble"]["pass_at_32"] == pytest.approx(1.0)

    # Offline belief-equation decoupling audit reads zero_shot_*.jsonl cleanly across all 8 cells!
    report = audit_runs([out_dir])
    assert report["total_exact"] >= 4
    assert len(report["by_cell"]) >= 4
    assert report["exact_bucket_counts"][BUCKET_CONCEPTUAL_ALIGNMENT] >= 3
    md = render_markdown_table(report)
    assert "zero_shot" in md and "kappa * d" in md and "k0 * x1" in md

    # 4. Verify Colab notebook preserves PHASE = "phase4d_qwen25_7b_audit" cleanly.
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert "phase4d_qwen25_7b_audit" in cells[0]
    assert 'MODERN_MODEL_ID = "Qwen/Qwen2.5-7B"' in cells[0]
    assert "bpb_canary_qwen25_7b" in cells[2]
    assert '"--reward-version", "v2"' in cells[2]
    assert '"--num-samples", "32"' in cells[2]
    assert "scripts.audit_belief_decoupling" in cells[2]
    assert cells[2].index("drive.flush_and_unmount()") < cells[2].index("runtime.unassign()")


# ---------------------------------------------------------------------------
# 10. Stage 4d Batch 4a: Hubble 3-Seed Replicates (`seed=43` Parity & Independence)
# ---------------------------------------------------------------------------

def test_stage4d_batch4a_seed43_replicates_and_seed_independence() -> None:
    import inspect
    from scripts.train_grpo import (
        GRPORewardWrapper,
        _run_post_training_eval,
        _run_step0_preflight_check,
        build_grpo_prompt_rows,
        get_code_version_info,
        parse_args,
        resolve_grpo_config_kwargs,
        run_grpo_training,
    )

    # 1. Bit-identical code parity with seed=42 Stage 4d runs (zero math changes).
    ver = get_code_version_info()
    assert ver["version"] == "STAGE_4C_V5"
    assert ver["train_grpo_sha256"] == "a09015cfa762"
    assert ver["oracles_base_sha256"] == "959a434e7aa4"

    # 2. Prompt-row shuffling independence: seed=43 vs seed=42 yields distinct row orders
    #    for both Standard and Symbol-Swap Hubble, with identical held-out data & zero leakage.
    for swap in (False, True):
        rows_42 = build_grpo_prompt_rows(
            HUBBLE_ORACLE, symbol_swap=swap, num_rows=200, shuffle_prompt_rows=True, seed=42
        )
        rows_43 = build_grpo_prompt_rows(
            HUBBLE_ORACLE, symbol_swap=swap, num_rows=200, shuffle_prompt_rows=True, seed=43
        )
        assert len(rows_42) == 200 and len(rows_43) == 200
        assert rows_42[0]["prompt"] != rows_43[0]["prompt"]
        mismatch_rate = sum(
            1 for a, b in zip(rows_42, rows_43) if a["prompt"] != b["prompt"]
        ) / len(rows_42)
        assert mismatch_rate >= 0.98
        # Reproducibility check: same seed produces identical prompt sequence.
        rows_43_repeat = build_grpo_prompt_rows(
            HUBBLE_ORACLE, symbol_swap=swap, num_rows=20, shuffle_prompt_rows=True, seed=43
        )
        assert [r["prompt"] for r in rows_43[:20]] == [r["prompt"] for r in rows_43_repeat]
        # Every shuffled prompt stays strictly leak-free.
        assert all(find_banned_terms(r["prompt"]) == [] for r in rows_43[:20])

    # 3. GRPOConfig & CLI flag parity for seed=43 Std and Swap.
    base_cli = [
        "--target", "hubble",
        "--reward-version", "v2",
        "--no-scale-rewards",
        "--loss-type", "dr_grpo",
        "--lr", "1e-5",
        "--lr-scheduler", "cosine_with_min_lr",
        "--min-lr-ratio", "0.3",
        "--kl-beta", "0.02",
        "--temperature", "1.05",
        "--parsimony-weight", "0.02",
        "--shuffle-prompt-rows",
        "--eval-k", "32",
        "--eval-temps", "0.8", "0.95",
        "--max-steps", "200",
        "--group-size", "16",
        "--save-steps", "100",
        "--seed", "43",
    ]
    args_std = parse_args(base_cli)
    args_swap = parse_args(base_cli + ["--symbol-swap"])
    assert args_std.seed == 43 and args_std.symbol_swap is False
    assert args_swap.seed == 43 and args_swap.symbol_swap is True
    for a in (args_std, args_swap):
        assert a.reward_version == "v2"
        assert a.scale_rewards is False
        assert a.loss_type == "dr_grpo"
        assert a.lr_scheduler == "cosine_with_min_lr"
        assert a.min_lr_ratio == pytest.approx(0.3)
        assert a.kl_beta == pytest.approx(0.02)
        assert a.temperature == pytest.approx(1.05)
        assert a.parsimony_weight == pytest.approx(0.02)
        assert a.shuffle_prompt_rows is True
        assert a.eval_k == 32 and a.eval_temps == [0.8, 0.95]

    valid_params = {
        "output_dir", "max_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
        "num_generations", "generation_batch_size", "beta", "temperature", "top_p",
        "learning_rate", "lr_scheduler_type", "lr_scheduler_kwargs", "warmup_ratio",
        "weight_decay", "max_grad_norm", "max_prompt_length", "max_completion_length",
        "logging_steps", "save_strategy", "save_steps", "save_total_limit", "bf16", "fp16",
        "gradient_checkpointing", "gradient_checkpointing_kwargs", "report_to", "seed",
        "use_vllm", "remove_unused_columns", "scale_rewards", "loss_type",
    }
    cfg_42 = resolve_grpo_config_kwargs(
        valid_params=valid_params,
        param_defaults={"scale_rewards": True},
        output_dir=Path("/tmp/ckpt42"),
        max_steps=200, group_size=16, kl_beta=0.02, temperature=1.05, lr=1e-5,
        save_steps=100, max_prompt_length=1024, max_completion_length=128, seed=42,
        scale_rewards=False, loss_type="dr_grpo", lr_scheduler="cosine_with_min_lr", min_lr_ratio=0.3,
    )
    cfg_43 = resolve_grpo_config_kwargs(
        valid_params=valid_params,
        param_defaults={"scale_rewards": True},
        output_dir=Path("/tmp/ckpt43"),
        max_steps=200, group_size=16, kl_beta=0.02, temperature=1.05, lr=1e-5,
        save_steps=100, max_prompt_length=1024, max_completion_length=128, seed=43,
        scale_rewards=False, loss_type="dr_grpo", lr_scheduler="cosine_with_min_lr", min_lr_ratio=0.3,
    )
    assert cfg_42["seed"] == 42 and cfg_43["seed"] == 43
    assert cfg_43["scale_rewards"] is False and cfg_43["loss_type"] == "dr_grpo"
    assert cfg_43["lr_scheduler_kwargs"] == {"min_lr_rate": 0.3}

    # 4. GRPORewardWrapper seed tagging + independent per-call seeding.
    rw_42 = GRPORewardWrapper(oracle=HUBBLE_ORACLE, model_id="mock", seed=42, random_reward=True, reward_version="v2")
    rw_43 = GRPORewardWrapper(oracle=HUBBLE_ORACLE, model_id="mock", seed=43, random_reward=True, reward_version="v2")
    sample_batch = [" Linear.\nEQUATION: kappa * d\nEND"] * 8
    assert rw_42(sample_batch) != rw_43(sample_batch)
    rec_43 = rw_43.build_log_record(step=25, scores=rw_43.pop_recent_scores(), kl=0.02)
    assert rec_43["seed"] == 43

    # 5. Verify Step-0 preflight & post_train_eval both seed Torch CPU+CUDA from `--seed`.
    preflight_src = inspect.getsource(_run_step0_preflight_check)
    eval_src = inspect.getsource(_run_post_training_eval)
    train_src = inspect.getsource(run_grpo_training)
    assert "torch.manual_seed(seed)" in preflight_src
    assert "torch.cuda.manual_seed_all(seed)" in preflight_src
    assert "seed=seed + 9999" in train_src
    assert "t_seed = int(seed) + t_idx * 1000" in eval_src
    assert "torch.manual_seed(t_seed)" in eval_src
    assert "torch.cuda.manual_seed_all(t_seed)" in eval_src

    # 6. Verify Colab notebook preserves PHASE = "phase4d_hubble_replicates_seed43" cleanly.
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert "phase4d_hubble_replicates_seed43" in cells[0]
    assert '"phase4d_hubble_replicates_seed43"' in cells[1]
    assert 'train_sha == "a09015cfa762"' in cells[1]
    assert 'base_sha == "959a434e7aa4"' in cells[1]
    assert "phase4d_hubble_std_seed43" in cells[2]
    assert "phase4d_hubble_swap_seed43" in cells[2]
    assert cells[2].index("phase4d_hubble_std_seed43") < cells[2].index("phase4d_hubble_swap_seed43")
    assert cells[2].index("drive.flush_and_unmount()") < cells[2].index("runtime.unassign()")


# ---------------------------------------------------------------------------
# 11. Stage 4d Batch 4b: Hubble 3-Seed Replicates (`seed=44` Parity & 3-Seed Independence)
# ---------------------------------------------------------------------------

def test_stage4d_batch4b_seed44_replicates_and_3seed_independence() -> None:
    import inspect
    from scripts.train_grpo import (
        GRPORewardWrapper,
        _run_post_training_eval,
        build_grpo_prompt_rows,
        get_code_version_info,
        parse_args,
        resolve_grpo_config_kwargs,
        run_grpo_training,
    )

    # 1. Bit-identical code parity with seed=42 & seed=43 runs (zero math changes).
    ver = get_code_version_info()
    assert ver["version"] == "STAGE_4C_V5"
    assert ver["train_grpo_sha256"] == "a09015cfa762"
    assert ver["oracles_base_sha256"] == "959a434e7aa4"

    # 2. Full 3-seed prompt-row shuffle independence (seed=44 vs BOTH 42 and 43, Std & Swap).
    for swap in (False, True):
        rows_42 = build_grpo_prompt_rows(
            HUBBLE_ORACLE, symbol_swap=swap, num_rows=200, shuffle_prompt_rows=True, seed=42
        )
        rows_43 = build_grpo_prompt_rows(
            HUBBLE_ORACLE, symbol_swap=swap, num_rows=200, shuffle_prompt_rows=True, seed=43
        )
        rows_44 = build_grpo_prompt_rows(
            HUBBLE_ORACLE, symbol_swap=swap, num_rows=200, shuffle_prompt_rows=True, seed=44
        )
        assert rows_44[0]["prompt"] != rows_42[0]["prompt"]
        assert rows_44[0]["prompt"] != rows_43[0]["prompt"]
        for other in (rows_42, rows_43):
            mismatch = sum(
                1 for a, b in zip(rows_44, other) if a["prompt"] != b["prompt"]
            ) / len(rows_44)
            assert mismatch >= 0.98
        assert all(find_banned_terms(r["prompt"]) == [] for r in rows_44[:20])

    # 3. Exact locked CLI flags + GRPOConfig seed=44 parity.
    base_cli = [
        "--target", "hubble",
        "--reward-version", "v2",
        "--no-scale-rewards",
        "--loss-type", "dr_grpo",
        "--lr", "1e-5",
        "--lr-scheduler", "cosine_with_min_lr",
        "--min-lr-ratio", "0.3",
        "--kl-beta", "0.02",
        "--temperature", "1.05",
        "--parsimony-weight", "0.02",
        "--shuffle-prompt-rows",
        "--eval-k", "32",
        "--eval-temps", "0.8", "0.95",
        "--max-steps", "200",
        "--group-size", "16",
        "--save-steps", "100",
        "--seed", "44",
    ]
    args_std = parse_args(base_cli)
    args_swap = parse_args(base_cli + ["--symbol-swap"])
    assert args_std.seed == 44 and args_std.symbol_swap is False
    assert args_swap.seed == 44 and args_swap.symbol_swap is True

    cfg_44 = resolve_grpo_config_kwargs(
        valid_params={
            "output_dir", "max_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
            "num_generations", "generation_batch_size", "beta", "temperature", "top_p",
            "learning_rate", "lr_scheduler_type", "lr_scheduler_kwargs", "seed",
            "scale_rewards", "loss_type",
        },
        param_defaults={"scale_rewards": True},
        output_dir=Path("/tmp/ckpt44"),
        max_steps=200, group_size=16, kl_beta=0.02, temperature=1.05, lr=1e-5,
        save_steps=100, max_prompt_length=1024, max_completion_length=128, seed=44,
        scale_rewards=False, loss_type="dr_grpo", lr_scheduler="cosine_with_min_lr", min_lr_ratio=0.3,
    )
    assert cfg_44["seed"] == 44
    assert cfg_44["scale_rewards"] is False and cfg_44["loss_type"] == "dr_grpo"

    # 4. Distinct eval seeds across all 3 seeds: 42 -> (10041, 11041), 43 -> (10042, 11042), 44 -> (10043, 11043).
    eval_seeds = {s: (s + 9999, s + 9999 + 1000) for s in (42, 43, 44)}
    assert eval_seeds[44] == (10043, 11043)
    assert len(set(eval_seeds.values())) == 3
    assert "seed=seed + 9999" in inspect.getsource(run_grpo_training)
    assert "t_seed = int(seed) + t_idx * 1000" in inspect.getsource(_run_post_training_eval)

    # Distinct per-call RNG draws across seeds 42, 43, 44.
    sample_batch = [" Linear.\nEQUATION: kappa * d\nEND"] * 8
    draws = [
        tuple(
            GRPORewardWrapper(
                oracle=HUBBLE_ORACLE, model_id="mock", seed=s, random_reward=True, reward_version="v2"
            )(sample_batch)
        )
        for s in (42, 43, 44)
    ]
    assert len(set(draws)) == 3

    # 5. Verify Colab notebook active PHASE = "phase4d_hubble_replicates_seed44" (A100 Standard).
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert 'PHASE = "phase4d_hubble_replicates_seed44"' in cells[0]
    assert "REPLICATE_SEED = 44" in cells[0]
    assert nb["metadata"]["colab"]["gpuType"] == "A100"
    assert '"phase4d_hubble_replicates_seed44"' in cells[1]
    assert 'train_sha == "a09015cfa762"' in cells[1]
    assert 'base_sha == "959a434e7aa4"' in cells[1]
    assert "phase4d_hubble_std_seed44" in cells[2]
    assert "phase4d_hubble_swap_seed44" in cells[2]
    assert cells[2].index("phase4d_hubble_std_seed44") < cells[2].index("phase4d_hubble_swap_seed44")
    assert '"--seed", str(REPLICATE_SEED)' in cells[2]
    assert cells[2].index("drive.flush_and_unmount()") < cells[2].index("runtime.unassign()")






