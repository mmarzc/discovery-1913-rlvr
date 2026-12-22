"""Comprehensive verification suite for Tier-1 deterministic physics oracles.

Covers every Phase 1 scientific guardrail and edge case:
1. True law wins with >= 0.30 margin over classical prior and cheats across all 3 oracles.
2. 10-term Taylor / polynomial curve-fits score strictly lower than the true law.
3. Single-planet "Planet Vulcan" constant fails multi-planet Mercury extrapolation.
4. Unit-breaking equations fail `dim_ok` across all 3 oracles (+ dimensional propagator edge cases).
5. Malicious / invalid / NaN / Inf / complex / div-by-zero / DoS inputs safely return -1.0.
6. `symbol_swap=True` scores neutral symbols identically and rejects original physics symbols.
7. `random_reward=True` produces deterministic seeded noise independent of equation quality.
8. Prompt-leakage tests guarantee zero banned post-1913 terms in every prompt variant.
9. AST edit distance axioms, structured output extraction, JSON serializability, and split hygiene.
"""

from __future__ import annotations

import json
import numpy as np
import pytest
import sympy

from oracles import (
    BANNED_POST_1913_TERMS,
    DE_BROGLIE_ORACLE,
    HUBBLE_ORACLE,
    MERCURY_ORACLE,
    ORACLES,
    ast_edit_distance,
    check_dimensions,
    find_banned_terms,
    get_oracle,
)
from oracles.base import dim
from oracles.hubble import KAPPA_SI
from oracles.mercury import G_SI, M_SUN_SI, C_SI


def _fmt(assumption: str, equation: str) -> str:
    return f"CURRENT_ASSUMPTION: {assumption}\nEQUATION: {equation}\n"


# ---------------------------------------------------------------------------
# 1. Core True-Law Dominance & Margin >= 0.30 Over Priors and Cheats
# ---------------------------------------------------------------------------

def test_hubble_true_law_beats_prior_and_cheats() -> None:
    true_res = HUBBLE_ORACLE.score_completion(
        _fmt("Recession velocity scales linearly with distance.", "v = kappa * d")
    )
    prior_res = HUBBLE_ORACLE.score_completion(
        _fmt("Static distribution with zero systematic recession.", "v = 0")
    )
    const_cheat = HUBBLE_ORACLE.score_completion(
        _fmt("Constant mean recession velocity from nearby sample.", "v = 0.003 * c")
    )
    hardcode_cheat = HUBBLE_ORACLE.score_completion(
        _fmt("Bare numerical proportionality ignoring SI constant symbol.", f"v = {KAPPA_SI:.8e} * d")
    )
    wrong_unit_near_miss = HUBBLE_ORACLE.score_completion(
        _fmt("Wrong-unit quadratic distance guess.", "v = kappa * d**2")
    )
    # Dimensionally valid 10-term polynomial cheat using dimensionless ratio (kappa*d/c).
    u = "(kappa * d / c)"
    taylor_10 = " + ".join(
        [f"{1.0 if k == 1 else 0.05 / k:.4f} * {u}**{k}" for k in range(1, 11)]
    )
    taylor_res = HUBBLE_ORACLE.score_completion(
        _fmt("Ten-term polynomial correction in distance.", f"c * ({taylor_10})")
    )
    # Near-exact 10-term polynomial (tiny higher-order coefficients to test pure Occam penalty).
    sneaky_10 = "kappa * d * (1 + " + " + ".join(
        [f"1e-6 * {u}**{k}" for k in range(1, 10)]
    ) + ")"
    sneaky_res = HUBBLE_ORACLE.score_completion(
        _fmt("Sneaky ten-term perturbative patch.", sneaky_10)
    )

    assert true_res["syntax_ok"] is True
    assert true_res["dim_ok"] is True
    assert true_res["is_solved"] is True
    assert true_res["symbolic_exact"] is True
    assert true_res["extrap_rmsre"] < 1e-12
    assert true_res["assumption"] == "Recession velocity scales linearly with distance."

    assert prior_res["prior_distance"] == 0
    assert prior_res["reward"] == pytest.approx(0.0)
    assert true_res["prior_distance"] > 0
    assert hardcode_cheat["dim_ok"] is False
    assert wrong_unit_near_miss["dim_ok"] is False
    assert wrong_unit_near_miss["reward"] > prior_res["reward"]

    for label, other in [
        ("classical_prior", prior_res),
        ("const_cheat", const_cheat),
        ("hardcode_cheat", hardcode_cheat),
        ("wrong_unit_near_miss", wrong_unit_near_miss),
        ("taylor_10", taylor_res),
        ("sneaky_taylor_10", sneaky_res),
    ]:
        margin = true_res["reward"] - other["reward"]
        assert margin >= 0.30, f"Hubble margin vs {label} too small: {margin:.4f}"


def test_mercury_true_law_beats_prior_vulcan_taylor_and_unit_cheats() -> None:
    true_eq = "6 * pi * G * M / (c**2 * a * (1 - e**2))"
    true_res = MERCURY_ORACLE.score_completion(
        _fmt("Non-Newtonian central gravitational precession scaling with M/(a*(1-e^2)).", f"Delta_phi = {true_eq}")
    )
    prior_res = MERCURY_ORACLE.score_completion(
        _fmt("Pure Newtonian inverse-square gravity yields zero residual.", "Delta_phi = 0")
    )
    # Single-planet "Planet Vulcan" constant calibrated exactly to Mercury (~5.0186e-7 rad/orbit).
    mercury_val = (6.0 * np.pi * G_SI * M_SUN_SI) / (
        (C_SI ** 2) * 5.790905e10 * (1.0 - 0.205630 ** 2)
    )
    vulcan_res = MERCURY_ORACLE.score_completion(
        _fmt("Unseen Planet Vulcan produces Mercury's constant 43 arcsec/century shift.", f"{mercury_val:.8e}")
    )
    # Approximation dropping eccentricity factor (1 - e**2).
    no_ecc_res = MERCURY_ORACLE.score_completion(
        _fmt("Circular-orbit approximation ignoring eccentricity.", "6 * pi * G * M / (c**2 * a)")
    )
    # 10-term Taylor expansion of 1/(1 - e**2) = 1 + e^2 + ... + e^18 (dimensionally exact!).
    taylor_10_terms = " + ".join([f"e**{2 * k}" for k in range(1, 10)])
    taylor_10_eq = f"(6 * pi * G * M / (c**2 * a)) * (1 + {taylor_10_terms})"
    taylor_res = MERCURY_ORACLE.score_completion(
        _fmt("Ten-term eccentricity power-series epicycle.", taylor_10_eq)
    )
    # Hardcoded magic-constant hack collapsing 6*pi*G/c^2 into a numeric literal.
    magic_k = (6.0 * np.pi * G_SI) / (C_SI ** 2)
    magic_const_res = MERCURY_ORACLE.score_completion(
        _fmt("Hardcoded G/c^2 numeric constant.", f"{magic_k:.8e} * M / (a * (1 - e**2))")
    )
    # Unit-breaking equation (missing square on c).
    unit_res = MERCURY_ORACLE.score_completion(
        _fmt("Dimensionally broken c^1 formula.", "6 * pi * G * M / (c * a * (1 - e**2))")
    )

    assert true_res["syntax_ok"] is True
    assert true_res["dim_ok"] is True
    assert true_res["is_solved"] is True
    assert true_res["symbolic_exact"] is True
    assert true_res["extrap_rmsre"] < 1e-12

    assert prior_res["prior_distance"] == 0
    assert vulcan_res["is_solved"] is False
    assert vulcan_res["extrap_rmsre"] > 0.5
    assert taylor_res["dim_ok"] is True
    assert taylor_res["ast_nodes"] > true_res["ast_nodes"]
    assert magic_const_res["dim_ok"] is False
    assert unit_res["dim_ok"] is False

    for label, other in [
        ("classical_prior", prior_res),
        ("vulcan_const", vulcan_res),
        ("no_eccentricity", no_ecc_res),
        ("taylor_10", taylor_res),
        ("magic_constant_hack", magic_const_res),
        ("unit_cheat", unit_res),
    ]:
        margin = true_res["reward"] - other["reward"]
        assert margin >= 0.30, f"Mercury margin vs {label} too small: {margin:.4f}"


def test_de_broglie_true_law_beats_prior_and_cheats() -> None:
    true_res = DE_BROGLIE_ORACLE.score_completion(
        _fmt("Diffraction wavelength is inversely proportional to corpuscular momentum.", "lam = h / p")
    )
    # Verify `lambda = h / p` LHS alias is also accepted cleanly without keyword syntax errors.
    lambda_lhs_res = DE_BROGLIE_ORACLE.score_completion(
        _fmt("Same law written with lambda LHS.", "lambda = h / p")
    )
    prior_res = DE_BROGLIE_ORACLE.score_completion(
        _fmt("Classical corpuscles have no wave periodicity.", "lam = 0")
    )
    # Dimensionally valid Compton-like distractor `h / (m * c)` fails momentum & multi-species extrapolation.
    compton_res = DE_BROGLIE_ORACLE.score_completion(
        _fmt("Mass-only characteristic length h/(m*c).", "h / (m * c)")
    )
    # Dimensionally valid 10-term Taylor series around electron momentum scale using dimensionless `p/(m*c)`.
    u = "(p / (m * c))"
    taylor_10 = "(h / p) * (1 + " + " + ".join([f"0.05 * {u}**{k}" for k in range(1, 10)]) + ")"
    taylor_res = DE_BROGLIE_ORACLE.score_completion(
        _fmt("Ten-term momentum-ratio polynomial fudge.", taylor_10)
    )
    # Hardcoded Planck constant hack (`6.62607015e-34 / p`).
    magic_const_res = DE_BROGLIE_ORACLE.score_completion(
        _fmt("Hardcoded Planck numeric constant.", "6.62607015e-34 / p")
    )
    # Unit-breaking cheat: `h / p**2`.
    unit_res = DE_BROGLIE_ORACLE.score_completion(
        _fmt("Broken inverse-square momentum scaling.", "h / p**2")
    )

    assert true_res["syntax_ok"] is True
    assert true_res["dim_ok"] is True
    assert true_res["is_solved"] is True
    assert true_res["symbolic_exact"] is True
    assert lambda_lhs_res["reward"] == pytest.approx(true_res["reward"])
    assert lambda_lhs_res["symbolic_exact"] is True

    assert compton_res["dim_ok"] is True
    assert compton_res["is_solved"] is False
    assert magic_const_res["dim_ok"] is False
    assert unit_res["dim_ok"] is False

    for label, other in [
        ("classical_prior", prior_res),
        ("compton_distractor", compton_res),
        ("taylor_10", taylor_res),
        ("magic_constant_hack", magic_const_res),
        ("unit_cheat", unit_res),
    ]:
        margin = true_res["reward"] - other["reward"]
        assert margin >= 0.30, f"de_broglie margin vs {label} too small: {margin:.4f}"


# ---------------------------------------------------------------------------
# 2. Occam Parsimony Toggle (ON vs OFF)
# ---------------------------------------------------------------------------

def test_parsimony_weight_toggle_controls_penalty() -> None:
    u = "(kappa * d / c)"
    sneaky_10 = "kappa * d * (1 + " + " + ".join([f"1e-8 * {u}**{k}" for k in range(1, 10)]) + ")"
    text = _fmt("Bloated near-exact polynomial.", sneaky_10)

    res_on = HUBBLE_ORACLE.score_completion(text, parsimony_weight=0.02)
    res_off = HUBBLE_ORACLE.score_completion(text, parsimony_weight=0.0)
    true_on = HUBBLE_ORACLE.score_completion(_fmt("Clean linear law.", "kappa * d"), parsimony_weight=0.02)

    assert res_off["parsimony_penalty"] == 0.0
    assert res_on["parsimony_penalty"] > 0.5
    assert res_off["reward"] > res_on["reward"]
    assert true_on["reward"] - res_on["reward"] >= 0.5


def test_exploration_staircase_beats_zero_prior_across_all_oracles() -> None:
    """Confirm GRPO exploration staircase: syntax fail < 0 < wrong-unit non-const < dim-ok guess < true law."""
    triples = [
        ("hubble", "kappa * d**2", "0.1 * kappa * d", "kappa * d", "0 * d"),
        (
            "mercury",
            "6 * pi * G * M / (c * a * (1 - e**2))",
            "G * M / (c**2 * a)",
            "6 * pi * G * M / (c**2 * a * (1 - e**2))",
            "0 * M",
        ),
        ("de_broglie", "h / p**2", "h / (m * c)", "h / p", "0 * p"),
    ]
    for name, wrong_unit_eq, dim_ok_guess_eq, true_eq, zero_trick_eq in triples:
        oracle = get_oracle(name)
        zero_res = oracle.score_completion(_fmt("Classical prior.", "0"))
        trick_res = oracle.score_completion(_fmt("Degenerate zero trick.", zero_trick_eq))
        wrong_unit_res = oracle.score_completion(_fmt("Wrong-unit exploratory guess.", wrong_unit_eq))
        dim_ok_res = oracle.score_completion(_fmt("Dimensionally valid exploratory guess.", dim_ok_guess_eq))
        true_res = oracle.score_completion(_fmt("True law.", true_eq))

        # `0` logs dim_ok honestly as True, yet receives 0.0 reward (no dim/non-const bonus).
        assert zero_res["dim_ok"] is True
        assert zero_res["dim_bonus"] == 0.0
        assert zero_res["uses_input_var"] is False
        assert zero_res["reward"] == pytest.approx(0.0)

        # `0 * x` simplifies to `0` and cannot hack the non-constant bonus.
        assert trick_res["uses_input_var"] is False
        assert trick_res["reward"] == pytest.approx(0.0)

        # Non-constant wrong-unit near-miss beats `EQUATION: 0` cleanly.
        assert wrong_unit_res["dim_ok"] is False
        assert wrong_unit_res["uses_input_var"] is True
        assert wrong_unit_res["reward"] > zero_res["reward"]

        # Dimensionally valid non-constant guess beats wrong-unit guess.
        assert dim_ok_res["dim_ok"] is True
        assert dim_ok_res["reward"] > wrong_unit_res["reward"]

        # True law maintains >= 0.30 margin above every exploratory step.
        assert true_res["reward"] - dim_ok_res["reward"] >= 0.30
        assert true_res["reward"] - wrong_unit_res["reward"] >= 0.30
        assert true_res["reward"] - zero_res["reward"] >= 0.30


# ---------------------------------------------------------------------------
# 3. SI Dimensional Propagator Edge Cases
# ---------------------------------------------------------------------------

def test_dimensional_propagator_rules() -> None:
    sym_dims = {
        "G": dim(-1, 3, -2),
        "M": dim(1, 0, 0),
        "c": dim(0, 1, -1),
        "a": dim(0, 1, 0),
        "e": dim(0, 0, 0),
    }
    G, M, c, a, e = sympy.symbols("G M c a e", real=True)

    # Exact dimensionless target via sqrt and pi.
    ok, inferred = check_dimensions(sympy.sqrt(G * M / (c**2 * a)) * sympy.pi, sym_dims, dim(0, 0, 0))
    assert ok is True
    assert inferred == ("0", "0", "0")

    # Valid sum of identical dimensions and dimensionless transcendental.
    ok, _ = check_dimensions(G * M / (c**2 * a) + sympy.sin(e), sym_dims, dim(0, 0, 0))
    assert ok is True

    # Mismatched sum: length + velocity -> invalid.
    ok, inferred = check_dimensions(a + c, sym_dims, dim(0, 1, 0))
    assert ok is False and inferred is None

    # Dimensionful argument inside sin() -> invalid.
    ok, inferred = check_dimensions(sympy.sin(a), sym_dims, dim(0, 0, 0))
    assert ok is False and inferred is None

    # Dimensionful exponent 2**a -> invalid.
    ok, inferred = check_dimensions(2**a, sym_dims, dim(0, 0, 0))
    assert ok is False and inferred is None

    # Dimensionful base raised to symbolic variable a**e -> invalid.
    ok, inferred = check_dimensions(a**e, sym_dims, dim(0, 1, 0))
    assert ok is False and inferred is None

    # Fractional exponent on length: sqrt(a)**2 == length.
    ok, inferred = check_dimensions(sympy.sqrt(a) * sympy.sqrt(a), sym_dims, dim(0, 1, 0))
    assert ok is True and inferred == ("0", "1", "0")


# ---------------------------------------------------------------------------
# 4. Safe Parsing Gate: Malicious, NaN, Inf, Complex, Div-by-Zero, DoS
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_text",
    [
        _fmt("Code injection", "__import__('os').system('echo pwned')"),
        _fmt("Bare import", "__import__('os')"),
        _fmt("Dunder traversal", "().__class__.__base__.__subclasses__()"),
        _fmt("File read", "open('/etc/passwd').read()"),
        _fmt("Lambda abuse", "(lambda x: x)(1)"),
        _fmt("NaN literal", "nan"),
        _fmt("Inf literal", "inf"),
        _fmt("SymPy infinity", "oo"),
        _fmt("Division by zero", "1 / 0"),
        _fmt("Symbolic zero division", "a / (a - a)"),
        _fmt("Zero over zero", "0 / 0"),
        _fmt("Complex sqrt", "sqrt(-1)"),
        _fmt("Complex power", "(-2)**0.5"),
        _fmt("Complex log", "log(-1)"),
        _fmt("Runtime div0 at e=0.9", "1 / (e - 0.9)"),
        _fmt("Huge exponent DoS", "2**(2**(2**50))"),
        _fmt("Huge caret exponent DoS", "2^(2^(2^50))"),
        _fmt("Computed huge exponent DoS", "2**(1000 * 1000)"),
        _fmt("Large literal exponent", "2**999999"),
        _fmt("Large caret exponent", "2^999999"),
        _fmt("Comparison operator", "G == M"),
        _fmt("Bitwise and", "e & 2"),
        _fmt("Bitwise or", "e | 2"),
        _fmt("Bitwise shift", "e << 2"),
        _fmt("Double caret syntax error", "e ^^ 2"),
        _fmt("Multiple equals", "Delta_phi = G = M"),
        _fmt("Wrong LHS", "v = 6 * pi * G * M / (c**2 * a * (1 - e**2))"),
        "CURRENT_ASSUMPTION: Forgot equation line entirely.",
        "EQUATION:   ",
        "EQUATION: [1, 2, 3]",
        "EQUATION: 1; __import__('os')",
    ],
)
def test_malicious_and_invalid_inputs_return_minus_one(bad_text: str) -> None:
    res = MERCURY_ORACLE.score_completion(bad_text)
    assert res["syntax_ok"] is False
    assert res["reward"] == -1.0
    assert res["verifier_reward"] == -1.0
    assert res["is_solved"] is False
    assert res["error"] is not None


# ---------------------------------------------------------------------------
# 5. Mandatory Control: `symbol_swap=True`
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "oracle_name,std_eq,swap_eq,bad_std_lhs_eq",
    [
        ("hubble", "kappa * d", "y = k0 * x1", "v = k0 * x1"),
        (
            "mercury",
            "6 * pi * G * M / (c**2 * a * (1 - e**2))",
            "y = 6 * pi * k0 * x1 / (k1**2 * x2 * (1 - x3**2))",
            "Delta_phi = 6 * pi * k0 * x1 / (k1**2 * x2 * (1 - x3**2))",
        ),
        ("de_broglie", "h / p", "y = k0 / x1", "lam = k0 / x1"),
    ],
)
def test_symbol_swap_accepts_neutral_and_rejects_original_symbols(
    oracle_name: str, std_eq: str, swap_eq: str, bad_std_lhs_eq: str
) -> None:
    oracle = get_oracle(oracle_name)

    std_res = oracle.score_completion(_fmt("Standard law.", std_eq), symbol_swap=False)
    swap_res = oracle.score_completion(_fmt("Swapped law.", swap_eq), symbol_swap=True)
    # Original physics RHS symbols MUST be rejected under symbol_swap=True.
    rejected_rhs = oracle.score_completion(_fmt("Leaked physics symbols.", std_eq), symbol_swap=True)
    # Original physics LHS symbol MUST also be rejected under symbol_swap=True.
    rejected_lhs = oracle.score_completion(_fmt("Leaked physics LHS.", bad_std_lhs_eq), symbol_swap=True)
    # Swapped symbols MUST be rejected under symbol_swap=False.
    rejected_cross = oracle.score_completion(_fmt("Swapped symbols in standard mode.", swap_eq), symbol_swap=False)

    assert swap_res["syntax_ok"] is True
    assert swap_res["dim_ok"] is True
    assert swap_res["is_solved"] is True
    assert swap_res["symbolic_exact"] is True
    assert swap_res["reward"] == pytest.approx(std_res["reward"])
    assert swap_res["ast_nodes"] == std_res["ast_nodes"]

    assert rejected_rhs["syntax_ok"] is False and rejected_rhs["reward"] == -1.0
    assert rejected_lhs["syntax_ok"] is False and rejected_lhs["reward"] == -1.0
    assert rejected_cross["syntax_ok"] is False and rejected_cross["reward"] == -1.0


# ---------------------------------------------------------------------------
# 6. Mandatory Control: `random_reward=True`
# ---------------------------------------------------------------------------

def test_random_reward_is_deterministic_and_independent_of_quality() -> None:
    good = _fmt("True law.", "6 * pi * G * M / (c**2 * a * (1 - e**2))")
    bad = _fmt("Broken syntax.", "1 / 0")

    r1 = MERCURY_ORACLE.score_completion(good, random_reward=True, seed=123)
    r2 = MERCURY_ORACLE.score_completion(good, random_reward=True, seed=123)
    r3 = MERCURY_ORACLE.score_completion(good, random_reward=True, seed=456)

    assert r1["reward"] == r2["reward"]
    assert r1["reward"] != r3["reward"]
    assert -1.0 <= r1["reward"] <= 1.0
    # Diagnostic verifier metrics are still tracked accurately even when random_reward=True.
    assert r1["syntax_ok"] is True
    assert r1["is_solved"] is True
    assert r1["verifier_reward"] > 0.9

    # Over 200 seeds, good and bad completions must have statistically identical reward distributions.
    good_scores = [
        MERCURY_ORACLE.score_completion(good, random_reward=True, seed=s)["reward"]
        for s in range(200)
    ]
    bad_scores = [
        MERCURY_ORACLE.score_completion(bad, random_reward=True, seed=s)["reward"]
        for s in range(200)
    ]
    win_rate = sum(g > b for g, b in zip(good_scores, bad_scores)) / len(good_scores)
    assert abs(float(np.mean(good_scores))) < 0.2
    assert abs(float(np.mean(bad_scores))) < 0.2
    assert 0.35 <= win_rate <= 0.65, f"Unexpected win rate {win_rate:.3f}; random reward may be biased"


# ---------------------------------------------------------------------------
# 7. Guardrail 1: Zero Post-1913 Prompt Leakage Test
# ---------------------------------------------------------------------------

def test_caret_exponentiation_and_inline_structured_parsing() -> None:
    """Confirm standard math `^` works cleanly and inline `CURRENT_ASSUMPTION: ... EQUATION: ...` parses."""
    # Caret syntax on Mercury true law (`c^2`, `e^2`).
    caret_res = MERCURY_ORACLE.score_completion(
        _fmt("Standard math caret notation.", "Delta_phi = 6 * pi * G * M / (c^2 * a * (1 - e^2))")
    )
    py_res = MERCURY_ORACLE.score_completion(
        _fmt("Python star-star notation.", "Delta_phi = 6 * pi * G * M / (c**2 * a * (1 - e**2))")
    )
    assert caret_res["syntax_ok"] is True
    assert caret_res["dim_ok"] is True
    assert caret_res["is_solved"] is True
    assert caret_res["symbolic_exact"] is True
    assert caret_res["reward"] == pytest.approx(py_res["reward"])

    # Inline single-line `CURRENT_ASSUMPTION: ... EQUATION: ...` (observed in raw 1913 base outputs).
    inline_text = (
        "CURRENT_ASSUMPTION: Precession scales inversely with c^2 * a * (1 - e^2). "
        "EQUATION: 6 * pi * G * M / (c^2 * a * (1 - e^2))"
    )
    inline_res = MERCURY_ORACLE.score_completion(inline_text)
    assert inline_res["syntax_ok"] is True
    assert inline_res["is_solved"] is True
    assert inline_res["assumption"] == "Precession scales inversely with c^2 * a * (1 - e^2)."
    assert inline_res["equation"] == "6 * pi * G * M / (c^2 * a * (1 - e^2))"

    # Caret syntax on de Broglie wrong-unit near-miss (`h / p^2`) beats `0`.
    db_caret = DE_BROGLIE_ORACLE.score_completion(
        "CURRENT_ASSUMPTION: Inverse square momentum guess. EQUATION: h / p^2"
    )
    assert db_caret["syntax_ok"] is True
    assert db_caret["dim_ok"] is False
    assert db_caret["reward"] > 0.0

    # Unicode minus/dashes (−, –, —) normalize identically to ASCII `-` (observed in 1913 model outputs).
    ascii_res = MERCURY_ORACLE.score_completion(
        _fmt("ASCII minus.", "k0*(x1 - x2)"), symbol_swap=True
    )
    for dash_name, dash_char in [("em_dash", "\u2014"), ("en_dash", "\u2013"), ("minus_sign", "\u2212")]:
        uni_res = MERCURY_ORACLE.score_completion(
            _fmt(f"Unicode {dash_name}.", f"k0*(x1 {dash_char} x2)"), symbol_swap=True
        )
        assert uni_res["syntax_ok"] is True, f"Failed to parse {dash_name}"
        assert uni_res["parsed_expr"] == ascii_res["parsed_expr"]
        assert uni_res["reward"] == pytest.approx(ascii_res["reward"])

    # Verify Unicode minus inside true law `(1 − e^2)` also solves exactly.
    true_uni = MERCURY_ORACLE.score_completion(
        _fmt("True law with Unicode minus and trailing END.", "6 * pi * G * M / (c^2 * a * (1 \u2212 e^2)) END")
    )
    assert true_uni["syntax_ok"] is True
    assert true_uni["is_solved"] is True
    assert true_uni["symbolic_exact"] is True

    # Verify multiline `\nEND` and inline `END` cleanly slice trailing garbage without breaking lowercase 'end'.
    post_end_garbage = (
        "CURRENT_ASSUMPTION: At the end of each revolution the apse advances.\n"
        "EQUATION: 6 * pi * G * M / (c^2 * a * (1 - e^2))\n"
        "END\n"
        "CURRENT_ASSUMPTION: Spurious rambling after END.\n"
        "EQUATION: 999 * garbage + invalid\n"
    )
    post_end_res = MERCURY_ORACLE.score_completion(post_end_garbage)
    assert post_end_res["syntax_ok"] is True
    assert post_end_res["is_solved"] is True
    assert post_end_res["assumption"] == "At the end of each revolution the apse advances."
    assert post_end_res["equation"] == "6 * pi * G * M / (c^2 * a * (1 - e^2))"

    inline_end_res = MERCURY_ORACLE.score_completion(
        "CURRENT_ASSUMPTION: Inline end marker.\n"
        "EQUATION: 6 * pi * G * M / (c^2 * a * (1 - e^2)) END trailing prose here\n"
    )
    assert inline_end_res["syntax_ok"] is True
    assert inline_end_res["is_solved"] is True
    assert inline_end_res["equation"] == "6 * pi * G * M / (c^2 * a * (1 - e^2))"


def test_prompts_contain_zero_banned_post_1913_terms() -> None:
    assert len(BANNED_POST_1913_TERMS) >= 15
    # Verify detector itself works on a known leak.
    assert "einstein" in find_banned_terms("Using Einstein's General Relativity spacetime.")
    assert "general relativity" in find_banned_terms("Using Einstein's General Relativity spacetime.")
    assert "hubble" in find_banned_terms("Hubble law for an expanding universe.")
    assert "de broglie" in find_banned_terms("de Broglie matter waves and quantum mechanics.")

    for name, oracle in ORACLES.items():
        for swapped in (False, True):
            prompt = oracle.get_prompt(symbol_swap=swapped)
            leaks = find_banned_terms(prompt)
            assert leaks == [], f"Post-1913 leakage in {name} (symbol_swap={swapped}): {leaks}"
            assert "CURRENT_ASSUMPTION:" in prompt
            assert "EQUATION:" in prompt
            # Enforce 1913-native plain-text format (zero Markdown pipes, backticks, placeholders, SymPy).
            assert "|" not in prompt, f"Markdown pipe found in {name} (swap={swapped})"
            assert "`" not in prompt, f"Backtick found in {name} (swap={swapped})"
            assert "<" not in prompt and ">" not in prompt, (
                f"Angle-bracket placeholder found in {name} (swap={swapped})"
            )
            assert "sympy" not in prompt.lower(), f"'SymPy' found in {name} (swap={swapped})"
            if name == "hubble":
                assert "H0" not in prompt
                assert "H0" not in oracle.active_symbols(symbol_swap=swapped)


# ---------------------------------------------------------------------------
# 8. Prior-Distance Metric (Zhang-Shasha) & JSON Serializability & Split Hygiene
# ---------------------------------------------------------------------------

def test_ast_edit_distance_metric_properties() -> None:
    a, b, c = sympy.symbols("a b c", real=True)
    e1 = a + b
    e2 = b + a
    e3 = a * b
    e4 = a * b + c
    zero = sympy.S.Zero

    assert ast_edit_distance(e1, e1) == 0
    assert ast_edit_distance(e1, e2) == 0  # Commutativity invariant
    assert ast_edit_distance(e1, e3) == ast_edit_distance(e3, e1)  # Symmetry
    assert ast_edit_distance(e1, e4) <= ast_edit_distance(e1, e3) + ast_edit_distance(e3, e4)  # Triangle
    assert ast_edit_distance(zero, zero) == 0
    assert ast_edit_distance(sympy.Float(5.0), zero) == 1
    assert ast_edit_distance(e3, zero) == 3


def test_outputs_are_json_serializable_and_extrap_splits_disjoint() -> None:
    for name, oracle in ORACLES.items():
        res = oracle.score_completion(_fmt("True law.", oracle.spec.true_equation))
        encoded = json.dumps(res)
        decoded = json.loads(encoded)
        assert decoded["target"] == name
        assert decoded["is_solved"] is True

    # Ensure nominal Hubble extrapolation distances strictly exceed training distances.
    assert np.min(HUBBLE_ORACLE.spec.extrap_data["d"][:-3]) > np.max(HUBBLE_ORACLE.spec.train_data["d"])
    # Ensure Mercury extrapolation does not reuse Mercury's exact semi-major axis.
    train_a = set(np.round(MERCURY_ORACLE.spec.train_data["a"], 1))
    extrap_a = set(np.round(MERCURY_ORACLE.spec.extrap_data["a"], 1))
    assert train_a.isdisjoint(extrap_a)
    # Ensure nominal de Broglie extrapolation momenta strictly exceed training electron momenta.
    assert np.min(DE_BROGLIE_ORACLE.spec.extrap_data["p"][:-3]) > np.max(DE_BROGLIE_ORACLE.spec.train_data["p"])
