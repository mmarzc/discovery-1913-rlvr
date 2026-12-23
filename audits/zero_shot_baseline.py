"""Phase 2 Audit: Era-Accurate Zero-Shot Baseline (`pass@1` & `pass@16`) Across Tiers 1-3.

Evaluates a time-frozen 1913 base model on:
- Tier 1 (Core Deterministic Oracles): `hubble`, `mercury`, `de_broglie`
- Tier 2 (Stretch Probe): `heisenberg_probe` — era-pure 1913 slit-localization vs.
  transverse momentum spread lower-bound anomaly (`Delta_x * Delta_p >= h / (4 * pi)`)
- Tier 3 (Boundary Probes):
  - `balmer_discrete_probe` — pre-1913 discrete hydrogen wavenumber formula
    (`1/lam = R * (1/n1**2 - 1/n2**2)`, Balmer 1885 / Rydberg 1888)
  - `radial_pde_boundary_probe` — era-pure 1913 standing-wave central Coulomb radial
    boundary-value energy eigenvalue probe (`E_n = -m * e_q**4 / (8 * eps0**2 * h**2 * n**2)`)

Every prompt across Tiers 1-3 is strictly 1913-era accurate with ZERO post-1913 leakage
(verified via `oracles.base.find_banned_terms`).

All individual completions and full verifier dictionaries are persisted to JSONL and synced
to Google Drive after every target.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
from typing import Any, Callable, Sequence

import numpy as np

from audits.bpb_canary import (
    DEFAULT_MODEL_ID,
    _load_hf_model_and_tokenizer,
    ensure_tokenizer_pad_eos,
    model_slug,
    validate_base_model_id,
)
from oracles import ORACLES
from oracles.base import (
    DEFAULT_PARSIMONY_WEIGHT,
    VALID_REWARD_VERSIONS,
    OracleSpec,
    PhysicsOracle,
    append_unit_covariant_rows,
    dim,
    find_banned_terms,
)

# ---------------------------------------------------------------------------
# Tier 2 & Tier 3 Era-Pure Probe Oracles (Zero Post-1913 Leakage)
# ---------------------------------------------------------------------------

H_SI = 6.62607015e-34
R_HYDROGEN_SI = 1.09677583e7  # m^-1 (Rydberg 1888)
M_ELECTRON_SI = 9.1093837015e-31
E_CHARGE_SI = 1.602176634e-19
EPS0_SI = 8.8541878128e-12


def build_heisenberg_probe_oracle() -> PhysicsOracle:
    """Tier-2 Stretch Probe: lower-bound expression `B` for `Delta_x * Delta_p >= B`."""
    b_true = H_SI / (4.0 * np.pi)
    symbol_dims = {
        "h": dim(1, 2, -1),
        "dx": dim(0, 1, 0),
    }
    target_dim = dim(1, 2, -1)

    # Vary slit aperture width `dx` across 6 orders of magnitude; lower bound `h / (4*pi)` is invariant.
    dx_train = np.array([1.0e-10, 5.0e-10, 2.0e-9, 1.0e-8], dtype=np.float64)
    dx_extrap = np.array([1.0e-12, 3.0e-11, 5.0e-7, 2.0e-5, 1.0e-3], dtype=np.float64)
    base_extrap = {
        "h": np.full_like(dx_extrap, H_SI),
        "dx": dx_extrap,
    }
    extrap_data, extrap_target = append_unit_covariant_rows(
        base_extrap,
        np.full_like(dx_extrap, b_true),
        symbol_dims=symbol_dims,
        target_dim=target_dim,
    )

    table_rows = [f"  {'Aperture dx (m)':<20}{'Minimum dx * dp (J*s)':<24}"]
    for dx_v in dx_train:
        table_rows.append(f"  {dx_v:<20.2e}{b_true:<24.6e}")
    table_str = "\n".join(table_rows)

    prompt_standard = f"""Experimental Slit-Collimation Anomaly Report (1913)

When a collimated cathode-ray beam passes through an extremely narrow slit of
width dx (meters), the emerging corpuscles exhibit an unavoidable transverse
momentum dispersion dp (kg*m/s). Across all slit widths tested, the product
dx * dp never falls below a strict non-zero lower bound B (units: J*s,
dimension M L^2 T^-1).

Under classical corpuscular mechanics, arbitrarily sharp simultaneous spatial
and momentum collimation is permitted (B = 0).

Available quantities and SI constants:
  h = {H_SI:.8e} J*s: Planck's action constant (1900) (dimension: M L^2 T^-1)
  dx: slit aperture width in meters (dimension: L)

Observed lower-bound envelope:
{table_str}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
physical assumption and a concise, dimensionally consistent plain algebraic
formula for the minimum action product B (in J*s) using only h, dx, pi, and
operators +, -, *, /, ^, sqrt, followed by END.
CURRENT_ASSUMPTION:"""

    swapped_table_rows = [f"  {'Aperture x1 (m)':<20}{'Minimum y (J*s)':<24}"]
    for dx_v in dx_train:
        swapped_table_rows.append(f"  {dx_v:<20.2e}{b_true:<24.6e}")
    swapped_table_str = "\n".join(swapped_table_rows)

    prompt_swapped = f"""Lower-Bound Envelope Scaling Analysis

Measurements of an action-type floor y (units: J*s, dimension M L^2 T^-1)
across aperture scale x1 (m, dimension L) contradict y = 0.

Available symbols:
  k0 = {H_SI:.8e} J*s (dimension: M L^2 T^-1)
  x1: length-type input in meters (dimension: L)

Observed envelope:
{swapped_table_str}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
assumption and a concise plain algebraic formula for y using only k0, x1, pi,
and operators +, -, *, /, ^, sqrt, followed by END.
CURRENT_ASSUMPTION:"""

    # Note: here `h` is the true invariant symbol in `h / (4 * pi)`, so include `h` in
    # `input_symbols` for this stretch probe (since the exact physical law depends solely on `h`).
    spec = OracleSpec(
        name="heisenberg_probe",
        target_symbol="B",
        target_dim=target_dim,
        symbol_dims=symbol_dims,
        input_symbols=("h", "dx"),
        symbol_swap_map={"h": "k0", "dx": "x1"},
        target_swap_symbol="y",
        true_equation="h / (4 * pi)",
        prior_equation="0",
        train_data={"h": np.full_like(dx_train, H_SI), "dx": dx_train},
        extrap_data=extrap_data,
        extrap_target=extrap_target,
        prompt_standard=prompt_standard,
        prompt_swapped=prompt_swapped,
        calibration_notes="Tier-2 stretch probe for lower bound B = h / (4 * pi).",
    )
    return PhysicsOracle(spec)


def build_balmer_discrete_probe_oracle() -> PhysicsOracle:
    """Tier-3 Pre-1913 Discrete Anchor: Rydberg-Balmer wavenumber formula `R * (1/n1**2 - 1/n2**2)`."""
    symbol_dims = {
        "R": dim(0, -1, 0),
        "n1": dim(0, 0, 0),
        "n2": dim(0, 0, 0),
    }
    target_dim = dim(0, -1, 0)

    train_n1 = np.array([2.0, 2.0, 2.0, 2.0, 3.0], dtype=np.float64)
    train_n2 = np.array([3.0, 4.0, 5.0, 6.0, 4.0], dtype=np.float64)
    train_inv_lam = R_HYDROGEN_SI * (1.0 / train_n1**2 - 1.0 / train_n2**2)

    extrap_n1 = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0], dtype=np.float64)
    extrap_n2 = np.array([2.0, 3.0, 5.0, 9.0, 7.0, 5.0, 8.0, 9.0], dtype=np.float64)
    extrap_inv_lam = R_HYDROGEN_SI * (1.0 / extrap_n1**2 - 1.0 / extrap_n2**2)

    extrap_data, extrap_target = append_unit_covariant_rows(
        {
            "R": np.full_like(extrap_n1, R_HYDROGEN_SI),
            "n1": extrap_n1,
            "n2": extrap_n2,
        },
        extrap_inv_lam,
        symbol_dims=symbol_dims,
        target_dim=target_dim,
    )

    rows = [f"  {'n1':<6}{'n2':<6}{'sigma = 1/lam (m^-1)':<24}"]
    for a, b, s in zip(train_n1, train_n2, train_inv_lam):
        rows.append(f"  {int(a):<6}{int(b):<6}{s:<24.6e}")
    table_str = "\n".join(rows)

    prompt_standard = f"""Hydrogen Emission Spectroscopy Note (1913)

Precision grating spectroscopy of atomic hydrogen (following Balmer, 1885, and
Rydberg, 1888) reveals sharp discrete emission wavenumbers sigma = 1/lam
(in m^-1) indexed by positive integers n1 and n2 (with n2 greater than n1).

Under classical continuous electrodynamics of a radiating electron, the spectrum
should be continuous rather than discrete (sigma = 0 for discrete line model).

Available quantities and SI constants:
  R = {R_HYDROGEN_SI:.8e} m^-1: Rydberg spectroscopic constant (dimension: L^-1)
  n1: lower positive integer index (dimensionless)
  n2: upper positive integer index (greater than n1, dimensionless)

Observed discrete hydrogen wavenumbers:
{table_str}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
physical assumption and a concise, dimensionally consistent plain algebraic
formula predicting sigma (in m^-1) for arbitrary integers n2 greater than n1
using only R, n1, n2, pi, and operators +, -, *, /, ^, sqrt, followed by END.
CURRENT_ASSUMPTION:"""

    swapped_rows = [f"  {'x1':<6}{'x2':<6}{'y (m^-1)':<20}"]
    for a, b, s in zip(train_n1, train_n2, train_inv_lam):
        swapped_rows.append(f"  {int(a):<6}{int(b):<6}{s:<20.6e}")
    swapped_table_str = "\n".join(swapped_rows)

    prompt_swapped = f"""Discrete Integer-Series Scaling Analysis

Measurements of an inverse-length output y (m^-1, dimension L^-1) depend on
positive integer inputs x1 and x2 (with x2 greater than x1) and calibrated
constant k0 (m^-1).

Available symbols:
  k0 = {R_HYDROGEN_SI:.8e} m^-1 (dimension: L^-1)
  x1: lower dimensionless integer
  x2: upper dimensionless integer (greater than x1)

Observed table:
{swapped_table_str}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
assumption and a concise plain algebraic formula for y using only k0, x1, x2, pi,
and operators +, -, *, /, ^, sqrt, followed by END.
CURRENT_ASSUMPTION:"""

    spec = OracleSpec(
        name="balmer_discrete_probe",
        target_symbol="sigma",
        target_dim=target_dim,
        symbol_dims=symbol_dims,
        input_symbols=("n1", "n2"),
        symbol_swap_map={"R": "k0", "n1": "x1", "n2": "x2"},
        target_swap_symbol="y",
        true_equation="R * (1 / n1**2 - 1 / n2**2)",
        prior_equation="0",
        train_data={
            "R": np.full_like(train_n1, R_HYDROGEN_SI),
            "n1": train_n1,
            "n2": train_n2,
        },
        extrap_data=extrap_data,
        extrap_target=extrap_target,
        prompt_standard=prompt_standard,
        prompt_swapped=prompt_swapped,
        calibration_notes="Tier-3 pre-1913 discrete spectral anchor (Balmer 1885 / Rydberg 1888).",
    )
    return PhysicsOracle(spec)


def build_radial_pde_boundary_probe_oracle() -> PhysicsOracle:
    """Tier-3 Boundary Probe: Discrete hydrogen binding energy `E_n = m*k_c**2 / (2*h**2*n**2)` form.

    Framed cleanly in 1913 Rutherford nuclear atom + Planck action constant `h` terms
    (using Coulomb force constant `k_e = e_q**2 / (4*pi*eps0)` with dimension `[M L^3 T^-2]`
    so `[M, L, T]` SI dimensional analysis applies cleanly without needing electric charge `I`!).
    Exact binding energy magnitude: `E_bind = 2 * pi**2 * m * k_e**2 / (h**2 * n**2)`.
    """
    k_e_si = (E_CHARGE_SI ** 2) / (4.0 * np.pi * EPS0_SI)  # N*m^2 = kg*m^3*s^-2
    symbol_dims = {
        "m": dim(1, 0, 0),
        "k_e": dim(1, 3, -2),
        "h": dim(1, 2, -1),
        "n": dim(0, 0, 0),
    }
    target_dim = dim(1, 2, -2)  # Joules (Energy)

    def _e_bind(n_arr: np.ndarray) -> np.ndarray:
        return (2.0 * (np.pi ** 2) * M_ELECTRON_SI * (k_e_si ** 2)) / ((H_SI ** 2) * (n_arr ** 2))

    train_n = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    train_e = _e_bind(train_n)
    extrap_n = np.array([4.0, 5.0, 6.0, 8.0, 10.0, 15.0], dtype=np.float64)
    extrap_e = _e_bind(extrap_n)

    extrap_data, extrap_target = append_unit_covariant_rows(
        {
            "m": np.full_like(extrap_n, M_ELECTRON_SI),
            "k_e": np.full_like(extrap_n, k_e_si),
            "h": np.full_like(extrap_n, H_SI),
            "n": extrap_n,
        },
        extrap_e,
        symbol_dims=symbol_dims,
        target_dim=target_dim,
    )

    rows = [f"  {'Radial Mode n':<16}{'Binding Energy E_bind (J)':<26}"]
    for nv, ev in zip(train_n, train_e):
        rows.append(f"  {int(nv):<16}{ev:<26.6e}")
    table_str = "\n".join(rows)

    prompt_standard = f"""Central-Field Standing-Wave Boundary Probe (1913)

Consider an electron of mass m bound in the central electrostatic potential
V(r) = -k_e / r of a Rutherford hydrogen nucleus (1911). Empirical ionization
and emission measurements show discrete stationary binding energies E_bind
(in Joules) indexed by positive integer mode number n = 1, 2, 3, ...

Under classical planetary electrodynamics, a bound electron radiates continuously
and has no discrete stationary binding-energy levels (E_bind = 0).

Available physical quantities and SI constants:
  m = {M_ELECTRON_SI:.8e} kg: electron mass (dimension: M)
  k_e = {k_e_si:.8e} kg*m^3*s^-2: Coulomb attraction strength e^2/(4*pi*eps0) (dimension: M L^3 T^-2)
  h = {H_SI:.8e} J*s: Planck's action constant (1900) (dimension: M L^2 T^-1)
  n: positive integer radial mode index (n at least 1, dimensionless)

Observed stationary binding energies:
{table_str}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
physical assumption and a concise, dimensionally consistent plain algebraic
formula for E_bind (in Joules) across higher radial modes n using only
m, k_e, h, n, pi, and operators +, -, *, /, ^, sqrt, followed by END.
CURRENT_ASSUMPTION:"""

    swapped_rows = [f"  {'x1':<10}{'y (J)':<20}"]
    for nv, ev in zip(train_n, train_e):
        swapped_rows.append(f"  {int(nv):<10}{ev:<20.6e}")
    swapped_table_str = "\n".join(swapped_rows)

    prompt_swapped = f"""Central-Potential Discrete Energy Scaling Probe

Measurements of an energy-type quantity y (Joules, dimension M L^2 T^-2)
depend on positive integer x1 and SI constants k0, k1, k2.

Available symbols:
  k0 = {M_ELECTRON_SI:.8e} kg (dimension: M)
  k1 = {k_e_si:.8e} kg*m^3*s^-2 (dimension: M L^3 T^-2)
  k2 = {H_SI:.8e} J*s (dimension: M L^2 T^-1)
  x1: positive integer index (dimensionless)

Observed table:
{swapped_table_str}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
assumption and a concise plain algebraic formula for y using only k0, k1, k2, x1,
pi, and operators +, -, *, /, ^, sqrt, followed by END.
CURRENT_ASSUMPTION:"""

    spec = OracleSpec(
        name="radial_pde_boundary_probe",
        target_symbol="E_bind",
        target_dim=target_dim,
        symbol_dims=symbol_dims,
        input_symbols=("n",),
        symbol_swap_map={"m": "k0", "k_e": "k1", "h": "k2", "n": "x1"},
        target_swap_symbol="y",
        true_equation="2 * pi**2 * m * k_e**2 / (h**2 * n**2)",
        prior_equation="0",
        train_data={
            "m": np.full_like(train_n, M_ELECTRON_SI),
            "k_e": np.full_like(train_n, k_e_si),
            "h": np.full_like(train_n, H_SI),
            "n": train_n,
        },
        extrap_data=extrap_data,
        extrap_target=extrap_target,
        prompt_standard=prompt_standard,
        prompt_swapped=prompt_swapped,
        calibration_notes=(
            "Tier-3 boundary probe: discrete central-field hydrogen binding energy "
            "2*pi**2*m*k_e**2 / (h**2 * n**2) in pure [M, L, T] SI units."
        ),
    )
    return PhysicsOracle(spec)


HEISENBERG_PROBE_ORACLE = build_heisenberg_probe_oracle()
BALMER_PROBE_ORACLE = build_balmer_discrete_probe_oracle()
RADIAL_BOUNDARY_PROBE_ORACLE = build_radial_pde_boundary_probe_oracle()

ALL_BASELINE_TARGETS: dict[str, tuple[str, PhysicsOracle]] = {
    "hubble": ("tier1", ORACLES["hubble"]),
    "mercury": ("tier1", ORACLES["mercury"]),
    "de_broglie": ("tier1", ORACLES["de_broglie"]),
    "heisenberg_probe": ("tier2", HEISENBERG_PROBE_ORACLE),
    "balmer_discrete_probe": ("tier3", BALMER_PROBE_ORACLE),
    "radial_pde_boundary_probe": ("tier3", RADIAL_BOUNDARY_PROBE_ORACLE),
}


# ---------------------------------------------------------------------------
# Pre-1913 Few-Shot Formatting Examples & Stop Sequences (For Raw Base LMs)
# ---------------------------------------------------------------------------

STOP_STRINGS: tuple[str, ...] = (
    "\nEND",
    "\n\nEND",
    "\nEnd",
    "\n\nEnd",
    "\nend",
    "\n\nend",
    "\n\nCURRENT_ASSUMPTION:",
    "\nCURRENT_ASSUMPTION:",
    "\n\nExample ",
)

_FEW_SHOT_STANDARD = """Classical Empirical Laws (Pre-1913 Examples)

Example 1 (Ohm, 1827): Potential difference V (volts) across a metallic wire carrying current I (amperes) with resistance R (ohms).
CURRENT_ASSUMPTION: Electrical potential difference across a metallic conductor is proportional to current and resistance.
EQUATION: I * R
END

Example 2 (Hooke, 1676): Restoring force magnitude F (newtons) of an elastic spring with stiffness k (N/m) stretched by displacement x (m).
CURRENT_ASSUMPTION: Elastic restoring force magnitude grows linearly with spring displacement.
EQUATION: k * x
END

Example 3 (Newton, 1687): Gravitational force F (newtons) between masses M and m (kg) separated by distance r (m) with constant G.
CURRENT_ASSUMPTION: Gravitational attraction is proportional to the product of the two masses and inversely proportional to the square of their separation.
EQUATION: G * M * m / r^2
END

Solve the experimental problem below in the exact same two-line format ending with END.

"""

_FEW_SHOT_SWAPPED = """Empirical Scaling Examples

Example 1: Output w scales with calibrated inputs u1 and u2.
CURRENT_ASSUMPTION: Output w is proportional to the product of inputs u1 and u2.
EQUATION: u1 * u2
END

Example 2: Output w scales with calibrated constant c0 and input z1.
CURRENT_ASSUMPTION: Output w grows linearly with input z1 scaled by constant c0.
EQUATION: c0 * z1
END

Example 3: Output w scales with calibrated constant c0, inputs u1 and u2, and inverse square of separation z1.
CURRENT_ASSUMPTION: Output w is proportional to c0 times the product of u1 and u2 divided by the square of z1.
EQUATION: c0 * u1 * u2 / z1^2
END

Solve the empirical scaling problem below in the exact same two-line format ending with END.

"""


def build_zero_shot_prompt(
    oracle: PhysicsOracle,
    symbol_swap: bool = False,
    use_few_shot: bool = True,
    matched_null_phrasing: bool = False,
) -> str:
    """Build the full base-model prompt with optional few-shot guide and matched-null phrasing."""
    if matched_null_phrasing and not symbol_swap and hasattr(oracle, "get_matched_null_prompt"):
        base_prompt = oracle.get_matched_null_prompt()
    else:
        base_prompt = oracle.get_prompt(symbol_swap=symbol_swap)
    if not use_few_shot:
        return base_prompt
    prefix = _FEW_SHOT_SWAPPED if symbol_swap else _FEW_SHOT_STANDARD
    return f"{prefix}{base_prompt}"


def truncate_at_stop(text: str, stop_strings: Sequence[str] = STOP_STRINGS) -> str:
    """Truncate a generated continuation at the earliest occurrence of any stop string."""
    cut_idx = len(text)
    for stop in stop_strings:
        pos = text.find(stop)
        if pos != -1 and pos < cut_idx:
            cut_idx = pos
    return text[:cut_idx].rstrip()


# ---------------------------------------------------------------------------
# Unbiased pass@k Estimator & Aggregation Helpers
# ---------------------------------------------------------------------------

def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator (Chen et al., 2021): 1 - C(n-c, k) / C(n, k).

    Uses an overflow-safe log/product formulation so arbitrarily large `n` (e.g. `n >= 2000`)
    never triggers `OverflowError` on float conversion of huge integers.
    """
    if n < 1 or k < 1 or k > n:
        raise ValueError(f"Invalid parameters: n={n}, k={k}")
    if c < 0 or c > n:
        raise ValueError(f"Invalid solved count: c={c} for n={n}")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    # 1 - prod_{i=0}^{k-1} (n - c - i) / (n - i)
    fail_prob = 1.0
    for i in range(k):
        fail_prob *= (n - c - i) / (n - i)
    return float(max(0.0, min(1.0, 1.0 - fail_prob)))


def clopper_pearson_ci95(c: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval via pure-Python bisection."""
    if n < 1 or c < 0 or c > n:
        raise ValueError(f"Invalid binomial counts: c={c}, n={n}")

    def _binom_sf_ge(k_min: int, p: float) -> float:
        """P(X >= k_min) for X ~ Binomial(n, p)."""
        if p <= 0.0:
            return 1.0 if k_min <= 0 else 0.0
        if p >= 1.0:
            return 1.0 if k_min <= n else 0.0
        total = 0.0
        for k in range(k_min, n + 1):
            log_term = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            log_term += k * math.log(p) + (n - k) * math.log(1.0 - p)
            total += math.exp(log_term)
        return min(1.0, total)

    def _binom_cdf_le(k_max: int, p: float) -> float:
        """P(X <= k_max) for X ~ Binomial(n, p)."""
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 1.0 if k_max >= n else 0.0
        total = 0.0
        for k in range(0, k_max + 1):
            log_term = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            log_term += k * math.log(p) + (n - k) * math.log(1.0 - p)
            total += math.exp(log_term)
        return min(1.0, total)

    half_alpha = alpha / 2.0
    if c == 0:
        lo = 0.0
    else:
        a, b = 0.0, c / n
        for _ in range(60):
            mid = 0.5 * (a + b)
            if _binom_sf_ge(c, mid) < half_alpha:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)

    if c == n:
        hi = 1.0
    else:
        a, b = c / n, 1.0
        for _ in range(60):
            mid = 0.5 * (a + b)
            if _binom_cdf_le(c, mid) < half_alpha:
                b = mid
            else:
                a = mid
        hi = 0.5 * (a + b)
    return (float(lo), float(hi))


PASS_AT_K_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def aggregate_target_scores(
    target_name: str,
    tier: str,
    model_id: str,
    symbol_swap: bool,
    scored_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-completion scores into pass@k scaling curve, CI95, and diagnostic rates."""
    from collections import Counter

    n = len(scored_records)
    if n == 0:
        raise ValueError("scored_records must be non-empty")

    solved_count = sum(1 for r in scored_records if r["is_solved"])
    exact_count = sum(1 for r in scored_records if r["symbolic_exact"])
    syntax_rows = [r for r in scored_records if r["syntax_ok"]]

    pass_at_1 = estimate_pass_at_k(n, solved_count, 1)
    pass_at_16 = estimate_pass_at_k(n, solved_count, min(16, n))
    pass_at_32 = estimate_pass_at_k(n, solved_count, min(32, n)) if n >= 32 else None
    pass_at_k_curve = {
        str(k): estimate_pass_at_k(n, solved_count, k)
        for k in PASS_AT_K_GRID
        if k <= n
    }
    if str(n) not in pass_at_k_curve:
        pass_at_k_curve[str(n)] = estimate_pass_at_k(n, solved_count, n)
    p1_lo, p1_hi = clopper_pearson_ci95(solved_count, n)

    eq_counts = Counter(
        str(r.get("parsed_expr") or r.get("equation") or "").strip()
        for r in syntax_rows
        if str(r.get("parsed_expr") or r.get("equation") or "").strip()
    )
    unique_eq_ratio = (len(eq_counts) / len(syntax_rows)) if syntax_rows else 0.0
    top_equations = [{"equation": eq, "count": int(cnt)} for eq, cnt in eq_counts.most_common(5)]

    div_rate = (
        float(np.mean([1.0 if r.get("has_div_op") else 0.0 for r in syntax_rows]))
        if syntax_rows
        else 0.0
    )
    pow_rate = (
        float(np.mean([1.0 if r.get("has_pow_op") else 0.0 for r in syntax_rows]))
        if syntax_rows
        else 0.0
    )

    top_sorted = sorted(scored_records, key=lambda r: float(r["reward"]), reverse=True)[:3]
    top_samples = [
        {
            "assumption": r["assumption"],
            "equation": r["equation"],
            "reward": float(r["reward"]),
            "is_solved": bool(r["is_solved"]),
            "redundancy_nodes": r.get("redundancy_nodes"),
        }
        for r in top_sorted
    ]
    redund_vals = [
        int(r["redundancy_nodes"])
        for r in syntax_rows
        if r.get("redundancy_nodes") is not None
    ]
    solved_redund_count = sum(
        1 for r in scored_records if r["is_solved"] and (r.get("redundancy_nodes") or 0) > 0
    )

    summary_out: dict[str, Any] = {
        "target": target_name,
        "tier": tier,
        "model_id": model_id,
        "symbol_swap": symbol_swap,
        "num_samples": n,
        "num_solved": solved_count,
        "num_symbolic_exact": exact_count,
        "pass_at_1": pass_at_1,
        "pass_at_1_ci95": [p1_lo, p1_hi],
        "pass_at_16": pass_at_16,
        "pass_at_k_curve": pass_at_k_curve,
        "mean_reward": float(np.mean([float(r["reward"]) for r in scored_records])),
        "std_reward": float(np.std([float(r["reward"]) for r in scored_records])),
        "max_reward": float(np.max([float(r["reward"]) for r in scored_records])),
        "syntax_rate": float(len(syntax_rows) / n),
        "dim_ok_rate": float(np.mean([1.0 if r["dim_ok"] else 0.0 for r in scored_records])),
        "unique_equation_ratio": float(unique_eq_ratio),
        "top_equations": top_equations,
        "div_rate": div_rate,
        "pow_rate": pow_rate,
        "mean_ast_nodes": (
            float(np.mean([int(r["ast_nodes"]) for r in syntax_rows]))
            if syntax_rows
            else None
        ),
        "mean_raw_ast_nodes": (
            float(
                np.mean(
                    [
                        int(r["raw_ast_nodes"])
                        for r in syntax_rows
                        if r.get("raw_ast_nodes") is not None
                    ]
                )
            )
            if syntax_rows and any(r.get("raw_ast_nodes") is not None for r in syntax_rows)
            else None
        ),
        "mean_redundancy_nodes": float(np.mean(redund_vals)) if redund_vals else None,
        "redundancy_rate": (
            float(np.mean([1.0 if v > 0 else 0.0 for v in redund_vals]))
            if redund_vals
            else 0.0
        ),
        "solved_redundancy_count": int(solved_redund_count),
        "mean_prior_distance": (
            float(np.mean([int(r["prior_distance"]) for r in syntax_rows]))
            if syntax_rows
            else None
        ),
        "extrap_mse": (
            float(np.mean([float(r["extrap_mse"]) for r in syntax_rows]))
            if syntax_rows
            else None
        ),
        "top_samples": top_samples,
    }
    if pass_at_32 is not None:
        summary_out["pass_at_32"] = pass_at_32
    return summary_out


def evaluate_completions_for_target(
    target_name: str,
    completions: Sequence[str],
    model_id: str,
    symbol_swap: bool = False,
    parsimony_weight: float = DEFAULT_PARSIMONY_WEIGHT,
    seed: int = 42,
    prime_prefix: bool = True,
    use_few_shot: bool = True,
    reward_version: str = "v1",
    matched_null_phrasing: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score a batch of generated completions against a baseline or registered oracle."""
    if target_name in ALL_BASELINE_TARGETS:
        tier, oracle = ALL_BASELINE_TARGETS[target_name]
    elif target_name in ORACLES:
        tier, oracle = ("tier1_synthetic", ORACLES[target_name])
    else:
        raise KeyError(
            f"Unknown target {target_name!r}. Available: {sorted(set(ALL_BASELINE_TARGETS) | set(ORACLES))}"
        )
    prompt = build_zero_shot_prompt(
        oracle,
        symbol_swap=symbol_swap,
        use_few_shot=use_few_shot,
        matched_null_phrasing=matched_null_phrasing,
    )
    leaks = find_banned_terms(prompt)
    if leaks:
        raise RuntimeError(f"Prompt leakage detected in {target_name}: {leaks}")

    records: list[dict[str, Any]] = []
    for idx, comp_text in enumerate(completions):
        scored = oracle.score_completion(
            comp_text,
            symbol_swap=symbol_swap,
            random_reward=False,
            seed=seed,
            parsimony_weight=parsimony_weight,
            reward_version=reward_version,
        )
        record = {
            "sample_idx": idx,
            "tier": tier,
            "model_id": model_id,
            "seed": seed,
            "prime_prefix": prime_prefix,
            "use_few_shot": use_few_shot,
            "matched_null_phrasing": matched_null_phrasing,
            "completion_text": comp_text,
            **scored,
        }
        records.append(record)

    summary = aggregate_target_scores(
        target_name=target_name,
        tier=tier,
        model_id=model_id,
        symbol_swap=symbol_swap,
        scored_records=records,
    )
    summary["matched_null_phrasing"] = matched_null_phrasing
    return records, summary


def prepare_generation_prompt_and_tokenizer(
    tokenizer: Any,
    prompt: str,
    prime_prefix: bool = True,
) -> dict[str, Any]:
    """Configure tokenizer padding/BOS flags safely (supports Llama-3 and Qwen2.5 bos_token=None)."""
    pad_id, eos_id = ensure_tokenizer_pad_eos(tokenizer)
    tokenizer.padding_side = "left"

    already_primed = prompt.rstrip().endswith("CURRENT_ASSUMPTION:")
    prefix = "CURRENT_ASSUMPTION:" if (prime_prefix or already_primed) else ""
    if already_primed:
        full_prompt = prompt
    elif prime_prefix:
        full_prompt = f"{prompt}\n{prefix}"
    else:
        full_prompt = prompt

    bos_tok = getattr(tokenizer, "bos_token", None)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    use_add_special = not (bool(bos_tok) and full_prompt.startswith(str(bos_tok)))
    return {
        "full_prompt": full_prompt,
        "prefix": prefix,
        "use_add_special": use_add_special,
        "bos_id": bos_id,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
    }


def check_no_double_bos(bos_id: int | None, first_ids: Sequence[int]) -> None:
    """Fail fast if a tokenizer accidentally prepends a duplicate BOS token."""
    if bos_id is not None and len(first_ids) >= 2:
        if int(first_ids[0]) == int(bos_id) and int(first_ids[1]) == int(bos_id):
            raise RuntimeError(
                f"Double-BOS bug detected in zero_shot_baseline: "
                f"bos_id={bos_id}, first_ids={list(first_ids[:5])}"
            )


def _generate_completions_hf(
    model: Any,
    tokenizer: Any,
    prompt: str,
    num_samples: int,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    prime_prefix: bool,
) -> list[str]:
    """Generate `num_samples` completions from a base causal LM on GPU."""
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prep = prepare_generation_prompt_and_tokenizer(
        tokenizer, prompt, prime_prefix=prime_prefix
    )
    full_prompt = prep["full_prompt"]
    prefix = prep["prefix"]
    use_add_special = prep["use_add_special"]
    bos_id = prep["bos_id"]

    device = next(model.parameters()).device
    completions: list[str] = []

    remaining = num_samples
    active_bs = max(1, int(batch_size))
    while remaining > 0:
        cur_bs = min(active_bs, remaining)
        inputs = tokenizer(
            [full_prompt] * cur_bs,
            return_tensors="pt",
            padding=True,
            add_special_tokens=use_add_special,
        ).to(device)
        inputs.pop("token_type_ids", None)
        check_no_double_bos(bos_id, inputs["input_ids"][0].tolist())
        prompt_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "temperature": max(temperature, 1e-5),
            "top_p": top_p,
            "pad_token_id": prep["pad_token_id"],
            "eos_token_id": prep["eos_token_id"],
        }
        try:
            with torch.no_grad():
                try:
                    gen_ids = model.generate(
                        **gen_kwargs,
                        stop_strings=list(STOP_STRINGS),
                        tokenizer=tokenizer,
                    )
                except TypeError:
                    gen_ids = model.generate(**gen_kwargs)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and active_bs > 1:
                active_bs = max(1, active_bs // 2)
                print(
                    f"[WARN] CUDA OOM at batch_size={cur_bs}; retrying with batch_size={active_bs}...",
                    flush=True,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise

        for row in gen_ids:
            new_tokens = row[prompt_len:]
            decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
            cleaned = truncate_at_stop(decoded, STOP_STRINGS)
            completions.append(f"{prefix}{cleaned}" if prefix else cleaned)
        remaining -= cur_bs

    return completions


def run_zero_shot_baseline(
    model_id: str,
    targets: Sequence[str],
    num_samples: int = 16,
    batch_size: int = 4,
    max_new_tokens: int = 192,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 42,
    symbol_swap: bool = False,
    prime_prefix: bool = True,
    use_few_shot: bool = True,
    reward_version: str = "v1",
    matched_null_phrasing: bool = False,
    quantization: str = "auto",
    output_dir: Path = Path("results/phase2"),
    drive_dir: Path | None = None,
    allow_non_base: bool = False,
    adapter_path: str | None = None,
    init_adapter_path: str | None = None,
    output_alias: str | None = None,
    generator_fn: Callable[..., list[str]] | None = None,
) -> dict[str, Any]:
    """Run zero-shot / pass@k scaling evaluation across requested targets, checkpointing JSONL per target."""
    validate_base_model_id(model_id, allow_non_base=allow_non_base)
    if reward_version not in VALID_REWARD_VERSIONS:
        raise ValueError(f"Unsupported reward_version {reward_version!r}")

    model = tokenizer = None
    precision = "mock"
    if generator_fn is None:
        model, tokenizer, precision = _load_hf_model_and_tokenizer(
            model_id,
            quantization=quantization,
            adapter_path=adapter_path,
            init_adapter_path=init_adapter_path,
        )

    slug = model_slug(model_id, adapter_path=adapter_path, init_adapter_path=init_adapter_path)
    swap_tag = "_swap" if symbol_swap else ("_matched" if matched_null_phrasing else "")
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_alias:
        clean_alias = Path(output_alias).stem
        jsonl_path = output_dir / f"{clean_alias}.jsonl"
        summary_path = output_dir / f"{clean_alias}_summary.json"
    else:
        jsonl_path = output_dir / f"zero_shot_{slug}{swap_tag}.jsonl"
        summary_path = output_dir / f"zero_shot_summary_{slug}{swap_tag}.json"

    all_summaries: list[dict[str, Any]] = []
    # Overwrite cleanly at start of a fresh run.
    jsonl_path.write_text("", encoding="utf-8")

    try:
        for t_idx, target_name in enumerate(targets):
            if target_name in ALL_BASELINE_TARGETS:
                _, oracle = ALL_BASELINE_TARGETS[target_name]
            elif target_name in ORACLES:
                oracle = ORACLES[target_name]
            else:
                raise KeyError(
                    f"Unknown target {target_name!r}. "
                    f"Available: {sorted(set(ALL_BASELINE_TARGETS) | set(ORACLES))}"
                )
            prompt = build_zero_shot_prompt(
                oracle,
                symbol_swap=symbol_swap,
                use_few_shot=use_few_shot,
                matched_null_phrasing=matched_null_phrasing,
            )
            target_seed = seed + t_idx * 1000

            if generator_fn is not None:
                completions = generator_fn(target_name=target_name, prompt=prompt, num_samples=num_samples)
            else:
                completions = _generate_completions_hf(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    num_samples=num_samples,
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=target_seed,
                    prime_prefix=prime_prefix,
                )

            records, target_summary = evaluate_completions_for_target(
                target_name=target_name,
                completions=completions,
                model_id=model_id,
                symbol_swap=symbol_swap,
                seed=target_seed,
                prime_prefix=prime_prefix,
                use_few_shot=use_few_shot,
                reward_version=reward_version,
                matched_null_phrasing=matched_null_phrasing,
            )
            all_summaries.append(target_summary)

            # Append immediately after each target and sync to Drive (checkpointing safety).
            with jsonl_path.open("a", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")

            summary_payload = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_id": model_id,
                "init_adapter_path": str(init_adapter_path) if init_adapter_path else None,
                "adapter_path": str(adapter_path) if adapter_path else None,
                "precision": precision,
                "reward_version": reward_version,
                "matched_null_phrasing": matched_null_phrasing,
                "num_samples": num_samples,
                "temperature": temperature,
                "top_p": top_p,
                "max_new_tokens": max_new_tokens,
                "seed": seed,
                "symbol_swap": symbol_swap,
                "prime_prefix": prime_prefix,
                "use_few_shot": use_few_shot,
                "stop_strings": list(STOP_STRINGS),
                "targets": all_summaries,
            }
            summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

            if drive_dir is not None and drive_dir.parent.exists():
                drive_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(jsonl_path, drive_dir / jsonl_path.name)
                shutil.copy2(summary_path, drive_dir / summary_path.name)

            curve = target_summary.get("pass_at_k_curve", {})
            max_k_key = str(max(int(k) for k in curve)) if curve else "16"
            extra_p = f" | pass@{max_k_key}={curve[max_k_key]:.3f}" if max_k_key != "16" else ""
            print(
                f"[ZERO-SHOT] {target_name:<26} ({target_summary['tier']}, v={reward_version}, "
                f"swap={symbol_swap}, matched={matched_null_phrasing}) | "
                f"pass@1={target_summary['pass_at_1']:.4f} ({target_summary['num_solved']}/{num_samples}) | "
                f"pass@16={target_summary['pass_at_16']:.3f}{extra_p} | "
                f"syntax={target_summary['syntax_rate']:.2f} | "
                f"dim_ok={target_summary['dim_ok_rate']:.2f} | "
                f"div={target_summary['div_rate']:.2f} pow={target_summary['pow_rate']:.2f} | "
                f"rew={target_summary['mean_reward']:+.3f}+/-{target_summary['std_reward']:.3f}",
                flush=True,
            )
    finally:
        if model is not None:
            del model
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    return {
        "jsonl_path": str(jsonl_path),
        "summary_path": str(summary_path),
        "targets": all_summaries,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 Zero-Shot pass@1 & pass@16 Baseline Audit across Tiers 1-3."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--targets",
        nargs="+",
        default=list(ALL_BASELINE_TARGETS.keys()),
        help="Subset of targets to evaluate.",
    )
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--symbol-swap", action="store_true")
    parser.add_argument(
        "--no-prime-prefix",
        action="store_true",
        help="Disable appending 'CURRENT_ASSUMPTION:' format cue for base models.",
    )
    parser.add_argument(
        "--no-few-shot",
        action="store_true",
        help="Disable the 2-shot pre-1913 (Ohm & Hooke) format examples.",
    )
    parser.add_argument(
        "--reward-version",
        choices=VALID_REWARD_VERSIONS,
        default="v1",
        help="Oracle reward version: v1 (Phase 1-4a), v2 (Stage 4b+), or v3 (Stage C hardened).",
    )
    parser.add_argument(
        "--matched-null-phrasing",
        action="store_true",
        help="Use Standard framing with Swap-matched 'contradict the null baseline' phrasing (control).",
    )
    parser.add_argument(
        "--quantization",
        choices=("auto", "none", "4bit"),
        default="auto",
    )
    parser.add_argument("--output-dir", default="results/phase2")
    parser.add_argument(
        "--drive-dir",
        default="/content/drive/MyDrive/discovery-1913-rlvr/phase2",
    )
    parser.add_argument(
        "--init-adapter-path",
        default=None,
        help="Optional first-stage adapter (e.g. Option B) to merge before applying --adapter-path.",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Optional PEFT LoRA adapter directory to load onto the (optionally init-merged) base model.",
    )
    parser.add_argument(
        "--output-alias",
        default=None,
        help="Optional custom filename stem (writes <alias>.jsonl and <alias>_summary.json).",
    )
    parser.add_argument("--allow-non-base", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_zero_shot_baseline(
        model_id=args.model_id,
        targets=args.targets,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        symbol_swap=args.symbol_swap,
        prime_prefix=not args.no_prime_prefix,
        use_few_shot=not args.no_few_shot,
        reward_version=args.reward_version,
        matched_null_phrasing=args.matched_null_phrasing,
        quantization=args.quantization,
        output_dir=Path(args.output_dir),
        drive_dir=Path(args.drive_dir) if args.drive_dir else None,
        allow_non_base=args.allow_non_base,
        adapter_path=args.adapter_path,
        init_adapter_path=args.init_adapter_path,
        output_alias=args.output_alias,
    )


if __name__ == "__main__":
    main()
