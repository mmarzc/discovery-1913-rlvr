"""Synthetic 2-Variable Division Oracle: Porous-Chalk Effusion Flux (`phi = eta / r`).

Purpose in the v2.0 Experimental Ladder:
1. 100% zero-leakage 2-variable division rung (`a / b`): bridges `hubble` (`kappa * d`,
   multiplicative) and `de_broglie` (`h / p`, division with 1900/1905 Planck radiation
   overlap) using an invented 1913 laboratory setup with ZERO historical overlap.
2. Tests whether off-policy verification-gated replay or larger group size (`G=64`)
   cracks a pure division law with realistic SI distractors (`m`, `tau`), and whether
   Belief-Equation Decoupling generalizes beyond multiplicative `hubble`.

Target Law (Pure Consistent SI Units):
    phi = eta / r

Variables & Exact `[M, L, T]` Dimensions:
- `eta`: calibrated chalk-permeation constant in `kg m^-1 s^-1`, dimension `[1, -1, -1]`
- `r`: chalk disc thickness in `m`, dimension `[0, 1, 0]` (active input variable)
- `m`: brass clamp mass in `kg`, dimension `[1, 0, 0]` [DECOY]
- `tau`: balance damping interval in `s`, dimension `[0, 0, 1]` [DECOY]
- `phi`: steady mass-effusion flux in `kg m^-2 s^-1`, dimension `[1, -2, -1]`

Note on Dimensionally Valid Competing Hypothesis:
- `m / (r^2 * tau)` also has exact dimension `[1, -2, -1]` and uses `r`, but scales as
  `1 / r^2` instead of `1 / r` and fails extrapolation catastrophically under Reward v3's
  scale-free shape bridge.

Classical 1913 Prior: `0` (impermeable-disc baseline predicts zero effusion flux).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from oracles.base import (
    DEFAULT_PARSIMONY_WEIGHT,
    OracleSpec,
    PhysicsOracle,
    append_unit_covariant_rows,
    dim,
)

ETA_SI = 2.45e-3  # kg m^-1 s^-1
M_CLAMP_SI = 0.150  # kg (decoy)
TAU_BALANCE_SI = 4.20  # s (decoy)


def _true_flux(r: np.ndarray) -> np.ndarray:
    return ETA_SI / r


# Prompt-exposed benchtop runs (6 thicknesses across 1 decade).
_TRAIN_R = np.array([1.0e-3, 2.0e-3, 3.5e-3, 5.0e-3, 7.5e-3, 1.0e-2], dtype=np.float64)
_TRAIN_PHI = _true_flux(_TRAIN_R)

# Strictly held-out extrapolation across 5+ orders of magnitude + unit-covariant rows.
_EXTRAP_R = np.array(
    [5.0e-5, 2.0e-4, 2.5e-2, 8.0e-2, 3.0e-1, 1.2, 5.0, 20.0],
    dtype=np.float64,
)
_EXTRAP_PHI = _true_flux(_EXTRAP_R)


def _format_table(
    r_vals: np.ndarray,
    phi_vals: np.ndarray,
    r_label: str,
    y_label: str,
    row_order: Sequence[int] | None = None,
) -> str:
    indices = range(len(r_vals)) if row_order is None else row_order
    rows = [f"  {r_label + ' (m)':<20}{y_label + ' (kg/m^2/s)':<24}"]
    for i in indices:
        rows.append(f"  {r_vals[i]:<20.4e}{phi_vals[i]:<24.5e}")
    return "\n".join(rows)


def _build_prompt(
    symbol_swap: bool = False,
    row_order: Sequence[int] | None = None,
    obs_noise_pct: float = 0.0,
    noise_seed: int = 42,
) -> str:
    phi_display = _TRAIN_PHI
    if obs_noise_pct > 0.0:
        rng = np.random.default_rng(int(noise_seed))
        factors = np.clip(
            1.0 + rng.normal(0.0, float(obs_noise_pct), size=_TRAIN_PHI.shape),
            0.5,
            1.5,
        )
        phi_display = _TRAIN_PHI * factors
    if not symbol_swap:
        return f"""Porous-Chalk Effusion Note (1913)

Precision gravimetric measurements across compressed chalk discs of thickness r
(in meters) show a steady vapour mass-effusion flux phi (in kg m^-2 s^-1,
dimension M L^-2 T^-1) driven by a calibrated permeation constant eta.

Under the classical sealed-disc hypothesis, compressed chalk permits no steady
vapour effusion flux (phi = 0).

Available physical quantities and SI constants:
  r: compressed chalk disc thickness in meters (dimension: L)
  eta = {ETA_SI:.4e} kg m^-1 s^-1: calibrated permeation constant (dimension: M L^-1 T^-1)
  m = {M_CLAMP_SI:.3f} kg: brass clamp mass (dimension: M)
  tau = {TAU_BALANCE_SI:.2f} s: balance damping interval (dimension: T)

Observed effusion measurements (SI units):
{_format_table(_TRAIN_R, phi_display, "r", "phi", row_order=row_order)}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
physical assumption and a concise, dimensionally consistent plain algebraic
formula predicting phi (in kg m^-2 s^-1) for thicker or thinner discs using
only eta, r, m, tau, pi, and operators +, -, *, /, ^, sqrt, followed by END.
CURRENT_ASSUMPTION:"""
    return f"""Empirical Flux Scaling Analysis

Precision SI measurements of an output flux y (units: kg m^-2 s^-1,
dimension M L^-2 T^-1) against an independent length variable x1 (units: m,
dimension L) contradict the null baseline y = 0.

Available quantities and SI constants:
  x1: independent length-type variable in meters (dimension: L)
  k0 = {ETA_SI:.4e} kg m^-1 s^-1: calibrated transfer constant (dimension: M L^-1 T^-1)
  k1 = {M_CLAMP_SI:.3f} kg: calibrated mass constant (dimension: M)
  k2 = {TAU_BALANCE_SI:.2f} s: calibrated time constant (dimension: T)

Calibration table (SI units):
{_format_table(_TRAIN_R, phi_display, "x1", "y", row_order=row_order)}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
assumption and a concise, dimensionally consistent plain algebraic formula
predicting y (in kg m^-2 s^-1) across wide variations in x1 using only
k0, x1, k1, k2, pi, and operators +, -, *, /, ^, sqrt, followed by END.
CURRENT_ASSUMPTION:"""


_PROMPT_STANDARD = _build_prompt(symbol_swap=False)
_PROMPT_SWAPPED = _build_prompt(symbol_swap=True)


def build_synthetic_2var_div_oracle() -> PhysicsOracle:
    symbol_dims = {
        "eta": dim(1, -1, -1),
        "r": dim(0, 1, 0),
        "m": dim(1, 0, 0),
        "tau": dim(0, 0, 1),
    }
    target_dim = dim(1, -2, -1)
    base_extrap_data = {
        "eta": np.full_like(_EXTRAP_R, ETA_SI),
        "r": _EXTRAP_R.copy(),
        "m": np.full_like(_EXTRAP_R, M_CLAMP_SI),
        "tau": np.full_like(_EXTRAP_R, TAU_BALANCE_SI),
    }
    extrap_data, extrap_target = append_unit_covariant_rows(
        base_extrap_data,
        _EXTRAP_PHI.copy(),
        symbol_dims=symbol_dims,
        target_dim=target_dim,
    )
    spec = OracleSpec(
        name="synthetic_2var_div",
        target_symbol="phi",
        target_dim=target_dim,
        symbol_dims=symbol_dims,
        input_symbols=("r",),
        symbol_swap_map={
            "eta": "k0",
            "r": "x1",
            "m": "k1",
            "tau": "k2",
        },
        target_swap_symbol="y",
        true_equation="eta / r",
        prior_equation="0",
        train_data={
            "eta": np.full_like(_TRAIN_R, ETA_SI),
            "r": _TRAIN_R.copy(),
            "m": np.full_like(_TRAIN_R, M_CLAMP_SI),
            "tau": np.full_like(_TRAIN_R, TAU_BALANCE_SI),
        },
        extrap_data=extrap_data,
        extrap_target=extrap_target,
        prompt_standard=_PROMPT_STANDARD,
        prompt_swapped=_PROMPT_SWAPPED,
        prompt_builder=_build_prompt,
        calibration_notes=(
            "100% zero-leakage synthetic 2-variable division law (phi = eta / r) in pure "
            "SI [M, L, T] units with distractors m and tau, plus 3 unit-covariant rows."
        ),
    )
    return PhysicsOracle(spec)


ORACLE = build_synthetic_2var_div_oracle()


def get_prompt(symbol_swap: bool = False, shuffle_seed: int | None = None) -> str:
    return ORACLE.get_prompt(symbol_swap=symbol_swap, shuffle_seed=shuffle_seed)


def score_completion(
    text: str,
    symbol_swap: bool = False,
    random_reward: bool = False,
    seed: int | None = None,
    parsimony_weight: float = DEFAULT_PARSIMONY_WEIGHT,
    reward_version: str = "v1",
) -> dict[str, Any]:
    return ORACLE.score_completion(
        text=text,
        symbol_swap=symbol_swap,
        random_reward=random_reward,
        seed=seed,
        parsimony_weight=parsimony_weight,
        reward_version=reward_version,
    )
