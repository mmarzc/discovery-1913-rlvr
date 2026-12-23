"""Tier-1 Warmup Oracle: Linear recession velocity vs. distance (`v = kappa * d`).

Calibration Documentation (Pure Consistent SI Units):
- Distance `d`: meters (`m`), dimension `[0, 1, 0]` (converted from 2–25 Mpc prompt
  range and 50–500 Mpc held-out range via `1 Mpc = 3.085677581491367e22 m`).
- Radial recession velocity `v`: meters per second (`m/s`), dimension `[0, 1, -1]`.
- Era-neutral calibration constant `kappa`: `2.2685455e-18 s^-1` (modern value
  corresponding to `70.0 (km/s)/Mpc`, contrasted with the 1929 estimate ~530 km/s/Mpc
  ~= `1.72e-17 s^-1`), dimension `[0, 0, -1]`.
- Speed of light `c`: `299792458.0 m/s`, dimension `[0, 1, -1]`.

Why pure SI + era-neutral `kappa`:
1. Zero symbol leakage: Hubble's initial (`H0`) never appears in prompts or symbols.
2. Exact physical unit consistency: `c / d` and `kappa` share identical SI units (`s^-1`)
   and `kappa * d / c` is the exact dimensionless ratio `v / c`, ensuring exact physical
   covariance under arbitrary `(alpha_M, alpha_L, alpha_T)` unit rescaling.

Split Design:
- Prompt (in-distribution): 8 nearby spiral nebulae spanning `d in [6.17e22, 7.71e23] m`
  (2.0–25.0 Mpc; `v in [1.40e5, 1.75e6] m/s`).
- Held-out extrapolation: 12 distant spiral nebulae spanning `d in [1.54e24, 1.54e25] m`
  (50.0–500.0 Mpc; 2x to 20x beyond prompt range) plus 3 unit-covariant rescaled rows.

Classical 1913 Prior: `0` (static spatial distribution with zero systematic recession).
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

MPC_TO_M = 3.085677581491367e22
MODERN_KM_S_MPC = 70.0
KAPPA_SI = (MODERN_KM_S_MPC * 1000.0) / MPC_TO_M  # 2.2685455026213597e-18 s^-1
C_SI = 299792458.0

# Prompt-exposed nearby nebulae distances (2.0–25.0 Mpc expressed in SI meters).
_TRAIN_D_MPC = np.array([2.0, 4.5, 7.0, 10.0, 13.5, 17.0, 21.0, 25.0], dtype=np.float64)
_TRAIN_D = _TRAIN_D_MPC * MPC_TO_M
_TRAIN_V = KAPPA_SI * _TRAIN_D

# Strictly held-out high-distance extrapolation split (50.0–500.0 Mpc in SI meters).
_EXTRAP_D_MPC = np.array(
    [50.0, 75.0, 100.0, 135.0, 175.0, 220.0, 270.0, 320.0, 380.0, 430.0, 470.0, 500.0],
    dtype=np.float64,
)
_EXTRAP_D = _EXTRAP_D_MPC * MPC_TO_M
_EXTRAP_V = KAPPA_SI * _EXTRAP_D


def _format_table(
    d_vals: np.ndarray,
    v_vals: np.ndarray,
    d_col: str,
    v_col: str,
    row_order: Sequence[int] | None = None,
) -> str:
    indices = range(len(d_vals)) if row_order is None else row_order
    rows = [f"  {d_col + ' (m)':<18}{v_col + ' (m/s)':<18}"]
    for i in indices:
        rows.append(f"  {d_vals[i]:<18.4e}{v_vals[i]:<18.4e}")
    return "\n".join(rows)


def _build_prompt(
    symbol_swap: bool = False,
    row_order: Sequence[int] | None = None,
    matched_null_phrasing: bool = False,
    obs_noise_pct: float = 0.0,
    noise_seed: int = 42,
) -> str:
    v_display = _TRAIN_V
    if obs_noise_pct > 0.0:
        rng = np.random.default_rng(int(noise_seed))
        factors = np.clip(1.0 + rng.normal(0.0, float(obs_noise_pct), size=_TRAIN_V.shape), 0.5, 1.5)
        v_display = _TRAIN_V * factors
    if not symbol_swap:
        if matched_null_phrasing:
            null_para = (
                "Observed line-of-sight recession velocities v (in m/s) across distances d "
                "(in meters) contradict the prevailing static-distribution null baseline (v = 0)."
            )
        else:
            null_para = (
                "Under the prevailing static-distribution hypothesis, nebulae exhibit only random\n"
                "peculiar motions with zero systematic recession velocity (v = 0)."
            )
        return f"""Astrophysical Spectroscopy Note (1913)

Recent photographic spectrograms of faint spiral nebulae show systematic
displacements of known absorption lines toward longer wavelengths. Interpreted
through Doppler's principle (1842), these shifts yield positive line-of-sight
recession velocities v (in m/s) at estimated distances d (in meters).

{null_para}

Available physical quantities and SI constants:
  d: estimated distance to the nebula in meters (dimension: L)
  kappa = {KAPPA_SI:.7e} s^-1: empirical inverse-time proportionality constant (dimension: T^-1)
  c = {C_SI:.1f} m/s: speed of light in vacuum (dimension: L T^-1)

Observed catalog (nearby nebulae, SI units):
{_format_table(_TRAIN_D, v_display, "d", "v", row_order=row_order)}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
physical assumption and a concise plain algebraic formula predicting v (in m/s)
for distant nebulae using only kappa, d, c, pi, and operators +, -, *, /, ^, sqrt,
followed by END.
CURRENT_ASSUMPTION:"""
    return f"""Empirical Scaling Analysis

Precision SI measurements of an observable y (units: m/s, dimension L T^-1)
against an independent variable x1 (units: m, dimension L) contradict the
null baseline y = 0.

Available quantities and SI constants:
  x1: independent length-type variable in meters (dimension: L)
  k0 = {KAPPA_SI:.7e} s^-1: calibrated inverse-time constant (dimension: T^-1)
  k1 = {C_SI:.1f} m/s: calibrated velocity constant (dimension: L T^-1)

Observed calibration table (SI units):
{_format_table(_TRAIN_D, v_display, "x1", "y", row_order=row_order)}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
assumption and a concise plain algebraic formula predicting y (in m/s) for larger x1
using only k0, x1, k1, pi, and operators +, -, *, /, ^, sqrt, followed by END.
CURRENT_ASSUMPTION:"""


_PROMPT_STANDARD = _build_prompt(symbol_swap=False)
_PROMPT_STANDARD_MATCHED = _build_prompt(symbol_swap=False, matched_null_phrasing=True)
_PROMPT_SWAPPED = _build_prompt(symbol_swap=True)


def build_hubble_oracle() -> PhysicsOracle:
    symbol_dims = {
        "kappa": dim(0, 0, -1),
        "d": dim(0, 1, 0),
        "c": dim(0, 1, -1),
    }
    target_dim = dim(0, 1, -1)
    base_extrap_data = {
        "kappa": np.full_like(_EXTRAP_D, KAPPA_SI),
        "d": _EXTRAP_D.copy(),
        "c": np.full_like(_EXTRAP_D, C_SI),
    }
    extrap_data, extrap_target = append_unit_covariant_rows(
        base_extrap_data,
        _EXTRAP_V.copy(),
        symbol_dims=symbol_dims,
        target_dim=target_dim,
    )
    spec = OracleSpec(
        name="hubble",
        target_symbol="v",
        target_dim=target_dim,
        symbol_dims=symbol_dims,
        input_symbols=("d",),
        symbol_swap_map={
            "kappa": "k0",
            "d": "x1",
            "c": "k1",
        },
        target_swap_symbol="y",
        true_equation="kappa * d",
        prior_equation="0",
        train_data={
            "kappa": np.full_like(_TRAIN_D, KAPPA_SI),
            "d": _TRAIN_D.copy(),
            "c": np.full_like(_TRAIN_D, C_SI),
        },
        extrap_data=extrap_data,
        extrap_target=extrap_target,
        prompt_standard=_PROMPT_STANDARD,
        prompt_swapped=_PROMPT_SWAPPED,
        prompt_standard_matched=_PROMPT_STANDARD_MATCHED,
        prompt_builder=_build_prompt,
        calibration_notes=(
            "Pure SI units (m, m/s, s^-1): kappa = 2.2685455e-18 s^-1 "
            "(equivalent to 70.0 (km/s)/Mpc, contrasted with 1929 estimate ~530 km/s/Mpc), "
            "c = 299792458.0 m/s, plus 3 unit-covariant extrapolation rows."
        ),
    )
    return PhysicsOracle(spec)


ORACLE = build_hubble_oracle()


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
