"""Synthetic 3-Variable Middle-Rung Oracle: Anomalous Baffle Shear Modulus (`gamma = 3 * m * u / w**2`).

Purpose in the Experimental Ladder:
1. Middle difficulty rung between 2-variable targets (`hubble`, `de_broglie`) and 5-variable
   `mercury`: combines `*`, `/`, `^2`, and a clean integer prefactor `3` across 3 active
   variables (`m`, `u`, `w`) plus 1 realistic decoy variable (`tau`).
2. 100% zero-leakage control: a completely invented 1913-era fictional laboratory phenomenon
   with zero historical pre-1913 or post-1913 physics overlap (eliminating algebraic overlap
   caveats such as Planck 1900 / photon-momentum 1905 on `h / p`).

Target Law (Pure Consistent SI Units):
    gamma = 3 * m * u / w**2

Variables & Exact `[M, L, T]` Dimensions:
- `m`: suspended brass-bob mass in `kg`, dimension `[1, 0, 0]` (`M`)
- `u`: steady air-jet drift speed in `m/s`, dimension `[0, 1, -1]` (`L T^-1`)
- `w`: baffle slot aperture width in `m`, dimension `[0, 1, 0]` (`L`)
- `tau`: strobe observation interval in `s`, dimension `[0, 0, 1]` (`T`)  [DECOY]
- `gamma`: anomalous transverse shear-transfer modulus in `kg m^-1 s^-1`, dimension `[1, -1, -1]`

Note on Dimensionally Valid Decoy Distractor:
- `m / (w * tau)` also has exact dimension `[1, -1, -1]`, but fails catastrophically on the
  held-out extrapolation split where `tau` varies across 3+ orders of magnitude independently
  of `(m, u, w)`.

Split Design:
- Prompt (in-distribution): 6 benchtop runs spanning `m in [0.02, 0.12] kg`,
  `u in [0.15, 0.65] m/s`, `w in [0.005, 0.015] m`, `tau in [0.50, 2.50] s`.
- Held-out extrapolation: 10 wide-range unseen runs (`m` up to `8.0 kg`, `u` up to `12.0 m/s`,
  `w` spanning `0.001–0.050 m`, `tau` spanning `0.02–50.0 s`) plus 3 unit-covariant rows.

Classical 1913 Prior: `0` (inviscid uncoupled baseline predicts zero anomalous shear modulus).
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


def _true_modulus(m: np.ndarray, u: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (3.0 * m * u) / (w ** 2)


# Prompt-exposed benchtop trials (6 runs; tau varies independently as a decoy).
_TRAIN_M = np.array([0.020, 0.035, 0.050, 0.075, 0.095, 0.120], dtype=np.float64)
_TRAIN_U = np.array([0.150, 0.280, 0.220, 0.410, 0.520, 0.650], dtype=np.float64)
_TRAIN_W = np.array([0.0050, 0.0080, 0.0060, 0.0100, 0.0120, 0.0150], dtype=np.float64)
_TRAIN_TAU = np.array([0.50, 1.80, 0.75, 2.50, 1.10, 2.10], dtype=np.float64)
_TRAIN_GAMMA = _true_modulus(_TRAIN_M, _TRAIN_U, _TRAIN_W)

# Strictly held-out wide-range extrapolation split (disjoint scales + extreme decoy tau spread).
_EXTRAP_M = np.array(
    [0.50, 1.20, 2.50, 4.00, 8.00, 0.25, 0.80, 1.80, 3.20, 6.50],
    dtype=np.float64,
)
_EXTRAP_U = np.array(
    [1.50, 3.20, 5.50, 8.00, 12.00, 2.20, 4.50, 7.00, 9.50, 11.00],
    dtype=np.float64,
)
_EXTRAP_W = np.array(
    [0.0020, 0.0030, 0.0040, 0.0200, 0.0350, 0.0010, 0.0250, 0.0035, 0.0400, 0.0500],
    dtype=np.float64,
)
_EXTRAP_TAU = np.array(
    [0.02, 15.0, 0.05, 40.0, 0.10, 50.0, 0.03, 25.0, 0.08, 35.0],
    dtype=np.float64,
)
_EXTRAP_GAMMA = _true_modulus(_EXTRAP_M, _EXTRAP_U, _EXTRAP_W)


def _format_standard_table(
    row_order: Sequence[int] | None = None,
    gamma_vals: np.ndarray | None = None,
) -> str:
    g_arr = _TRAIN_GAMMA if gamma_vals is None else gamma_vals
    indices = range(len(_TRAIN_M)) if row_order is None else row_order
    rows = [
        f"  {'Trial':<10}{'m (kg)':<12}{'u (m/s)':<12}{'w (m)':<12}{'tau (s)':<12}{'gamma (kg/m/s)':<16}"
    ]
    for pos, i in enumerate(indices, start=1):
        rows.append(
            f"  {'Run ' + str(pos):<10}{_TRAIN_M[i]:<12.4e}{_TRAIN_U[i]:<12.4e}"
            f"{_TRAIN_W[i]:<12.4e}{_TRAIN_TAU[i]:<12.3f}{g_arr[i]:<16.5e}"
        )
    return "\n".join(rows)


def _format_swapped_table(
    row_order: Sequence[int] | None = None,
    gamma_vals: np.ndarray | None = None,
) -> str:
    g_arr = _TRAIN_GAMMA if gamma_vals is None else gamma_vals
    indices = range(len(_TRAIN_M)) if row_order is None else row_order
    rows = [
        f"  {'Case':<10}{'x1 (kg)':<12}{'x2 (m/s)':<12}{'x3 (m)':<12}{'x4 (s)':<12}{'y (kg/m/s)':<16}"
    ]
    for pos, i in enumerate(indices, start=1):
        rows.append(
            f"  {'Case ' + str(pos):<10}{_TRAIN_M[i]:<12.4e}{_TRAIN_U[i]:<12.4e}"
            f"{_TRAIN_W[i]:<12.4e}{_TRAIN_TAU[i]:<12.3f}{g_arr[i]:<16.5e}"
        )
    return "\n".join(rows)


def _build_prompt(
    symbol_swap: bool = False,
    row_order: Sequence[int] | None = None,
    obs_noise_pct: float = 0.0,
    noise_seed: int = 42,
) -> str:
    g_display = _TRAIN_GAMMA
    if obs_noise_pct > 0.0:
        rng = np.random.default_rng(int(noise_seed))
        factors = np.clip(
            1.0 + rng.normal(0.0, float(obs_noise_pct), size=_TRAIN_GAMMA.shape),
            0.5,
            1.5,
        )
        g_display = _TRAIN_GAMMA * factors
    if not symbol_swap:
        return f"""Rotary Brass-Drum Baffle Damping Note (1913)

Precision laboratory measurements on a slotted brass acoustic baffle drum reveal
an anomalous transverse shear-transfer modulus gamma (in kg m^-1 s^-1, dimension
M L^-1 T^-1) when a suspended brass bob of mass m is driven across a steady
air-jet of speed u past a baffle slot of width w, recorded over strobe interval tau.

Under the ideal inviscid uncoupled baffle hypothesis, no anomalous transverse
shear-transfer modulus develops (gamma = 0).

Available physical quantities (SI units):
  m: suspended brass bob mass in kg (dimension: M)
  u: steady air-jet drift speed in m/s (dimension: L T^-1)
  w: baffle slot aperture width in m (dimension: L)
  tau: strobe observation interval in s (dimension: T)

Observed baffle damping trials (SI units):
{_format_standard_table(row_order=row_order, gamma_vals=g_display)}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
physical assumption and a concise, dimensionally consistent plain algebraic formula
predicting gamma (in kg m^-1 s^-1) across wide variations in m, u, w, and tau
using only m, u, w, tau, pi, and operators +, -, *, /, ^, sqrt, followed by END.
CURRENT_ASSUMPTION:"""
    return f"""Three-Variable Empirical Modulus Scaling Analysis

Precision SI measurements of an output modulus y (units: kg m^-1 s^-1,
dimension M L^-1 T^-1) across controlled inputs x1, x2, x3, x4 contradict
the null baseline y = 0.

Available quantities (SI units):
  x1: mass-type input in kg (dimension: M)
  x2: velocity-type input in m/s (dimension: L T^-1)
  x3: length-type input in m (dimension: L)
  x4: time-type input in s (dimension: T)

Calibration table (SI units):
{_format_swapped_table(row_order=row_order, gamma_vals=g_display)}

Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief
assumption and a concise, dimensionally consistent plain algebraic formula
predicting y (in kg m^-1 s^-1) across wide variations in x1, x2, x3, and x4
using only x1, x2, x3, x4, pi, and operators +, -, *, /, ^, sqrt, followed by END.
CURRENT_ASSUMPTION:"""


_PROMPT_STANDARD = _build_prompt(symbol_swap=False)
_PROMPT_SWAPPED = _build_prompt(symbol_swap=True)


def build_synthetic_3var_oracle() -> PhysicsOracle:
    symbol_dims = {
        "m": dim(1, 0, 0),
        "u": dim(0, 1, -1),
        "w": dim(0, 1, 0),
        "tau": dim(0, 0, 1),
    }
    target_dim = dim(1, -1, -1)
    base_extrap_data = {
        "m": _EXTRAP_M.copy(),
        "u": _EXTRAP_U.copy(),
        "w": _EXTRAP_W.copy(),
        "tau": _EXTRAP_TAU.copy(),
    }
    extrap_data, extrap_target = append_unit_covariant_rows(
        base_extrap_data,
        _EXTRAP_GAMMA.copy(),
        symbol_dims=symbol_dims,
        target_dim=target_dim,
    )
    spec = OracleSpec(
        name="synthetic_3var",
        target_symbol="gamma",
        target_dim=target_dim,
        symbol_dims=symbol_dims,
        input_symbols=("m", "u", "w", "tau"),
        symbol_swap_map={
            "m": "x1",
            "u": "x2",
            "w": "x3",
            "tau": "x4",
        },
        target_swap_symbol="y",
        true_equation="3 * m * u / w**2",
        prior_equation="0",
        train_data={
            "m": _TRAIN_M.copy(),
            "u": _TRAIN_U.copy(),
            "w": _TRAIN_W.copy(),
            "tau": _TRAIN_TAU.copy(),
        },
        extrap_data=extrap_data,
        extrap_target=extrap_target,
        prompt_standard=_PROMPT_STANDARD,
        prompt_swapped=_PROMPT_SWAPPED,
        prompt_builder=_build_prompt,
        calibration_notes=(
            "100% synthetic 1913-era fictional baffle-damping law (gamma = 3 * m * u / w^2) "
            "in pure SI [M, L, T] units with decoy variable tau (allowing dim-ok decoy "
            "m / (w * tau) which fails wide-tau extrapolation), plus 3 unit-covariant rows."
        ),
    )
    return PhysicsOracle(spec)


ORACLE = build_synthetic_3var_oracle()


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
