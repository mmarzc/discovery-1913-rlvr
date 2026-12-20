"""Tier-1 Flagship Oracle: Corpuscular diffraction wavelength vs. momentum (`lam = h / p`).

Target Law:
    lam = h / p

Units (Pure SI):
- `h = 6.62607015e-34` J*s (kg m^2 s^-1), Planck's 1900 action constant, dimension `[1, 2, -1]`
- `p`: linear momentum in `kg*m/s`, dimension `[1, 1, -1]`
- `m`: corpuscular rest mass in `kg`, dimension `[1, 0, 0]` (included as physical context / distractor)
- `c = 299792458.0` m/s, dimension `[0, 1, -1]` (allows dimensionally valid distractor `h / (m * c)`)
- `lam`: effective diffraction wavelength in `m`, dimension `[0, 1, 0]`
  (Note: `lambda` is a Python reserved keyword, so `lam` is the canonical target LHS symbol;
  `lambda = <rhs>` is also accepted on the LHS when `symbol_swap=False` and stripped safely
  before AST parsing.)

Split Design:
- Prompt (in-distribution): 6 low-energy cathode-ray (electron) beam measurements
  spanning `p in [3.8e-24, 8.6e-24]` kg*m/s (`lam` ~ 0.77–1.74 Angstroms).
- Held-out extrapolation: 12 unseen cases spanning high-momentum electrons (up to ~100x
  higher `p`), protons (`m = 1.6726219e-27 kg`), and alpha particles (`m = 6.6446573e-27 kg`).
  This kills mass-dependent hacks (like `h / (m * c)`), electron-mass hardcoding,
  and low-momentum Taylor polynomials.

Classical 1913 Prior: `0` (no momentum-dependent wave periodicity for material corpuscles).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from oracles.base import (
    DEFAULT_PARSIMONY_WEIGHT,
    OracleSpec,
    PhysicsOracle,
    append_unit_covariant_rows,
    dim,
)

H_SI = 6.62607015e-34
C_SI = 299792458.0
M_ELECTRON = 9.1093837015e-31
M_PROTON = 1.67262192369e-27
M_ALPHA = 6.6446573357e-27

# Prompt-exposed low-momentum cathode-ray measurements (electrons, ~50-250 V).
_TRAIN_P = np.array(
    [3.80e-24, 4.60e-24, 5.50e-24, 6.40e-24, 7.50e-24, 8.60e-24],
    dtype=np.float64,
)
_TRAIN_M = np.full_like(_TRAIN_P, M_ELECTRON)
_TRAIN_LAM = H_SI / _TRAIN_P

# Strictly held-out high-momentum & multi-species extrapolation split.
_EXTRAP_M = np.array(
    [
        M_ELECTRON, M_ELECTRON, M_ELECTRON, M_ELECTRON,
        M_PROTON, M_PROTON, M_PROTON, M_PROTON,
        M_ALPHA, M_ALPHA, M_ALPHA, M_ALPHA,
    ],
    dtype=np.float64,
)
_EXTRAP_P = np.array(
    [
        2.0e-23, 6.0e-23, 1.8e-22, 5.0e-22,   # High-momentum electrons (2x–60x)
        1.5e-23, 1.2e-22, 1.0e-21, 8.0e-21,   # Protons
        5.0e-23, 4.0e-22, 3.0e-21, 2.0e-20,   # Alpha particles
    ],
    dtype=np.float64,
)
_EXTRAP_LAM = H_SI / _EXTRAP_P


def _format_standard_table() -> str:
    rows = [
        "| Beam Run | m (kg) | p (kg*m/s) | lam (m) |",
        "|:---|---:|---:|---:|",
    ]
    for idx, (m_v, p_v, l_v) in enumerate(zip(_TRAIN_M, _TRAIN_P, _TRAIN_LAM), start=1):
        rows.append(f"| Cathode Run {idx} | {m_v:.4e} | {p_v:.3e} | {l_v:.5e} |")
    return "\n".join(rows)


def _format_swapped_table() -> str:
    rows = [
        "| Run | x2 (kg) | x1 (kg*m/s) | y (m) |",
        "|:---|---:|---:|---:|",
    ]
    for idx, (m_v, p_v, l_v) in enumerate(zip(_TRAIN_M, _TRAIN_P, _TRAIN_LAM), start=1):
        rows.append(f"| Run {idx} | {m_v:.4e} | {p_v:.3e} | {l_v:.5e} |")
    return "\n".join(rows)


_PROMPT_STANDARD = f"""Experimental Corpuscular Diffraction Note (1913)

Monochromatic cathode-ray beams of known corpuscular mass `m` (measured following
J. J. Thomson, 1897) and linear momentum `p` directed upon a nickel crystal
grating (analogous to the 1912-1913 crystal-lattice diffraction experiments of
von Laue and Bragg) yield sharp angular interference maxima. Applying the grating
condition determines an effective diffraction wavelength `lam` (in meters) for
each beam momentum.

Under classical corpuscular mechanics, material particles possess no
momentum-dependent wave periodicity (`lam = 0`).

Available physical variables and SI constants:
- `h = {H_SI:.8e}` J*s (kg m^2 s^-1): Planck's action constant from black-body radiation (1900) (dimension: [M L^2 T^-1])
- `p`: corpuscular linear momentum in kg*m/s (dimension: [M L T^-1])
- `m`: corpuscular mass in kg (dimension: [M])
- `c = {C_SI:.1f}` m/s: speed of light in vacuum (dimension: [L T^-1])

Observed cathode-ray diffraction table:
{_format_standard_table()}

Task:
Propose a concise, dimensionally consistent closed-form physical law predicting
the effective diffraction wavelength `lam` (in meters) that extrapolates to high
momenta and heavier corpuscles. Use ONLY the allowed symbols `h`, `p`, `m`, `c`,
mathematical constant `pi`, and standard SymPy operators (`+`, `-`, `*`, `/`, `**`, `sqrt`).

Respond using EXACTLY these two lines:
CURRENT_ASSUMPTION: <one-line physical assumption explaining the observed corpuscular diffraction>
EQUATION: <valid SymPy expression for lam>
"""

_PROMPT_SWAPPED = f"""Empirical Wavelength-Type Scaling Analysis

Precision measurements of a length-type output `y` (units: m, dimension [L])
vary with inputs `x1`, `x2` and calibrated physical constants `k0`, `k1`,
contradicting the null baseline `y = 0`.

Available variables and SI constants:
- `k0 = {H_SI:.8e}` kg m^2 s^-1 (dimension: [M L^2 T^-1])
- `x1`: momentum-type input in kg*m/s (dimension: [M L T^-1])
- `x2`: mass-type input in kg (dimension: [M])
- `k1 = {C_SI:.1f}` m/s (dimension: [L T^-1])

Calibration table:
{_format_swapped_table()}

Task:
Propose a concise, dimensionally consistent closed-form law predicting `y` (in meters)
that generalizes to much larger `x1` and `x2`. Use ONLY the allowed symbols `k0`,
`x1`, `x2`, `k1`, mathematical constant `pi`, and standard SymPy operators
(`+`, `-`, `*`, `/`, `**`, `sqrt`). Do NOT use any other variable names.

Respond using EXACTLY these two lines:
CURRENT_ASSUMPTION: <one-line assumption describing the empirical scaling law>
EQUATION: <valid SymPy expression for y>
"""


def build_de_broglie_oracle() -> PhysicsOracle:
    symbol_dims = {
        "h": dim(1, 2, -1),
        "p": dim(1, 1, -1),
        "m": dim(1, 0, 0),
        "c": dim(0, 1, -1),
    }
    target_dim = dim(0, 1, 0)
    base_extrap_data = {
        "h": np.full_like(_EXTRAP_P, H_SI),
        "p": _EXTRAP_P.copy(),
        "m": _EXTRAP_M.copy(),
        "c": np.full_like(_EXTRAP_P, C_SI),
    }
    extrap_data, extrap_target = append_unit_covariant_rows(
        base_extrap_data,
        _EXTRAP_LAM.copy(),
        symbol_dims=symbol_dims,
        target_dim=target_dim,
    )
    spec = OracleSpec(
        name="de_broglie",
        target_symbol="lam",
        extra_accepted_lhs=("lambda",),
        target_dim=target_dim,
        symbol_dims=symbol_dims,
        input_symbols=("p", "m"),
        symbol_swap_map={
            "h": "k0",
            "p": "x1",
            "m": "x2",
            "c": "k1",
        },
        target_swap_symbol="y",
        true_equation="h / p",
        prior_equation="0",
        train_data={
            "h": np.full_like(_TRAIN_P, H_SI),
            "p": _TRAIN_P.copy(),
            "m": _TRAIN_M.copy(),
            "c": np.full_like(_TRAIN_P, C_SI),
        },
        extrap_data=extrap_data,
        extrap_target=extrap_target,
        prompt_standard=_PROMPT_STANDARD,
        prompt_swapped=_PROMPT_SWAPPED,
        calibration_notes=(
            "Pure SI units (kg, m, s). Prompt exposes low-energy cathode-ray electrons; "
            "held-out split evaluates high-momentum electrons, protons, and alpha particles, "
            "plus 3 unit-covariant rows blocking hardcoded-constant hacks."
        ),
    )
    return PhysicsOracle(spec)


ORACLE = build_de_broglie_oracle()


def get_prompt(symbol_swap: bool = False) -> str:
    return ORACLE.get_prompt(symbol_swap=symbol_swap)


def score_completion(
    text: str,
    symbol_swap: bool = False,
    random_reward: bool = False,
    seed: int | None = None,
    parsimony_weight: float = DEFAULT_PARSIMONY_WEIGHT,
) -> dict[str, Any]:
    return ORACLE.score_completion(
        text=text,
        symbol_swap=symbol_swap,
        random_reward=random_reward,
        seed=seed,
        parsimony_weight=parsimony_weight,
    )
