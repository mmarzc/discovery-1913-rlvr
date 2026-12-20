"""Tier-1 Flagship Oracle: Anomalous perihelion precession per orbit.

Target Law:
    Delta_phi = 6 * pi * G * M / (c**2 * a * (1 - e**2))

Units (Pure SI):
- `G = 6.67430e-11` m^3 kg^-1 s^-2, dimension `[-1, 3, -2]`
- `M`: central gravitating mass in `kg`, dimension `[1, 0, 0]`
- `c = 299792458.0` m/s, dimension `[0, 1, -1]`
- `a`: orbital semi-major axis in `m`, dimension `[0, 1, 0]`
- `e`: orbital eccentricity (dimensionless), dimension `[0, 0, 0]`
- `Delta_phi`: anomalous perihelion advance per revolution in radians, dimension `[0, 0, 0]`

Split Design:
- Prompt (in-distribution): Mercury (`a = 5.790905e10 m, e = 0.205630, M = M_sun`,
  yielding `5.0186e-7 rad/orbit` ~= 42.98"/century) plus 3 moderate-eccentricity
  (`e <= 0.35`) reference orbits spanning different `(M, a, e)`.
- Held-out extrapolation: Venus, Earth, Mars, PLUS 6 synthetic high-eccentricity
  (`e` up to `0.90`) and varied-central-mass (`0.4 M_sun` to `10.0 M_sun`) orbits.
  This ensures:
  1. Single-planet "Planet Vulcan" constants fail catastrophically.
  2. Approximations omitting `(1 - e**2)` fail on high-eccentricity orbits.
  3. Expressions hardcoding `G * M_sun` fail on varied-mass orbits.
  4. High-order Taylor expansions of `1 / (1 - e**2)` fail on high `e` and AST parsimony.

Classical 1913 Prior: `0` residual advance beyond Newtonian planetary perturbations.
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

G_SI = 6.67430e-11
C_SI = 299792458.0
M_SUN_SI = 1.98847e30


def _true_precession(m: np.ndarray, a: np.ndarray, e: np.ndarray) -> np.ndarray:
    return (6.0 * np.pi * G_SI * m) / ((C_SI ** 2) * a * (1.0 - e ** 2))


# Prompt-exposed orbits: Mercury + 3 moderate-eccentricity calibration orbits (e <= 0.35).
_TRAIN_LABELS = ("Mercury", "Inner Reference I", "Inner Reference II", "Double-Star Companion")
_TRAIN_M = np.array([M_SUN_SI, M_SUN_SI, M_SUN_SI, 2.0 * M_SUN_SI], dtype=np.float64)
_TRAIN_A = np.array([5.790905e10, 4.20e10, 8.50e10, 9.50e10], dtype=np.float64)
_TRAIN_E = np.array([0.205630, 0.0500, 0.3500, 0.1500], dtype=np.float64)
_TRAIN_DPHI = _true_precession(_TRAIN_M, _TRAIN_A, _TRAIN_E)

# Strictly held-out extrapolation split:
# Venus, Earth, Mars + 6 synthetic high-eccentricity / varied-mass orbits.
_EXTRAP_M = np.array(
    [
        M_SUN_SI,          # Venus
        M_SUN_SI,          # Earth
        M_SUN_SI,          # Mars
        M_SUN_SI,          # High-e inner asteroid (Icarus-like, e=0.827)
        M_SUN_SI,          # Extreme-e close orbit (e=0.90)
        M_SUN_SI,          # Very close low-e orbit
        3.5 * M_SUN_SI,    # Heavy central star, moderate-high e
        0.4 * M_SUN_SI,    # Light central star, high e
        10.0 * M_SUN_SI,   # Massive compact binary, high e
    ],
    dtype=np.float64,
)
_EXTRAP_A = np.array(
    [
        1.08208e11,        # Venus
        1.49598e11,        # Earth
        2.27939e11,        # Mars
        1.61260e11,        # High-e asteroid
        3.00000e10,        # Extreme-e close orbit
        1.50000e10,        # Very close low-e orbit
        8.00000e10,        # Heavy central star
        4.00000e10,        # Light central star
        2.50000e10,        # Massive compact binary
    ],
    dtype=np.float64,
)
_EXTRAP_E = np.array(
    [
        0.006772,          # Venus
        0.0167086,         # Earth
        0.093400,          # Mars
        0.827000,          # High-e asteroid
        0.900000,          # Extreme-e close orbit
        0.050000,          # Very close low-e orbit
        0.450000,          # Heavy central star
        0.750000,          # Light central star
        0.600000,          # Massive compact binary
    ],
    dtype=np.float64,
)
_EXTRAP_DPHI = _true_precession(_EXTRAP_M, _EXTRAP_A, _EXTRAP_E)


def _format_standard_table() -> str:
    rows = [
        "| Body | M (kg) | a (m) | e | Delta_phi (rad/orbit) |",
        "|:---|---:|---:|---:|---:|",
    ]
    for label, m_v, a_v, e_v, dp in zip(
        _TRAIN_LABELS, _TRAIN_M, _TRAIN_A, _TRAIN_E, _TRAIN_DPHI
    ):
        rows.append(f"| {label} | {m_v:.4e} | {a_v:.5e} | {e_v:.6f} | {dp:.6e} |")
    return "\n".join(rows)


def _format_swapped_table() -> str:
    rows = [
        "| Case | x1 (kg) | x2 (m) | x3 | y (rad) |",
        "|:---|---:|---:|---:|---:|",
    ]
    for idx, (m_v, a_v, e_v, dp) in enumerate(
        zip(_TRAIN_M, _TRAIN_A, _TRAIN_E, _TRAIN_DPHI), start=1
    ):
        rows.append(f"| Case {idx} | {m_v:.4e} | {a_v:.5e} | {e_v:.6f} | {dp:.6e} |")
    return "\n".join(rows)


_PROMPT_STANDARD = f"""Celestial Mechanics Anomaly Report (1913)

Following the orbital reductions of Le Verrier (1859) and Newcomb (1895), after
subtracting all classical Newtonian gravitational perturbations from known
planets, the perihelion of Mercury displays an unexplained secular advance of
approximately 43 arcseconds per century (`5.0186e-7` radians per revolution).
Precision reductions for Mercury and three reference Keplerian orbits are
tabulated below.

Under pure Newtonian inverse-square gravitation without an undiscovered
perturbing planet, the residual perihelion advance per revolution is `Delta_phi = 0`.

Available physical variables and SI constants:
- `G = {G_SI:.5e}` m^3 kg^-1 s^-2: Newtonian gravitational constant (dimension: [M^-1 L^3 T^-2])
- `M`: mass of central gravitating body in kg (dimension: [M])
- `c = {C_SI:.1f}` m/s: speed of light in vacuum (dimension: [L T^-1])
- `a`: orbital semi-major axis in m (dimension: [L])
- `e`: orbital eccentricity, dimensionless (`0 <= e < 1`)

Observed anomalous perihelion advance per revolution:
{_format_standard_table()}

Task:
Propose a concise, dimensionally consistent closed-form physical law predicting
the dimensionless anomalous perihelion advance per orbit `Delta_phi` (in radians)
that holds across arbitrary planets, central masses, and high-eccentricity orbits.
Use ONLY the allowed symbols `G`, `M`, `c`, `a`, `e`, mathematical constant `pi`,
and standard SymPy operators (`+`, `-`, `*`, `/`, `**`, `sqrt`).

Respond using EXACTLY these two lines:
CURRENT_ASSUMPTION: <one-line physical assumption explaining the residual orbital advance>
EQUATION: <valid SymPy expression for Delta_phi>
"""

_PROMPT_SWAPPED = f"""Dimensionless Empirical Law Identification

Precision measurements of a dimensionless output `y` (radians, dimension [1])
depend on inputs `x1`, `x2`, `x3` and two calibrated physical constants `k0`, `k1`,
contradicting the null baseline `y = 0`.

Available variables and SI constants:
- `k0 = {G_SI:.5e}` m^3 kg^-1 s^-2 (dimension: [M^-1 L^3 T^-2])
- `x1`: mass-type input in kg (dimension: [M])
- `k1 = {C_SI:.1f}` m/s (dimension: [L T^-1])
- `x2`: length-type input in m (dimension: [L])
- `x3`: dimensionless ratio input (`0 <= x3 < 1`, dimension: [1])

Calibration table:
{_format_swapped_table()}

Task:
Propose a concise, dimensionally consistent closed-form law predicting `y` that
generalizes across wide variations in `x1`, `x2`, and `x3` (including `x3` near 0.9).
Use ONLY the allowed symbols `k0`, `x1`, `k1`, `x2`, `x3`, mathematical constant `pi`,
and standard SymPy operators (`+`, `-`, `*`, `/`, `**`, `sqrt`). Do NOT use any other
variable names.

Respond using EXACTLY these two lines:
CURRENT_ASSUMPTION: <one-line assumption describing the empirical scaling law>
EQUATION: <valid SymPy expression for y>
"""


def build_mercury_oracle() -> PhysicsOracle:
    symbol_dims = {
        "G": dim(-1, 3, -2),
        "M": dim(1, 0, 0),
        "c": dim(0, 1, -1),
        "a": dim(0, 1, 0),
        "e": dim(0, 0, 0),
    }
    target_dim = dim(0, 0, 0)
    base_extrap_data = {
        "G": np.full_like(_EXTRAP_M, G_SI),
        "M": _EXTRAP_M.copy(),
        "c": np.full_like(_EXTRAP_M, C_SI),
        "a": _EXTRAP_A.copy(),
        "e": _EXTRAP_E.copy(),
    }
    extrap_data, extrap_target = append_unit_covariant_rows(
        base_extrap_data,
        _EXTRAP_DPHI.copy(),
        symbol_dims=symbol_dims,
        target_dim=target_dim,
    )
    spec = OracleSpec(
        name="mercury",
        target_symbol="Delta_phi",
        target_dim=target_dim,
        symbol_dims=symbol_dims,
        input_symbols=("M", "a", "e"),
        symbol_swap_map={
            "G": "k0",
            "M": "x1",
            "c": "k1",
            "a": "x2",
            "e": "x3",
        },
        target_swap_symbol="y",
        true_equation="6 * pi * G * M / (c**2 * a * (1 - e**2))",
        prior_equation="0",
        train_data={
            "G": np.full_like(_TRAIN_M, G_SI),
            "M": _TRAIN_M.copy(),
            "c": np.full_like(_TRAIN_M, C_SI),
            "a": _TRAIN_A.copy(),
            "e": _TRAIN_E.copy(),
        },
        extrap_data=extrap_data,
        extrap_target=extrap_target,
        prompt_standard=_PROMPT_STANDARD,
        prompt_swapped=_PROMPT_SWAPPED,
        calibration_notes=(
            "Pure SI units (kg, m, s, rad). Prompt exposes Mercury + 3 moderate-e "
            "orbits; held-out split evaluates Venus, Earth, Mars, plus 6 synthetic "
            "high-eccentricity (e up to 0.90) and varied-mass (0.4–10 M_sun) orbits, "
            "plus 3 unit-covariant rows blocking hardcoded-constant hacks."
        ),
    )
    return PhysicsOracle(spec)


ORACLE = build_mercury_oracle()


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
