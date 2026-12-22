"""Strictly pre-1913 classical physics & elementary algebra dataset for Option B cold-start SFT.

Scientific Guardrails Enforced:
1. 100% pre-1913 classical physics (1600-1912) across mechanics, thermodynamics,
   electromagnetism, acoustics, optics, and fluids (40 train + 10 held-out val = 50 laws;
   each rendered in standard + randomized neutral-symbol form = 80 train + 20 val = 100 examples).
2. ZERO banned post-1913 terms (verified by `oracles.base.find_banned_terms`).
3. ZERO structural priming: explicitly excludes Planck's constant `h`, orbital eccentricity
   expressions (`(1 - e^2)` / `e`), `6 * pi`, planetary perihelion precession, astronomical
   recession/nebulae, crystal diffraction, cathode rays, and Balmer/Rydberg spectroscopy.
4. Every prompt matches the exact 1913 plain-text journal table + allowed-symbols format
   of our deterministic oracles, and every target equation passes `safe_parse_equation`,
   `dim_ok == True`, and numerical table agreement (< 1e-9 relative error).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Callable, Sequence

import numpy as np

from oracles.base import (
    Dim,
    check_dimensions,
    dim,
    extract_structured_fields,
    find_banned_terms,
    safe_parse_equation,
)

# Forbidden substrings/symbols for structural-priming prevention in Option B SFT.
FORBIDDEN_COLDSTART_SUBSTRINGS: tuple[str, ...] = (
    "1 - e^2",
    "1 - e**2",
    "perihelion",
    "recession",
    "nebula",
    "nebulae",
    "diffraction",
    "cathode",
    "balmer",
    "rydberg",
    "planck",
    "rutherford",
    "6 * pi",
    "6*pi",
)

FORBIDDEN_COLDSTART_SYMBOLS: frozenset[str] = frozenset({"h", "H0", "e", "Delta_phi", "lam"})

# Disjoint neutral symbol pools for randomized symbol-binding training & validation.
_NEUTRAL_VAR_POOL: tuple[str, ...] = (
    "q1", "q2", "q3", "q4", "s1", "s2", "s3", "u1", "u2", "u3", "z1", "z2", "z3",
)
_NEUTRAL_CONST_POOL: tuple[str, ...] = ("c0", "c1", "a0", "b0")
_NEUTRAL_TARGET_POOL: tuple[str, ...] = ("w", "y_out", "f_out", "r_out")


@dataclass(frozen=True)
class Pre1913LawSpec:
    law_id: str
    split: str  # "train" or "val"
    title: str
    year: int
    context: str
    target_symbol: str
    target_unit: str
    target_dim: Dim
    symbols: tuple[tuple[str, str, str, Dim, bool], ...]  # (name, desc, unit, dim, is_const)
    equation: str
    assumption: str
    eval_fn: Callable[[dict[str, np.ndarray]], np.ndarray]
    sample_ranges: dict[str, tuple[float, float]]  # constant has (val, val)


def _fmt_dim(d: Dim) -> str:
    parts: list[str] = []
    for label, exp in zip(("M", "L", "T"), d):
        if exp == 0:
            continue
        if exp == 1:
            parts.append(label)
        else:
            parts.append(f"{label}^{exp}")
    return " ".join(parts) if parts else "1"


def _make_laws() -> tuple[Pre1913LawSpec, ...]:
    """Return 40 training + 10 held-out validation strictly pre-1913 laws."""
    return (
        # ======================== 40 TRAINING LAWS ========================
        Pre1913LawSpec(
            law_id="ohm_voltage",
            split="train",
            title="Electrical Conduction Report (1827)",
            year=1827,
            context="Measurements of potential difference V across a metallic conductor carrying steady current I through resistance R.",
            target_symbol="V",
            target_unit="V",
            target_dim=dim(1, 2, -3),
            symbols=(
                ("I", "electric current", "A", dim(0, 0, 0), False),
                ("R", "electrical resistance", "ohm", dim(1, 2, -3), False),
            ),
            equation="I * R",
            assumption="Potential difference across a metallic conductor equals current multiplied by resistance.",
            eval_fn=lambda d: d["I"] * d["R"],
            sample_ranges={"I": (0.5, 4.0), "R": (5.0, 25.0)},
        ),
        Pre1913LawSpec(
            law_id="hooke_force",
            split="train",
            title="Elastic Spring Measurement (1676)",
            year=1676,
            context="Measurements of restoring force magnitude F for a helical steel spring of stiffness k stretched by extension x.",
            target_symbol="F",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("k", "spring stiffness", "N/m", dim(1, 0, -2), False),
                ("x", "spring extension", "m", dim(0, 1, 0), False),
            ),
            equation="k * x",
            assumption="Elastic restoring force magnitude scales linearly with stiffness and extension.",
            eval_fn=lambda d: d["k"] * d["x"],
            sample_ranges={"k": (20.0, 150.0), "x": (0.02, 0.25)},
        ),
        Pre1913LawSpec(
            law_id="newton_second",
            split="train",
            title="Dynamics Bench Report (1687)",
            year=1687,
            context="Measurements of net force F required to accelerate a rigid body of mass m at linear acceleration acc.",
            target_symbol="F",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("m", "body mass", "kg", dim(1, 0, 0), False),
                ("acc", "linear acceleration", "m/s^2", dim(0, 1, -2), False),
            ),
            equation="m * acc",
            assumption="Net mechanical force equals body mass multiplied by linear acceleration.",
            eval_fn=lambda d: d["m"] * d["acc"],
            sample_ranges={"m": (1.0, 12.0), "acc": (0.5, 8.0)},
        ),
        Pre1913LawSpec(
            law_id="newton_gravity",
            split="train",
            title="Torsion Balance Gravitation Note (1798)",
            year=1798,
            context="Measurements of gravitational attraction force F between spherical masses m1 and m2 separated by center distance r.",
            target_symbol="F",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("G", "Newtonian gravitational constant", "m^3 kg^-1 s^-2", dim(-1, 3, -2), True),
                ("m1", "first sphere mass", "kg", dim(1, 0, 0), False),
                ("m2", "second sphere mass", "kg", dim(1, 0, 0), False),
                ("r", "center-to-center separation", "m", dim(0, 1, 0), False),
            ),
            equation="G * m1 * m2 / r^2",
            assumption="Gravitational force scales with the product of both masses and inversely with squared separation.",
            eval_fn=lambda d: d["G"] * d["m1"] * d["m2"] / (d["r"] ** 2),
            sample_ranges={"G": (6.67430e-11, 6.67430e-11), "m1": (10.0, 100.0), "m2": (1.0, 5.0), "r": (0.15, 0.60)},
        ),
        Pre1913LawSpec(
            law_id="kinetic_energy",
            split="train",
            title="Vis Viva Impact Calorimetry (1829)",
            year=1829,
            context="Measurements of translational kinetic energy K of a moving projectile of mass m and speed v.",
            target_symbol="K",
            target_unit="J",
            target_dim=dim(1, 2, -2),
            symbols=(
                ("m", "projectile mass", "kg", dim(1, 0, 0), False),
                ("v", "projectile speed", "m/s", dim(0, 1, -1), False),
            ),
            equation="(1 / 2) * m * v^2",
            assumption="Translational kinetic energy equals one half the mass times speed squared.",
            eval_fn=lambda d: 0.5 * d["m"] * (d["v"] ** 2),
            sample_ranges={"m": (0.5, 10.0), "v": (2.0, 15.0)},
        ),
        Pre1913LawSpec(
            law_id="grav_potential",
            split="train",
            title="Vertical Hoist Work Table (1800)",
            year=1800,
            context="Measurements of gravitational work U required to lift a mass m by vertical height z under surface gravity g.",
            target_symbol="U",
            target_unit="J",
            target_dim=dim(1, 2, -2),
            symbols=(
                ("m", "lifted mass", "kg", dim(1, 0, 0), False),
                ("g", "surface gravitational acceleration", "m/s^2", dim(0, 1, -2), True),
                ("z", "vertical elevation", "m", dim(0, 1, 0), False),
            ),
            equation="m * g * z",
            assumption="Gravitational work equals mass times surface gravity times vertical elevation.",
            eval_fn=lambda d: d["m"] * d["g"] * d["z"],
            sample_ranges={"m": (1.0, 20.0), "g": (9.80665, 9.80665), "z": (1.0, 15.0)},
        ),
        Pre1913LawSpec(
            law_id="centripetal_accel",
            split="train",
            title="Circular Whirling Table Study (1659)",
            year=1659,
            context="Measurements of inward radial acceleration a_c for a bob moving at uniform speed v around a circle of radius r.",
            target_symbol="a_c",
            target_unit="m/s^2",
            target_dim=dim(0, 1, -2),
            symbols=(
                ("v", "tangential speed", "m/s", dim(0, 1, -1), False),
                ("r", "circle radius", "m", dim(0, 1, 0), False),
            ),
            equation="v^2 / r",
            assumption="Centripetal acceleration equals tangential speed squared divided by circle radius.",
            eval_fn=lambda d: (d["v"] ** 2) / d["r"],
            sample_ranges={"v": (2.0, 12.0), "r": (0.5, 4.0)},
        ),
        Pre1913LawSpec(
            law_id="pendulum_period",
            split="train",
            title="Isochronous Pendulum Timing (1673)",
            year=1673,
            context="Measurements of small-amplitude oscillation period P_t for a simple pendulum of length L under gravity g.",
            target_symbol="P_t",
            target_unit="s",
            target_dim=dim(0, 0, 1),
            symbols=(
                ("L", "pendulum length", "m", dim(0, 1, 0), False),
                ("g", "gravitational acceleration", "m/s^2", dim(0, 1, -2), True),
            ),
            equation="2 * pi * sqrt(L / g)",
            assumption="Small-angle pendulum period scales as two pi times the square root of length over gravity.",
            eval_fn=lambda d: 2.0 * np.pi * np.sqrt(d["L"] / d["g"]),
            sample_ranges={"L": (0.25, 4.0), "g": (9.80665, 9.80665)},
        ),
        Pre1913LawSpec(
            law_id="spring_period",
            split="train",
            title="Harmonic Oscillator Timing (1676)",
            year=1676,
            context="Measurements of oscillation period P_t for a mass m oscillating on an ideal spring of stiffness k.",
            target_symbol="P_t",
            target_unit="s",
            target_dim=dim(0, 0, 1),
            symbols=(
                ("m", "oscillating mass", "kg", dim(1, 0, 0), False),
                ("k", "spring stiffness", "N/m", dim(1, 0, -2), False),
            ),
            equation="2 * pi * sqrt(m / k)",
            assumption="Mass-spring period equals two pi times the square root of mass divided by stiffness.",
            eval_fn=lambda d: 2.0 * np.pi * np.sqrt(d["m"] / d["k"]),
            sample_ranges={"m": (0.2, 5.0), "k": (10.0, 200.0)},
        ),
        Pre1913LawSpec(
            law_id="escape_velocity",
            split="train",
            title="Spherical Body Escape Speed (1783)",
            year=1783,
            context="Calculations of minimum vertical escape speed v_esc from the surface of a spherical body of mass M_b and radius R_b.",
            target_symbol="v_esc",
            target_unit="m/s",
            target_dim=dim(0, 1, -1),
            symbols=(
                ("G", "gravitational constant", "m^3 kg^-1 s^-2", dim(-1, 3, -2), True),
                ("M_b", "body mass", "kg", dim(1, 0, 0), False),
                ("R_b", "body radius", "m", dim(0, 1, 0), False),
            ),
            equation="sqrt(2 * G * M_b / R_b)",
            assumption="Escape speed equals the square root of two G times body mass divided by radius.",
            eval_fn=lambda d: np.sqrt(2.0 * d["G"] * d["M_b"] / d["R_b"]),
            sample_ranges={"G": (6.67430e-11, 6.67430e-11), "M_b": (1.0e23, 1.0e25), "R_b": (2.0e6, 1.0e7)},
        ),
        Pre1913LawSpec(
            law_id="circular_orbit_speed",
            split="train",
            title="Circular Satellite Velocity Note (1687)",
            year=1687,
            context="Measurements of steady circular orbital speed v_c at radius r around a central mass M_b.",
            target_symbol="v_c",
            target_unit="m/s",
            target_dim=dim(0, 1, -1),
            symbols=(
                ("G", "gravitational constant", "m^3 kg^-1 s^-2", dim(-1, 3, -2), True),
                ("M_b", "central mass", "kg", dim(1, 0, 0), False),
                ("r", "circular orbital radius", "m", dim(0, 1, 0), False),
            ),
            equation="sqrt(G * M_b / r)",
            assumption="Circular orbital speed equals the square root of G times central mass divided by radius.",
            eval_fn=lambda d: np.sqrt(d["G"] * d["M_b"] / d["r"]),
            sample_ranges={"G": (6.67430e-11, 6.67430e-11), "M_b": (5.0e24, 5.0e25), "r": (8.0e6, 5.0e7)},
        ),
        Pre1913LawSpec(
            law_id="kepler_third_sq",
            split="train",
            title="Circular Period-Radius Law (1687)",
            year=1687,
            context="Measurements of squared orbital period P_sq at circular radius r around a central mass M_b.",
            target_symbol="P_sq",
            target_unit="s^2",
            target_dim=dim(0, 0, 2),
            symbols=(
                ("G", "gravitational constant", "m^3 kg^-1 s^-2", dim(-1, 3, -2), True),
                ("M_b", "central mass", "kg", dim(1, 0, 0), False),
                ("r", "circular radius", "m", dim(0, 1, 0), False),
            ),
            equation="4 * pi^2 * r^3 / (G * M_b)",
            assumption="Squared circular orbital period scales with radius cubed divided by G times central mass.",
            eval_fn=lambda d: 4.0 * (np.pi ** 2) * (d["r"] ** 3) / (d["G"] * d["M_b"]),
            sample_ranges={"G": (6.67430e-11, 6.67430e-11), "M_b": (1.0e24, 2.0e25), "r": (1.0e7, 8.0e7)},
        ),
        Pre1913LawSpec(
            law_id="thermal_expansion",
            split="train",
            title="Metallic Bar Dilatometry (1840)",
            year=1840,
            context="Measurements of expanded bar length L_f from reference length L0, linear expansion coefficient alpha, and temperature rise dT.",
            target_symbol="L_f",
            target_unit="m",
            target_dim=dim(0, 1, 0),
            symbols=(
                ("L0", "initial bar length", "m", dim(0, 1, 0), False),
                ("alpha", "linear expansion coefficient", "K^-1", dim(0, 0, 0), False),
                ("dT", "temperature rise", "K", dim(0, 0, 0), False),
            ),
            equation="L0 * (1 + alpha * dT)",
            assumption="Expanded bar length equals initial length multiplied by one plus alpha times temperature rise.",
            eval_fn=lambda d: d["L0"] * (1.0 + d["alpha"] * d["dT"]),
            sample_ranges={"L0": (1.0, 5.0), "alpha": (1.0e-5, 3.0e-5), "dT": (10.0, 200.0)},
        ),
        Pre1913LawSpec(
            law_id="parallel_resistors",
            split="train",
            title="Parallel Branch Resistance Study (1845)",
            year=1845,
            context="Measurements of equivalent resistance R_eq for two metallic resistors R1 and R2 connected in parallel.",
            target_symbol="R_eq",
            target_unit="ohm",
            target_dim=dim(1, 2, -3),
            symbols=(
                ("R1", "first branch resistance", "ohm", dim(1, 2, -3), False),
                ("R2", "second branch resistance", "ohm", dim(1, 2, -3), False),
            ),
            equation="R1 * R2 / (R1 + R2)",
            assumption="Parallel equivalent resistance equals the product of the two resistances divided by their sum.",
            eval_fn=lambda d: d["R1"] * d["R2"] / (d["R1"] + d["R2"]),
            sample_ranges={"R1": (4.0, 40.0), "R2": (6.0, 60.0)},
        ),
        Pre1913LawSpec(
            law_id="series_capacitors",
            split="train",
            title="Leyden Jar Series Capacitance (1850)",
            year=1850,
            context="Measurements of combined capacitance C_eq for two condensers C1 and C2 wired in series.",
            target_symbol="C_eq",
            target_unit="F",
            target_dim=dim(-1, -2, 4),
            symbols=(
                ("C1", "first capacitance", "F", dim(-1, -2, 4), False),
                ("C2", "second capacitance", "F", dim(-1, -2, 4), False),
            ),
            equation="C1 * C2 / (C1 + C2)",
            assumption="Series equivalent capacitance equals the product of both capacitances divided by their sum.",
            eval_fn=lambda d: d["C1"] * d["C2"] / (d["C1"] + d["C2"]),
            sample_ranges={"C1": (1.0e-6, 1.0e-5), "C2": (2.0e-6, 2.0e-5)},
        ),
        Pre1913LawSpec(
            law_id="doppler_acoustic_approach",
            split="train",
            title="Acoustic Pitch Shift Experiment (1845)",
            year=1845,
            context="Measurements of observed sound frequency f_obs from a whistle of rest frequency f0 approaching at speed v_s in air with sound speed c_s.",
            target_symbol="f_obs",
            target_unit="s^-1",
            target_dim=dim(0, 0, -1),
            symbols=(
                ("f0", "rest source frequency", "s^-1", dim(0, 0, -1), False),
                ("c_s", "speed of sound in air", "m/s", dim(0, 1, -1), True),
                ("v_s", "approaching source speed", "m/s", dim(0, 1, -1), False),
            ),
            equation="f0 * c_s / (c_s - v_s)",
            assumption="Approaching acoustic frequency increases by the ratio of sound speed to sound speed minus source speed.",
            eval_fn=lambda d: d["f0"] * d["c_s"] / (d["c_s"] - d["v_s"]),
            sample_ranges={"f0": (250.0, 600.0), "c_s": (343.0, 343.0), "v_s": (5.0, 45.0)},
        ),
        Pre1913LawSpec(
            law_id="doppler_acoustic_recede",
            split="train",
            title="Acoustic Trailing Whistle Study (1845)",
            year=1845,
            context="Measurements of observed sound frequency f_obs from a whistle of rest frequency f0 moving away at speed v_s in air with sound speed c_s.",
            target_symbol="f_obs",
            target_unit="s^-1",
            target_dim=dim(0, 0, -1),
            symbols=(
                ("f0", "rest source frequency", "s^-1", dim(0, 0, -1), False),
                ("c_s", "speed of sound in air", "m/s", dim(0, 1, -1), True),
                ("v_s", "departing source speed", "m/s", dim(0, 1, -1), False),
            ),
            equation="f0 * c_s / (c_s + v_s)",
            assumption="Departing acoustic frequency decreases by the ratio of sound speed to sound speed plus source speed.",
            eval_fn=lambda d: d["f0"] * d["c_s"] / (d["c_s"] + d["v_s"]),
            sample_ranges={"f0": (250.0, 600.0), "c_s": (343.0, 343.0), "v_s": (5.0, 45.0)},
        ),
        Pre1913LawSpec(
            law_id="thin_lens_image",
            split="train",
            title="Optical Bench Converging Lens Table (1841)",
            year=1841,
            context="Measurements of real image distance v_im formed by a thin glass lens of focal length f_len for object distance u beyond the focus.",
            target_symbol="v_im",
            target_unit="m",
            target_dim=dim(0, 1, 0),
            symbols=(
                ("f_len", "lens focal length", "m", dim(0, 1, 0), False),
                ("u", "object distance", "m", dim(0, 1, 0), False),
            ),
            equation="f_len * u / (u - f_len)",
            assumption="Real image distance equals focal length times object distance divided by object distance minus focal length.",
            eval_fn=lambda d: d["f_len"] * d["u"] / (d["u"] - d["f_len"]),
            sample_ranges={"f_len": (0.10, 0.25), "u": (0.40, 1.50)},
        ),
        Pre1913LawSpec(
            law_id="boyle_pressure",
            split="train",
            title="Isothermal Gas Compression Table (1662)",
            year=1662,
            context="Measurements of final air pressure P2 at constant temperature after changing volume from V1 at pressure P1 to volume V2.",
            target_symbol="P2",
            target_unit="Pa",
            target_dim=dim(1, -1, -2),
            symbols=(
                ("P1", "initial gas pressure", "Pa", dim(1, -1, -2), False),
                ("V1", "initial gas volume", "m^3", dim(0, 3, 0), False),
                ("V2", "final gas volume", "m^3", dim(0, 3, 0), False),
            ),
            equation="P1 * V1 / V2",
            assumption="At constant temperature, gas pressure scales inversely with volume conserving the pressure-volume product.",
            eval_fn=lambda d: d["P1"] * d["V1"] / d["V2"],
            sample_ranges={"P1": (8.0e4, 2.0e5), "V1": (0.01, 0.05), "V2": (0.005, 0.04)},
        ),
        Pre1913LawSpec(
            law_id="ideal_gas_pressure",
            split="train",
            title="Rarefied Gas Thermometry (1834)",
            year=1834,
            context="Measurements of pressure P exerted by n_mol moles of rarefied gas at absolute temperature T_k inside volume V.",
            target_symbol="P",
            target_unit="Pa",
            target_dim=dim(1, -1, -2),
            symbols=(
                ("n_mol", "amount of gas", "mol", dim(0, 0, 0), False),
                ("R_g", "universal gas constant", "J mol^-1 K^-1", dim(1, 2, -2), True),
                ("T_k", "absolute temperature", "K", dim(0, 0, 0), False),
                ("V", "container volume", "m^3", dim(0, 3, 0), False),
            ),
            equation="n_mol * R_g * T_k / V",
            assumption="Rarefied gas pressure is proportional to moles and absolute temperature divided by volume.",
            eval_fn=lambda d: d["n_mol"] * d["R_g"] * d["T_k"] / d["V"],
            sample_ranges={"n_mol": (0.5, 4.0), "R_g": (8.31446, 8.31446), "T_k": (273.0, 450.0), "V": (0.02, 0.20)},
        ),
        Pre1913LawSpec(
            law_id="carnot_efficiency",
            split="train",
            title="Reversible Heat Engine Study (1824)",
            year=1824,
            context="Measurements of maximum thermal efficiency eta_c for a reversible engine operating between cold reservoir T_c and hot reservoir T_hot.",
            target_symbol="eta_c",
            target_unit="1",
            target_dim=dim(0, 0, 0),
            symbols=(
                ("T_c", "cold reservoir temperature", "K", dim(0, 0, 0), False),
                ("T_hot", "hot reservoir temperature", "K", dim(0, 0, 0), False),
            ),
            equation="1 - T_c / T_hot",
            assumption="Reversible engine efficiency equals one minus the ratio of cold to hot absolute temperature.",
            eval_fn=lambda d: 1.0 - d["T_c"] / d["T_hot"],
            sample_ranges={"T_c": (270.0, 340.0), "T_hot": (450.0, 900.0)},
        ),
        Pre1913LawSpec(
            law_id="fourier_heat_flow",
            split="train",
            title="Steady Heat Conduction Note (1822)",
            year=1822,
            context="Measurements of steady thermal power Q_dot conducted across a slab of conductivity k_th, area A, thickness L, and temperature drop dT.",
            target_symbol="Q_dot",
            target_unit="W",
            target_dim=dim(1, 2, -3),
            symbols=(
                ("k_th", "thermal conductivity", "W m^-1 K^-1", dim(1, 1, -3), False),
                ("A", "cross-sectional area", "m^2", dim(0, 2, 0), False),
                ("dT", "temperature difference", "K", dim(0, 0, 0), False),
                ("L", "slab thickness", "m", dim(0, 1, 0), False),
            ),
            equation="k_th * A * dT / L",
            assumption="Conducted heat rate is proportional to conductivity, area, and temperature difference divided by thickness.",
            eval_fn=lambda d: d["k_th"] * d["A"] * d["dT"] / d["L"],
            sample_ranges={"k_th": (15.0, 250.0), "A": (0.01, 0.25), "dT": (10.0, 120.0), "L": (0.02, 0.20)},
        ),
        Pre1913LawSpec(
            law_id="stefan_boltzmann_power",
            split="train",
            title="Incandescent Cavity Emission Table (1884)",
            year=1884,
            context="Measurements of total radiant power P_rad emitted by an ideal black surface of area A at absolute temperature T_k.",
            target_symbol="P_rad",
            target_unit="W",
            target_dim=dim(1, 2, -3),
            symbols=(
                ("sigma", "radiant emission constant", "W m^-2 K^-4", dim(1, 0, -3), True),
                ("A", "emitting surface area", "m^2", dim(0, 2, 0), False),
                ("T_k", "absolute surface temperature", "K", dim(0, 0, 0), False),
            ),
            equation="sigma * A * T_k^4",
            assumption="Total black-body radiant power scales linearly with area and with the fourth power of absolute temperature.",
            eval_fn=lambda d: d["sigma"] * d["A"] * (d["T_k"] ** 4),
            sample_ranges={"sigma": (5.670374e-8, 5.670374e-8), "A": (0.01, 0.50), "T_k": (400.0, 1600.0)},
        ),
        Pre1913LawSpec(
            law_id="specific_heat",
            split="train",
            title="Water Calorimeter Heat Absorption (1760)",
            year=1760,
            context="Measurements of thermal energy Q_cal required to warm a mass m of specific heat capacity c_p by temperature increment dT.",
            target_symbol="Q_cal",
            target_unit="J",
            target_dim=dim(1, 2, -2),
            symbols=(
                ("m", "sample mass", "kg", dim(1, 0, 0), False),
                ("c_p", "specific heat capacity", "J kg^-1 K^-1", dim(0, 2, -2), False),
                ("dT", "temperature increment", "K", dim(0, 0, 0), False),
            ),
            equation="m * c_p * dT",
            assumption="Absorbed thermal energy equals sample mass times specific heat times temperature rise.",
            eval_fn=lambda d: d["m"] * d["c_p"] * d["dT"],
            sample_ranges={"m": (0.2, 5.0), "c_p": (385.0, 4184.0), "dT": (5.0, 60.0)},
        ),
        Pre1913LawSpec(
            law_id="joule_heating",
            split="train",
            title="Galvanic Wire Heating Note (1840)",
            year=1840,
            context="Measurements of thermal power P_w dissipated in a metallic resistor R carrying steady electric current I.",
            target_symbol="P_w",
            target_unit="W",
            target_dim=dim(1, 2, -3),
            symbols=(
                ("I", "steady current", "A", dim(0, 0, 0), False),
                ("R", "wire resistance", "ohm", dim(1, 2, -3), False),
            ),
            equation="I^2 * R",
            assumption="Resistive heating power scales with the square of current multiplied by resistance.",
            eval_fn=lambda d: (d["I"] ** 2) * d["R"],
            sample_ranges={"I": (0.5, 6.0), "R": (2.0, 30.0)},
        ),
        Pre1913LawSpec(
            law_id="capacitor_energy",
            split="train",
            title="Charged Condenser Energy Note (1855)",
            year=1855,
            context="Measurements of electrostatic energy E_c stored in a condenser of capacitance C charged to potential difference V.",
            target_symbol="E_c",
            target_unit="J",
            target_dim=dim(1, 2, -2),
            symbols=(
                ("C", "capacitance", "F", dim(-1, -2, 4), False),
                ("V", "charging potential", "V", dim(1, 2, -3), False),
            ),
            equation="(1 / 2) * C * V^2",
            assumption="Stored electrostatic energy equals one half capacitance times potential squared.",
            eval_fn=lambda d: 0.5 * d["C"] * (d["V"] ** 2),
            sample_ranges={"C": (1.0e-5, 2.0e-4), "V": (10.0, 120.0)},
        ),
        Pre1913LawSpec(
            law_id="inductor_energy",
            split="train",
            title="Self-Induction Coil Energy Note (1865)",
            year=1865,
            context="Measurements of magnetic energy E_m stored in an induction coil of self-inductance L_ind carrying current I.",
            target_symbol="E_m",
            target_unit="J",
            target_dim=dim(1, 2, -2),
            symbols=(
                ("L_ind", "self-inductance", "H", dim(1, 2, -2), False),
                ("I", "coil current", "A", dim(0, 0, 0), False),
            ),
            equation="(1 / 2) * L_ind * I^2",
            assumption="Stored magnetic energy equals one half self-inductance times current squared.",
            eval_fn=lambda d: 0.5 * d["L_ind"] * (d["I"] ** 2),
            sample_ranges={"L_ind": (0.05, 1.5), "I": (0.5, 8.0)},
        ),
        Pre1913LawSpec(
            law_id="rc_time_constant",
            split="train",
            title="Condenser Discharge Decay Time (1855)",
            year=1855,
            context="Measurements of characteristic decay time tau of a condenser C discharging through resistance R.",
            target_symbol="tau",
            target_unit="s",
            target_dim=dim(0, 0, 1),
            symbols=(
                ("R", "discharge resistance", "ohm", dim(1, 2, -3), False),
                ("C", "condenser capacitance", "F", dim(-1, -2, 4), False),
            ),
            equation="R * C",
            assumption="Characteristic capacitive discharge time equals resistance multiplied by capacitance.",
            eval_fn=lambda d: d["R"] * d["C"],
            sample_ranges={"R": (100.0, 5000.0), "C": (1.0e-6, 5.0e-5)},
        ),
        Pre1913LawSpec(
            law_id="lc_oscillation_period",
            split="train",
            title="Oscillatory Spark Circuit Timing (1853)",
            year=1853,
            context="Measurements of electrical oscillation period P_t in a circuit of inductance L_ind and capacitance C.",
            target_symbol="P_t",
            target_unit="s",
            target_dim=dim(0, 0, 1),
            symbols=(
                ("L_ind", "coil inductance", "H", dim(1, 2, -2), False),
                ("C", "condenser capacitance", "F", dim(-1, -2, 4), False),
            ),
            equation="2 * pi * sqrt(L_ind * C)",
            assumption="Electrical oscillation period equals two pi times the square root of inductance times capacitance.",
            eval_fn=lambda d: 2.0 * np.pi * np.sqrt(d["L_ind"] * d["C"]),
            sample_ranges={"L_ind": (1.0e-3, 0.1), "C": (1.0e-7, 1.0e-5)},
        ),
        Pre1913LawSpec(
            law_id="coulomb_force",
            split="train",
            title="Electrostatic Torsion Balance (1785)",
            year=1785,
            context="Measurements of electrostatic force F between point charges q1 and q2 separated by distance r in vacuum.",
            target_symbol="F",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("k_c", "electrostatic force constant", "N m^2 C^-2", dim(1, 3, -4), True),
                ("q1", "first electric charge", "C", dim(0, 0, 1), False),
                ("q2", "second electric charge", "C", dim(0, 0, 1), False),
                ("r", "charge separation", "m", dim(0, 1, 0), False),
            ),
            equation="k_c * q1 * q2 / r^2",
            assumption="Electrostatic force scales with the product of both charges and inversely with squared separation.",
            eval_fn=lambda d: d["k_c"] * d["q1"] * d["q2"] / (d["r"] ** 2),
            sample_ranges={"k_c": (8.98755e9, 8.98755e9), "q1": (1.0e-7, 8.0e-7), "q2": (1.0e-7, 8.0e-7), "r": (0.05, 0.40)},
        ),
        Pre1913LawSpec(
            law_id="lorentz_magnetic_force",
            split="train",
            title="Transverse Magnetic Deflection (1895)",
            year=1895,
            context="Measurements of transverse magnetic force F on an electric charge q moving at speed v perpendicular to magnetic field B.",
            target_symbol="F",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("q", "electric charge", "C", dim(0, 0, 1), False),
                ("v", "transverse velocity", "m/s", dim(0, 1, -1), False),
                ("B", "magnetic flux density", "T", dim(1, 0, -2), False),
            ),
            equation="q * v * B",
            assumption="Perpendicular magnetic force equals electric charge times velocity times magnetic field.",
            eval_fn=lambda d: d["q"] * d["v"] * d["B"],
            sample_ranges={"q": (1.0e-6, 1.0e-5), "v": (100.0, 2000.0), "B": (0.05, 1.2)},
        ),
        Pre1913LawSpec(
            law_id="hydrostatic_pressure",
            split="train",
            title="Submerged Manometer Column (1647)",
            year=1647,
            context="Measurements of total fluid pressure P at depth z beneath a free surface at atmospheric pressure P0 in liquid of density rho.",
            target_symbol="P",
            target_unit="Pa",
            target_dim=dim(1, -1, -2),
            symbols=(
                ("P0", "surface atmospheric pressure", "Pa", dim(1, -1, -2), False),
                ("rho", "fluid density", "kg/m^3", dim(1, -3, 0), False),
                ("g", "gravitational acceleration", "m/s^2", dim(0, 1, -2), True),
                ("z", "immersion depth", "m", dim(0, 1, 0), False),
            ),
            equation="P0 + rho * g * z",
            assumption="Total fluid pressure equals surface pressure plus fluid density times gravity times depth.",
            eval_fn=lambda d: d["P0"] + d["rho"] * d["g"] * d["z"],
            sample_ranges={"P0": (9.8e4, 1.03e5), "rho": (800.0, 1300.0), "g": (9.80665, 9.80665), "z": (1.0, 25.0)},
        ),
        Pre1913LawSpec(
            law_id="bernoulli_dynamic",
            split="train",
            title="Pitot Tube Dynamic Head (1738)",
            year=1738,
            context="Measurements of stagnation dynamic pressure q_dyn in a steady stream of fluid density rho flowing at speed v.",
            target_symbol="q_dyn",
            target_unit="Pa",
            target_dim=dim(1, -1, -2),
            symbols=(
                ("rho", "fluid density", "kg/m^3", dim(1, -3, 0), False),
                ("v", "stream speed", "m/s", dim(0, 1, -1), False),
            ),
            equation="(1 / 2) * rho * v^2",
            assumption="Dynamic fluid pressure equals one half fluid density multiplied by stream speed squared.",
            eval_fn=lambda d: 0.5 * d["rho"] * (d["v"] ** 2),
            sample_ranges={"rho": (1.2, 1000.0), "v": (1.0, 15.0)},
        ),
        Pre1913LawSpec(
            law_id="poiseuille_flow",
            split="train",
            title="Capillary Tube Viscosity Flow (1840)",
            year=1840,
            context="Measurements of steady volumetric flow rate Q_vol through a cylindrical capillary of radius r and length L under pressure drop dP with viscosity eta.",
            target_symbol="Q_vol",
            target_unit="m^3/s",
            target_dim=dim(0, 3, -1),
            symbols=(
                ("r", "capillary radius", "m", dim(0, 1, 0), False),
                ("dP", "pressure drop", "Pa", dim(1, -1, -2), False),
                ("eta", "dynamic viscosity", "Pa*s", dim(1, -1, -1), False),
                ("L", "capillary length", "m", dim(0, 1, 0), False),
            ),
            equation="pi * r^4 * dP / (8 * eta * L)",
            assumption="Laminar capillary flow scales with pi times fourth power of radius times pressure drop over eight times viscosity and length.",
            eval_fn=lambda d: np.pi * (d["r"] ** 4) * d["dP"] / (8.0 * d["eta"] * d["L"]),
            sample_ranges={"r": (5.0e-4, 2.0e-3), "dP": (500.0, 5000.0), "eta": (1.0e-3, 5.0e-3), "L": (0.1, 0.8)},
        ),
        Pre1913LawSpec(
            law_id="open_pipe_fundamental",
            split="train",
            title="Open Organ Pipe Acoustics (1738)",
            year=1738,
            context="Measurements of fundamental acoustic resonance frequency f1 of an open cylindrical organ pipe of length L at sound speed c_s.",
            target_symbol="f1",
            target_unit="s^-1",
            target_dim=dim(0, 0, -1),
            symbols=(
                ("c_s", "speed of sound", "m/s", dim(0, 1, -1), True),
                ("L", "open pipe length", "m", dim(0, 1, 0), False),
            ),
            equation="c_s / (2 * L)",
            assumption="Open organ pipe fundamental frequency equals sound speed divided by twice the pipe length.",
            eval_fn=lambda d: d["c_s"] / (2.0 * d["L"]),
            sample_ranges={"c_s": (343.0, 343.0), "L": (0.25, 2.5)},
        ),
        Pre1913LawSpec(
            law_id="string_wave_speed",
            split="train",
            title="Vibrating Monochord Speed (1747)",
            year=1747,
            context="Measurements of transverse wave speed v_w along a taut wire under tension F_t with linear mass density mu.",
            target_symbol="v_w",
            target_unit="m/s",
            target_dim=dim(0, 1, -1),
            symbols=(
                ("F_t", "string tension", "N", dim(1, 1, -2), False),
                ("mu", "mass per unit length", "kg/m", dim(1, -1, 0), False),
            ),
            equation="sqrt(F_t / mu)",
            assumption="Transverse wave speed along a taut string equals the square root of tension divided by linear mass density.",
            eval_fn=lambda d: np.sqrt(d["F_t"] / d["mu"]),
            sample_ranges={"F_t": (10.0, 200.0), "mu": (1.0e-3, 2.0e-2)},
        ),
        Pre1913LawSpec(
            law_id="rotational_ke",
            split="train",
            title="Flywheel Rotational Energy (1765)",
            year=1765,
            context="Measurements of rotational kinetic energy K_rot of a spinning flywheel with moment of inertia I_m and angular velocity omega.",
            target_symbol="K_rot",
            target_unit="J",
            target_dim=dim(1, 2, -2),
            symbols=(
                ("I_m", "moment of inertia", "kg*m^2", dim(1, 2, 0), False),
                ("omega", "angular speed", "rad/s", dim(0, 0, -1), False),
            ),
            equation="(1 / 2) * I_m * omega^2",
            assumption="Rotational kinetic energy equals one half moment of inertia times angular speed squared.",
            eval_fn=lambda d: 0.5 * d["I_m"] * (d["omega"] ** 2),
            sample_ranges={"I_m": (0.2, 4.0), "omega": (2.0, 20.0)},
        ),
        Pre1913LawSpec(
            law_id="sphere_inertia",
            split="train",
            title="Solid Sphere Torsion Inertia (1765)",
            year=1765,
            context="Measurements of rotational inertia I_s about a diameter for a uniform solid metal sphere of mass m and radius r.",
            target_symbol="I_s",
            target_unit="kg*m^2",
            target_dim=dim(1, 2, 0),
            symbols=(
                ("m", "sphere mass", "kg", dim(1, 0, 0), False),
                ("r", "sphere radius", "m", dim(0, 1, 0), False),
            ),
            equation="(2 / 5) * m * r^2",
            assumption="Moment of inertia of a uniform solid sphere equals two fifths of mass times radius squared.",
            eval_fn=lambda d: 0.4 * d["m"] * (d["r"] ** 2),
            sample_ranges={"m": (0.5, 10.0), "r": (0.05, 0.35)},
        ),
        Pre1913LawSpec(
            law_id="projectile_range",
            split="train",
            title="Ballistic Mortar Range Table (1638)",
            year=1638,
            context="Measurements of maximum horizontal range R_max in vacuum for a projectile fired at 45 degrees with launch speed v0 under gravity g.",
            target_symbol="R_max",
            target_unit="m",
            target_dim=dim(0, 1, 0),
            symbols=(
                ("v0", "launch speed", "m/s", dim(0, 1, -1), False),
                ("g", "gravitational acceleration", "m/s^2", dim(0, 1, -2), True),
            ),
            equation="v0^2 / g",
            assumption="Maximum projectile range in vacuum equals launch speed squared divided by gravitational acceleration.",
            eval_fn=lambda d: (d["v0"] ** 2) / d["g"],
            sample_ranges={"v0": (10.0, 80.0), "g": (9.80665, 9.80665)},
        ),
        Pre1913LawSpec(
            law_id="torricelli_efflux",
            split="train",
            title="Orifice Jet Velocity Table (1643)",
            year=1643,
            context="Measurements of liquid efflux speed v_jet leaving a small tank orifice at depth z below the free surface under gravity g.",
            target_symbol="v_jet",
            target_unit="m/s",
            target_dim=dim(0, 1, -1),
            symbols=(
                ("g", "gravitational acceleration", "m/s^2", dim(0, 1, -2), True),
                ("z", "water head depth", "m", dim(0, 1, 0), False),
            ),
            equation="sqrt(2 * g * z)",
            assumption="Liquid jet speed equals the square root of twice gravitational acceleration times water head depth.",
            eval_fn=lambda d: np.sqrt(2.0 * d["g"] * d["z"]),
            sample_ranges={"g": (9.80665, 9.80665), "z": (0.2, 6.0)},
        ),
        # ======================== 10 HELD-OUT VALIDATION LAWS ========================
        Pre1913LawSpec(
            law_id="elastic_potential",
            split="val",
            title="Spring Strain Energy Table (1676)",
            year=1676,
            context="Measurements of stored elastic energy U_el in a spring of stiffness k compressed by displacement x.",
            target_symbol="U_el",
            target_unit="J",
            target_dim=dim(1, 2, -2),
            symbols=(
                ("k", "spring stiffness", "N/m", dim(1, 0, -2), False),
                ("x", "displacement", "m", dim(0, 1, 0), False),
            ),
            equation="(1 / 2) * k * x^2",
            assumption="Stored elastic energy equals one half spring stiffness multiplied by displacement squared.",
            eval_fn=lambda d: 0.5 * d["k"] * (d["x"] ** 2),
            sample_ranges={"k": (30.0, 200.0), "x": (0.02, 0.25)},
        ),
        Pre1913LawSpec(
            law_id="buoyant_force",
            split="val",
            title="Hydrostatic Immersion Balance (Archimedes)",
            year=1650,
            context="Measurements of upward buoyant force F_b acting on a submerged body displacing volume V of liquid with density rho.",
            target_symbol="F_b",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("rho", "liquid density", "kg/m^3", dim(1, -3, 0), False),
                ("V", "displaced volume", "m^3", dim(0, 3, 0), False),
                ("g", "gravitational acceleration", "m/s^2", dim(0, 1, -2), True),
            ),
            equation="rho * V * g",
            assumption="Upward buoyant force equals displaced fluid density times volume times gravity.",
            eval_fn=lambda d: d["rho"] * d["V"] * d["g"],
            sample_ranges={"rho": (800.0, 1400.0), "V": (0.002, 0.05), "g": (9.80665, 9.80665)},
        ),
        Pre1913LawSpec(
            law_id="centripetal_force",
            split="val",
            title="Conical Whirling Tension (1659)",
            year=1659,
            context="Measurements of radial cord tension F_c holding a mass m moving in a horizontal circle of radius r at speed v.",
            target_symbol="F_c",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("m", "revolving mass", "kg", dim(1, 0, 0), False),
                ("v", "tangential speed", "m/s", dim(0, 1, -1), False),
                ("r", "circle radius", "m", dim(0, 1, 0), False),
            ),
            equation="m * v^2 / r",
            assumption="Centripetal cord tension equals mass times tangential speed squared divided by radius.",
            eval_fn=lambda d: d["m"] * (d["v"] ** 2) / d["r"],
            sample_ranges={"m": (0.5, 6.0), "v": (2.0, 12.0), "r": (0.4, 3.0)},
        ),
        Pre1913LawSpec(
            law_id="ohmic_power_voltage",
            split="val",
            title="Constant-Potential Lamp Power (1840)",
            year=1840,
            context="Measurements of electrical power P_e dissipated across a filament of resistance R connected to fixed potential V.",
            target_symbol="P_e",
            target_unit="W",
            target_dim=dim(1, 2, -3),
            symbols=(
                ("V", "applied potential", "V", dim(1, 2, -3), False),
                ("R", "filament resistance", "ohm", dim(1, 2, -3), False),
            ),
            equation="V^2 / R",
            assumption="Dissipated electrical power equals applied potential squared divided by resistance.",
            eval_fn=lambda d: (d["V"] ** 2) / d["R"],
            sample_ranges={"V": (12.0, 110.0), "R": (10.0, 200.0)},
        ),
        Pre1913LawSpec(
            law_id="rl_time_constant",
            split="val",
            title="Inductive Current Build-Up Time (1855)",
            year=1855,
            context="Measurements of characteristic current rise time tau in a coil of self-inductance L_ind and series resistance R.",
            target_symbol="tau",
            target_unit="s",
            target_dim=dim(0, 0, 1),
            symbols=(
                ("L_ind", "self-inductance", "H", dim(1, 2, -2), False),
                ("R", "circuit resistance", "ohm", dim(1, 2, -3), False),
            ),
            equation="L_ind / R",
            assumption="Inductive current time constant equals self-inductance divided by circuit resistance.",
            eval_fn=lambda d: d["L_ind"] / d["R"],
            sample_ranges={"L_ind": (0.05, 2.0), "R": (5.0, 80.0)},
        ),
        Pre1913LawSpec(
            law_id="surface_gravity",
            split="val",
            title="Spherical Surface Gravity Table (1687)",
            year=1687,
            context="Calculations of surface gravitational acceleration g_s on a spherical body of mass M_b and radius R_b.",
            target_symbol="g_s",
            target_unit="m/s^2",
            target_dim=dim(0, 1, -2),
            symbols=(
                ("G", "gravitational constant", "m^3 kg^-1 s^-2", dim(-1, 3, -2), True),
                ("M_b", "body mass", "kg", dim(1, 0, 0), False),
                ("R_b", "body radius", "m", dim(0, 1, 0), False),
            ),
            equation="G * M_b / R_b^2",
            assumption="Surface gravitational acceleration equals G times body mass divided by body radius squared.",
            eval_fn=lambda d: d["G"] * d["M_b"] / (d["R_b"] ** 2),
            sample_ranges={"G": (6.67430e-11, 6.67430e-11), "M_b": (1.0e23, 1.0e25), "R_b": (2.0e6, 9.0e6)},
        ),
        Pre1913LawSpec(
            law_id="reduced_mass",
            split="val",
            title="Two-Body Relative Dynamics (1687)",
            year=1687,
            context="Calculations of effective reduced mass mu_r for relative motion of two interacting bodies of masses m1 and m2.",
            target_symbol="mu_r",
            target_unit="kg",
            target_dim=dim(1, 0, 0),
            symbols=(
                ("m1", "first body mass", "kg", dim(1, 0, 0), False),
                ("m2", "second body mass", "kg", dim(1, 0, 0), False),
            ),
            equation="m1 * m2 / (m1 + m2)",
            assumption="Effective two-body reduced mass equals the product of the two masses divided by their sum.",
            eval_fn=lambda d: d["m1"] * d["m2"] / (d["m1"] + d["m2"]),
            sample_ranges={"m1": (1.0, 20.0), "m2": (2.0, 30.0)},
        ),
        Pre1913LawSpec(
            law_id="thermal_volume_expansion",
            split="val",
            title="Liquid Bulb Dilatometry (1840)",
            year=1840,
            context="Measurements of expanded liquid volume V_f from initial volume V0, volumetric expansion coefficient beta, and temperature rise dT.",
            target_symbol="V_f",
            target_unit="m^3",
            target_dim=dim(0, 3, 0),
            symbols=(
                ("V0", "initial liquid volume", "m^3", dim(0, 3, 0), False),
                ("beta", "volumetric expansion coefficient", "K^-1", dim(0, 0, 0), False),
                ("dT", "temperature rise", "K", dim(0, 0, 0), False),
            ),
            equation="V0 * (1 + beta * dT)",
            assumption="Expanded liquid volume equals initial volume multiplied by one plus beta times temperature rise.",
            eval_fn=lambda d: d["V0"] * (1.0 + d["beta"] * d["dT"]),
            sample_ranges={"V0": (0.001, 0.02), "beta": (1.0e-4, 1.0e-3), "dT": (5.0, 80.0)},
        ),
        Pre1913LawSpec(
            law_id="maxwell_wave_speed",
            split="val",
            title="Electromagnetic Medium Speed (1865)",
            year=1865,
            context="Calculations of electromagnetic propagation speed v_em in a medium with permeability mu0 and permittivity eps0.",
            target_symbol="v_em",
            target_unit="m/s",
            target_dim=dim(0, 1, -1),
            symbols=(
                ("mu0", "magnetic permeability", "H/m", dim(1, 1, -2), False),
                ("eps0", "electric permittivity", "F/m", dim(-1, -3, 4), False),
            ),
            equation="1 / sqrt(mu0 * eps0)",
            assumption="Electromagnetic wave speed equals the reciprocal square root of permeability times permittivity.",
            eval_fn=lambda d: 1.0 / np.sqrt(d["mu0"] * d["eps0"]),
            sample_ranges={"mu0": (1.0e-6, 4.0e-6), "eps0": (8.0e-12, 4.0e-11)},
        ),
        Pre1913LawSpec(
            law_id="harmonic_mean_speed",
            split="val",
            title="Equal-Distance Round-Trip Speed (1700)",
            year=1700,
            context="Calculations of average speed v_avg over a round trip traversing equal outward and return distances at steady speeds v1 and v2.",
            target_symbol="v_avg",
            target_unit="m/s",
            target_dim=dim(0, 1, -1),
            symbols=(
                ("v1", "outward speed", "m/s", dim(0, 1, -1), False),
                ("v2", "return speed", "m/s", dim(0, 1, -1), False),
            ),
            equation="2 * v1 * v2 / (v1 + v2)",
            assumption="Equal-distance round-trip average speed equals twice the product of both speeds divided by their sum.",
            eval_fn=lambda d: 2.0 * d["v1"] * d["v2"] / (d["v1"] + d["v2"]),
            sample_ranges={"v1": (4.0, 20.0), "v2": (6.0, 30.0)},
        ),
    )


PRE1913_LAWS: tuple[Pre1913LawSpec, ...] = _make_laws()


def _sample_table(
    law: Pre1913LawSpec, rng: random.Random, n_rows: int = 4
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    data: dict[str, np.ndarray] = {}
    for sym_name, _, _, _, is_const in law.symbols:
        lo, hi = law.sample_ranges[sym_name]
        if is_const or lo == hi:
            data[sym_name] = np.full(n_rows, lo, dtype=np.float64)
        else:
            vals = [rng.uniform(lo, hi) for _ in range(n_rows)]
            data[sym_name] = np.array(vals, dtype=np.float64)
    y = law.eval_fn(data)
    return data, np.asarray(y, dtype=np.float64)


def _format_plain_table(
    col_names: Sequence[str], col_units: Sequence[str], cols: Sequence[np.ndarray]
) -> str:
    headers = [f"{n} ({u})" if u != "1" else n for n, u in zip(col_names, col_units)]
    widths = [max(len(h) + 3, 14) for h in headers]
    lines = ["  " + "".join(f"{h:<{w}}" for h, w in zip(headers, widths))]
    n_rows = len(cols[0])
    for r in range(n_rows):
        row_s = "  " + "".join(f"{float(c[r]):<{w}.4e}" for c, w in zip(cols, widths))
        lines.append(row_s.rstrip())
    return "\n".join(lines)


def _substitute_equation(equation: str, sym_map: dict[str, str], orig_symbols: Sequence[str]) -> str:
    """Safely substitute variable symbols in an algebraic equation while keeping `^` syntax."""
    expr, _, err = safe_parse_equation(equation, list(orig_symbols), set())
    if err or expr is None:
        raise ValueError(f"Failed to parse equation {equation!r}: {err}")
    import sympy

    subs = {
        sympy.Symbol(orig, real=True): sympy.Symbol(new, real=True)
        for orig, new in sym_map.items()
    }
    swapped = str(expr.xreplace(subs)).replace("**", "^")
    return swapped


def build_coldstart_examples(seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate deterministic `(train_examples, val_examples)` with standard + neutral-swap pairs.

    Returns 80 training examples (40 laws x 2) and 20 held-out validation examples (10 laws x 2).
    """
    rng = random.Random(seed)
    train_examples: list[dict[str, Any]] = []
    val_examples: list[dict[str, Any]] = []

    for law in PRE1913_LAWS:
        data, y_vals = _sample_table(law, rng, n_rows=4)
        orig_names = [s[0] for s in law.symbols]
        var_names = [s[0] for s in law.symbols if not s[4]]
        const_names = [s[0] for s in law.symbols if s[4]]

        # --- 1. Standard 1913 Journal Format ---
        sym_lines = []
        for s_name, desc, unit, s_dim, is_const in law.symbols:
            if is_const:
                val = law.sample_ranges[s_name][0]
                sym_lines.append(
                    f"  {s_name} = {val:.5e} {unit}: {desc} (dimension: {_fmt_dim(s_dim)})"
                )
            else:
                sym_lines.append(f"  {s_name}: {desc} in {unit} (dimension: {_fmt_dim(s_dim)})")

        table_cols = [data[v] for v in var_names] + [y_vals]
        table_names = var_names + [law.target_symbol]
        table_units = [next(s[2] for s in law.symbols if s[0] == v) for v in var_names] + [law.target_unit]
        table_str = _format_plain_table(table_names, table_units, table_cols)

        allowed_list = ", ".join(orig_names)
        std_prompt = (
            f"{law.title}\n\n"
            f"{law.context}\n\n"
            f"Available physical variables and SI constants:\n"
            + "\n".join(sym_lines)
            + f"\n\nObserved table:\n{table_str}\n\n"
            f"Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief\n"
            f"physical assumption and a concise, dimensionally consistent plain algebraic formula\n"
            f"predicting {law.target_symbol} using only {allowed_list}, pi, and operators +, -, *, /, ^, sqrt,\n"
            f"followed by END.\n"
            f"CURRENT_ASSUMPTION:"
        )
        std_completion = f" {law.assumption}\nEQUATION: {law.equation}\nEND"

        std_rec: dict[str, Any] = {
            "id": f"{law.law_id}_std",
            "law_id": law.law_id,
            "split": law.split,
            "symbol_swap": False,
            "prompt": std_prompt,
            "completion": std_completion,
            "target_symbol": law.target_symbol,
            "target_dim": law.target_dim,
            "symbol_dims": {s[0]: s[3] for s in law.symbols},
            "equation": law.equation,
            "eval_data": data,
            "eval_target": y_vals,
        }

        # --- 2. Randomized Neutral Symbol-Swap Variant ---
        neutral_vars = rng.sample(_NEUTRAL_VAR_POOL, k=len(var_names))
        neutral_consts = rng.sample(_NEUTRAL_CONST_POOL, k=len(const_names))
        neutral_target = rng.choice(_NEUTRAL_TARGET_POOL)

        sym_map: dict[str, str] = {}
        for orig, neut in zip(var_names, neutral_vars):
            sym_map[orig] = neut
        for orig, neut in zip(const_names, neutral_consts):
            sym_map[orig] = neut

        swapped_eq = _substitute_equation(law.equation, sym_map, orig_names)
        swapped_sym_lines = []
        for s_name, _, unit, s_dim, is_const in law.symbols:
            n_name = sym_map[s_name]
            if is_const:
                val = law.sample_ranges[s_name][0]
                swapped_sym_lines.append(
                    f"  {n_name} = {val:.5e} {unit} (dimension: {_fmt_dim(s_dim)})"
                )
            else:
                swapped_sym_lines.append(
                    f"  {n_name}: calibrated input in {unit} (dimension: {_fmt_dim(s_dim)})"
                )

        swapped_table_names = [sym_map[v] for v in var_names] + [neutral_target]
        swapped_table_str = _format_plain_table(swapped_table_names, table_units, table_cols)
        swapped_allowed = ", ".join(sym_map[n] for n in orig_names)
        swapped_assumption = (
            f"Output {neutral_target} follows a dimensionally consistent algebraic relation over {swapped_allowed}."
        )
        swapped_prompt = (
            f"Empirical Scaling Analysis\n\n"
            f"Precision SI measurements of output {neutral_target} (units: {law.target_unit}, "
            f"dimension {_fmt_dim(law.target_dim)}) vary systematically with the calibrated inputs below.\n\n"
            f"Available variables and SI constants:\n"
            + "\n".join(swapped_sym_lines)
            + f"\n\nCalibration table:\n{swapped_table_str}\n\n"
            f"Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief\n"
            f"assumption and a concise, dimensionally consistent plain algebraic formula\n"
            f"predicting {neutral_target} using only {swapped_allowed}, pi, and operators +, -, *, /, ^, sqrt,\n"
            f"followed by END.\n"
            f"CURRENT_ASSUMPTION:"
        )
        swapped_completion = f" {swapped_assumption}\nEQUATION: {swapped_eq}\nEND"

        swapped_eval_data = {sym_map[k]: v for k, v in data.items()}
        swap_rec: dict[str, Any] = {
            "id": f"{law.law_id}_swap",
            "law_id": law.law_id,
            "split": law.split,
            "symbol_swap": True,
            "prompt": swapped_prompt,
            "completion": swapped_completion,
            "target_symbol": neutral_target,
            "target_dim": law.target_dim,
            "symbol_dims": {sym_map[s[0]]: s[3] for s in law.symbols},
            "equation": swapped_eq,
            "eval_data": swapped_eval_data,
            "eval_target": y_vals,
        }

        if law.split == "train":
            train_examples.extend([std_rec, swap_rec])
        else:
            val_examples.extend([std_rec, swap_rec])

    rng.shuffle(train_examples)
    return train_examples, val_examples


def verify_coldstart_example(rec: dict[str, Any]) -> None:
    """Validate zero leakage, zero structural priming, parseability, dimensions, and numerical accuracy."""
    import sympy

    full_text = f"{rec['prompt']}{rec['completion']}"
    leaks = find_banned_terms(full_text)
    assert leaks == [], f"Banned post-1913 terms in {rec['id']}: {leaks}"

    lowered = full_text.lower()
    for bad in FORBIDDEN_COLDSTART_SUBSTRINGS:
        assert bad not in lowered, f"Forbidden structural priming term {bad!r} in {rec['id']}"

    assert "|" not in rec["prompt"] and "`" not in rec["prompt"], f"Markdown found in {rec['id']}"
    assert "<" not in rec["prompt"] and ">" not in rec["prompt"], f"Angle brackets in {rec['id']}"
    assert "sympy" not in lowered, f"'SymPy' found in {rec['id']}"

    sym_names = list(rec["symbol_dims"].keys())
    forbidden_syms = set(sym_names) & FORBIDDEN_COLDSTART_SYMBOLS
    assert not forbidden_syms, f"Forbidden symbols {forbidden_syms} in {rec['id']}"

    # Verify completion parses cleanly via our oracle parser + passes dim_ok + matches table.
    simulated_output = f"CURRENT_ASSUMPTION:{rec['completion']}"
    assumption, raw_eq = extract_structured_fields(simulated_output)
    assert assumption is not None and raw_eq is not None, f"Extraction failed in {rec['id']}"

    expr, _, err = safe_parse_equation(raw_eq, sym_names, {rec["target_symbol"]})
    assert err is None and expr is not None, f"Parse failed in {rec['id']}: {err}"

    dim_ok, _ = check_dimensions(expr, rec["symbol_dims"], rec["target_dim"])
    assert dim_ok is True, f"Dimension check failed in {rec['id']}: {raw_eq}"

    sym_objs = [sympy.Symbol(n, real=True) for n in sym_names]
    fn = sympy.lambdify(sym_objs, expr, modules="numpy")
    y_pred = np.asarray(fn(*[rec["eval_data"][n] for n in sym_names]), dtype=np.float64)
    y_true = np.asarray(rec["eval_target"], dtype=np.float64)
    rel_err = np.max(np.abs(y_pred - y_true) / np.abs(y_true))
    assert rel_err < 1e-9, f"Numerical mismatch in {rec['id']}: max rel_err={rel_err:.3e}"
