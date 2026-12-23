"""Cold-Start v2.0 Strictly Pre-1913 Pure-[M,L,T] Mechanical & Division SFT Corpus.

Fixes all four structural biases diagnosed in Option B v1.0:
1. 100% pure mechanical/acoustic `[M, L, T]` SI laws (zero fake electrical/thermal dims).
2. Includes pure 2-variable division laws (`a / b`, e.g. `P = F/A`, `rho = m/V`, `v = s/t`,
   `a_acc = F/m`, `f_w = c_s/l_w`, `k_sp = F/x_d`) directly in training.
3. Explicitly embeds 1 realistic unused `[M, L, T]` distractor variable in 50%+ of training
   laws so the model learns NOT to blindly multiply every prompt symbol.
4. Non-echo directional neutral assumptions on swapped variants (eliminating the v1.0
   100% prompt-echo SFT bias), plus optional 1-line Fourier `UNITS:` scratchpad and
   randomized SymPy-verified `PREDICTION_CHECK:` counterfactual lines for Stage C Part 2.

Zero post-1913 leakage and zero structural priming (`h`, `H0`, `e`, `Delta_phi`, `lam`
remain strictly forbidden and verified by `verify_coldstart_example`).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Callable, Sequence

import numpy as np
import sympy

from oracles.base import (
    Dim,
    check_dimensions,
    dim,
    evaluate_prediction_check,
    extract_structured_fields_strict,
    find_banned_terms,
    safe_parse_equation,
)
from scripts.pre1913_coldstart_data import (
    FORBIDDEN_COLDSTART_SUBSTRINGS,
    FORBIDDEN_COLDSTART_SYMBOLS,
    _fmt_dim,
)

_NEUTRAL_VAR_POOL_V2: tuple[str, ...] = (
    "q1", "q2", "q3", "q4", "s1", "s2", "s3", "u1", "u2", "u3", "z1", "z2", "z3",
)
_NEUTRAL_CONST_POOL_V2: tuple[str, ...] = ("c0", "c1", "a0", "b0")
_NEUTRAL_TARGET_POOL_V2: tuple[str, ...] = ("w", "y_out", "f_out", "r_out")


@dataclass(frozen=True)
class MechanicalLawV2:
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
    swap_assumption_template: str  # uses {target}, {s0}, {s1}, ... matching symbol order
    units_note_template: str  # concise 1-line Fourier [M, L, T] balance
    eval_fn: Callable[[dict[str, np.ndarray]], np.ndarray]
    sample_ranges: dict[str, tuple[float, float]]


def _make_v2_laws() -> tuple[MechanicalLawV2, ...]:
    """Return 32 train + 6 val strictly pre-1913 pure-[M,L,T] mechanical/acoustic laws."""
    return (
        # ---------------- TRAIN: PURE 2-VAR DIVISION & DISTRACTORS ----------------
        MechanicalLawV2(
            law_id="v2_pressure_div",
            split="train",
            title="Hydrostatic Piston Pressure Note (1653)",
            year=1653,
            context="Measurements of fluid pressure P exerted by a normal force F over piston area A in a brass cylinder of reference mass m0.",
            target_symbol="P",
            target_unit="Pa",
            target_dim=dim(1, -1, -2),
            symbols=(
                ("F", "normal piston force", "N", dim(1, 1, -2), False),
                ("A", "piston cross-sectional area", "m^2", dim(0, 2, 0), False),
                ("m0", "cylinder housing mass", "kg", dim(1, 0, 0), True),
            ),
            equation="F / A",
            assumption="Fluid pressure is directly proportional to normal force and inversely proportional to piston area, independent of housing mass.",
            swap_assumption_template="Output {target} scales directly with {s0} and inversely with {s1}, independent of {s2}.",
            units_note_template="[M L T^-2] / [L^2] = [M L^-1 T^-2]",
            eval_fn=lambda d: d["F"] / d["A"],
            sample_ranges={"F": (20.0, 250.0), "A": (0.005, 0.08), "m0": (2.5, 2.5)},
        ),
        MechanicalLawV2(
            law_id="v2_density_div",
            split="train",
            title="Archimedean Specific Density Note (1687)",
            year=1687,
            context="Measurements of uniform mass density rho of cast metallic blocks of mass m and displaced volume V timed over interval t0.",
            target_symbol="rho",
            target_unit="kg/m^3",
            target_dim=dim(1, -3, 0),
            symbols=(
                ("m", "block mass", "kg", dim(1, 0, 0), False),
                ("V", "displaced block volume", "m^3", dim(0, 3, 0), False),
                ("t0", "weighing duration", "s", dim(0, 0, 1), True),
            ),
            equation="m / V",
            assumption="Uniform density equals mass divided by volume and does not depend on weighing duration.",
            swap_assumption_template="Output {target} is directly proportional to {s0} and inversely proportional to {s1}, independent of {s2}.",
            units_note_template="[M] / [L^3] = [M L^-3]",
            eval_fn=lambda d: d["m"] / d["V"],
            sample_ranges={"m": (0.5, 8.0), "V": (1e-4, 2e-3), "t0": (12.0, 12.0)},
        ),
        MechanicalLawV2(
            law_id="v2_uniform_speed_div",
            split="train",
            title="Uniform Rectilinear Speed Measurement (1638)",
            year=1638,
            context="Measurements of steady carriage velocity v covering track distance s in elapsed interval t with carriage mass m0.",
            target_symbol="v",
            target_unit="m/s",
            target_dim=dim(0, 1, -1),
            symbols=(
                ("s", "track distance covered", "m", dim(0, 1, 0), False),
                ("t", "elapsed travel interval", "s", dim(0, 0, 1), False),
                ("m0", "carriage mass", "kg", dim(1, 0, 0), True),
            ),
            equation="s / t",
            assumption="Steady rectilinear speed equals distance divided by elapsed time, independent of carriage mass.",
            swap_assumption_template="Output {target} increases linearly with {s0} and inversely with {s1}, independent of {s2}.",
            units_note_template="[L] / [T] = [L T^-1]",
            eval_fn=lambda d: d["s"] / d["t"],
            sample_ranges={"s": (5.0, 120.0), "t": (1.5, 18.0), "m0": (4.0, 4.0)},
        ),
        MechanicalLawV2(
            law_id="v2_newton_accel_div",
            split="train",
            title="Dynamical Acceleration Calibration (1687)",
            year=1687,
            context="Measurements of linear acceleration a_acc of a frictionless trolley of mass m pulled by steady tension F along track length L0.",
            target_symbol="a_acc",
            target_unit="m/s^2",
            target_dim=dim(0, 1, -2),
            symbols=(
                ("F", "steady applied tension", "N", dim(1, 1, -2), False),
                ("m", "trolley inertial mass", "kg", dim(1, 0, 0), False),
                ("L0", "total track length", "m", dim(0, 1, 0), True),
            ),
            equation="F / m",
            assumption="Inertial acceleration is directly proportional to applied force and inversely proportional to mass, independent of track length.",
            swap_assumption_template="Output {target} equals {s0} divided by {s1} and does not depend on {s2}.",
            units_note_template="[M L T^-2] / [M] = [L T^-2]",
            eval_fn=lambda d: d["F"] / d["m"],
            sample_ranges={"F": (2.0, 45.0), "m": (0.4, 6.0), "L0": (3.0, 3.0)},
        ),
        MechanicalLawV2(
            law_id="v2_acoustic_freq_div",
            split="train",
            title="Organ-Pipe Acoustic Frequency Note (1877)",
            year=1877,
            context="Measurements of acoustic pitch frequency f_a in air of sound speed c_s for wavelength l_a using brass tube mass m0.",
            target_symbol="f_a",
            target_unit="s^-1",
            target_dim=dim(0, 0, -1),
            symbols=(
                ("c_s", "speed of sound in air", "m/s", dim(0, 1, -1), True),
                ("l_a", "acoustic wavelength", "m", dim(0, 1, 0), False),
                ("m0", "resonator tube mass", "kg", dim(1, 0, 0), True),
            ),
            equation="c_s / l_a",
            assumption="Acoustic oscillation frequency equals sound speed divided by wavelength, independent of resonator mass.",
            swap_assumption_template="Output {target} scales inversely with {s1} scaled by constant {s0}, independent of {s2}.",
            units_note_template="[L T^-1] / [L] = [T^-1]",
            eval_fn=lambda d: d["c_s"] / d["l_a"],
            sample_ranges={"c_s": (340.0, 340.0), "l_a": (0.25, 2.8), "m0": (1.8, 1.8)},
        ),
        MechanicalLawV2(
            law_id="v2_spring_stiff_div",
            split="train",
            title="Helical Spring Modulus Measurement (1676)",
            year=1676,
            context="Measurements of spring stiffness k_s from static load F producing extension x_d over settling time t0.",
            target_symbol="k_s",
            target_unit="N/m",
            target_dim=dim(1, 0, -2),
            symbols=(
                ("F", "static tensile load", "N", dim(1, 1, -2), False),
                ("x_d", "equilibrium extension", "m", dim(0, 1, 0), False),
                ("t0", "settling interval", "s", dim(0, 0, 1), True),
            ),
            equation="F / x_d",
            assumption="Elastic spring stiffness equals applied load divided by equilibrium extension, independent of settling time.",
            swap_assumption_template="Output {target} is proportional to {s0} divided by {s1}, independent of {s2}.",
            units_note_template="[M L T^-2] / [L] = [M T^-2]",
            eval_fn=lambda d: d["F"] / d["x_d"],
            sample_ranges={"F": (5.0, 80.0), "x_d": (0.02, 0.25), "t0": (5.0, 5.0)},
        ),
        MechanicalLawV2(
            law_id="v2_linear_mass_density_div",
            split="train",
            title="Vibrating Violin String Calibration (1715)",
            year=1715,
            context="Measurements of linear mass density mu_s of uniform gut strings of total mass m and length L_s under reference tension F0.",
            target_symbol="mu_s",
            target_unit="kg/m",
            target_dim=dim(1, -1, 0),
            symbols=(
                ("m", "total string mass", "kg", dim(1, 0, 0), False),
                ("L_s", "string length", "m", dim(0, 1, 0), False),
                ("F0", "reference bench tension", "N", dim(1, 1, -2), True),
            ),
            equation="m / L_s",
            assumption="Linear mass density equals total string mass divided by string length, independent of bench tension.",
            swap_assumption_template="Output {target} scales directly with {s0} and inversely with {s1}, independent of {s2}.",
            units_note_template="[M] / [L] = [M L^-1]",
            eval_fn=lambda d: d["m"] / d["L_s"],
            sample_ranges={"m": (0.002, 0.03), "L_s": (0.4, 2.0), "F0": (50.0, 50.0)},
        ),
        MechanicalLawV2(
            law_id="v2_angular_vel_div",
            split="train",
            title="Flywheel Rim Angular Rate Note (1673)",
            year=1673,
            context="Measurements of flywheel angular rate omega from tangential rim speed v_t at radius r_w for wheel mass m0.",
            target_symbol="omega",
            target_unit="s^-1",
            target_dim=dim(0, 0, -1),
            symbols=(
                ("v_t", "tangential rim speed", "m/s", dim(0, 1, -1), False),
                ("r_w", "flywheel radius", "m", dim(0, 1, 0), False),
                ("m0", "flywheel mass", "kg", dim(1, 0, 0), True),
            ),
            equation="v_t / r_w",
            assumption="Angular velocity equals tangential rim speed divided by wheel radius, independent of wheel mass.",
            swap_assumption_template="Output {target} is directly proportional to {s0} and inversely proportional to {s1}, independent of {s2}.",
            units_note_template="[L T^-1] / [L] = [T^-1]",
            eval_fn=lambda d: d["v_t"] / d["r_w"],
            sample_ranges={"v_t": (1.5, 25.0), "r_w": (0.1, 0.8), "m0": (12.0, 12.0)},
        ),
        # ---------------- TRAIN: MULTIPLICATIVE & POLYNOMIAL + DISTRACTORS ----------------
        MechanicalLawV2(
            law_id="v2_momentum_prod",
            split="train",
            title="Ballistic Pendulum Momentum Note (1687)",
            year=1687,
            context="Measurements of linear momentum p_b of a brass sphere of mass m moving at velocity v_b along a track of length L0.",
            target_symbol="p_b",
            target_unit="kg*m/s",
            target_dim=dim(1, 1, -1),
            symbols=(
                ("m", "sphere mass", "kg", dim(1, 0, 0), False),
                ("v_b", "sphere velocity", "m/s", dim(0, 1, -1), False),
                ("L0", "track length", "m", dim(0, 1, 0), True),
            ),
            equation="m * v_b",
            assumption="Linear momentum equals mass multiplied by velocity and is independent of track length.",
            swap_assumption_template="Output {target} is proportional to the product of {s0} and {s1}, independent of {s2}.",
            units_note_template="[M] * [L T^-1] = [M L T^-1]",
            eval_fn=lambda d: d["m"] * d["v_b"],
            sample_ranges={"m": (0.2, 5.0), "v_b": (1.0, 15.0), "L0": (2.0, 2.0)},
        ),
        MechanicalLawV2(
            law_id="v2_hooke_distractor",
            split="train",
            title="Steel Coil Extension Note (1676)",
            year=1676,
            context="Measurements of elastic restoring force F for stiffness k and extension x with reference time t0.",
            target_symbol="F",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("k", "spring stiffness", "N/m", dim(1, 0, -2), False),
                ("x", "spring extension", "m", dim(0, 1, 0), False),
                ("t0", "observation interval", "s", dim(0, 0, 1), True),
            ),
            equation="k * x",
            assumption="Restoring force grows linearly with spring stiffness and extension, independent of observation interval.",
            swap_assumption_template="Output {target} grows linearly with {s0} and {s1}, independent of {s2}.",
            units_note_template="[M T^-2] * [L] = [M L T^-2]",
            eval_fn=lambda d: d["k"] * d["x"],
            sample_ranges={"k": (15.0, 140.0), "x": (0.02, 0.30), "t0": (4.0, 4.0)},
        ),
        MechanicalLawV2(
            law_id="v2_work_prod",
            split="train",
            title="Mechanical Work Measurement (1829)",
            year=1829,
            context="Measurements of mechanical work W done by steady horizontal force F across displacement d_x over period t0.",
            target_symbol="W",
            target_unit="J",
            target_dim=dim(1, 2, -2),
            symbols=(
                ("F", "steady applied force", "N", dim(1, 1, -2), False),
                ("d_x", "displacement", "m", dim(0, 1, 0), False),
                ("t0", "elapsed period", "s", dim(0, 0, 1), True),
            ),
            equation="F * d_x",
            assumption="Mechanical work equals force multiplied by displacement and does not depend on elapsed period.",
            swap_assumption_template="Output {target} equals the product of {s0} and {s1}, independent of {s2}.",
            units_note_template="[M L T^-2] * [L] = [M L^2 T^-2]",
            eval_fn=lambda d: d["F"] * d["d_x"],
            sample_ranges={"F": (5.0, 90.0), "d_x": (0.5, 12.0), "t0": (6.0, 6.0)},
        ),
        MechanicalLawV2(
            law_id="v2_kinetic_energy",
            split="train",
            title="Vis Viva Kinetic Energy Note (1807)",
            year=1807,
            context="Measurements of translational kinetic energy K of a rigid body of mass m moving at speed v_k.",
            target_symbol="K",
            target_unit="J",
            target_dim=dim(1, 2, -2),
            symbols=(
                ("m", "body mass", "kg", dim(1, 0, 0), False),
                ("v_k", "body speed", "m/s", dim(0, 1, -1), False),
                ("t0", "timing gate duration", "s", dim(0, 0, 1), True),
            ),
            equation="m * v_k^2 / 2",
            assumption="Kinetic energy scales linearly with mass and with the square of speed, independent of gate duration.",
            swap_assumption_template="Output {target} scales linearly with {s0} and with the square of {s1}, independent of {s2}.",
            units_note_template="[M] * [L T^-1]^2 = [M L^2 T^-2]",
            eval_fn=lambda d: 0.5 * d["m"] * (d["v_k"] ** 2),
            sample_ranges={"m": (0.5, 10.0), "v_k": (1.0, 12.0), "t0": (2.0, 2.0)},
        ),
        MechanicalLawV2(
            law_id="v2_centripetal_force",
            split="train",
            title="Huygens Centrifugal Tension Note (1673)",
            year=1673,
            context="Measurements of centripetal cord tension F_c holding mass m at speed v_c on a circular track of radius r_c.",
            target_symbol="F_c",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("m", "revolving bob mass", "kg", dim(1, 0, 0), False),
                ("v_c", "orbital speed", "m/s", dim(0, 1, -1), False),
                ("r_c", "circle radius", "m", dim(0, 1, 0), False),
                ("t0", "measurement interval", "s", dim(0, 0, 1), True),
            ),
            equation="m * v_c^2 / r_c",
            assumption="Centripetal force is proportional to mass and squared speed and inversely proportional to radius, independent of interval.",
            swap_assumption_template="Output {target} scales with {s0} and the square of {s1}, inversely with {s2}, independent of {s3}.",
            units_note_template="[M] * [L T^-1]^2 / [L] = [M L T^-2]",
            eval_fn=lambda d: d["m"] * (d["v_c"] ** 2) / d["r_c"],
            sample_ranges={"m": (0.2, 4.0), "v_c": (1.0, 10.0), "r_c": (0.2, 2.5), "t0": (3.0, 3.0)},
        ),
        MechanicalLawV2(
            law_id="v2_newton_grav_invsq",
            split="train",
            title="Cavendish Torsion Gravitation Note (1798)",
            year=1798,
            context="Measurements of gravitational attraction F_g between spheres M and m separated by distance r_g.",
            target_symbol="F_g",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("G", "gravitational constant", "m^3/kg/s^2", dim(-1, 3, -2), True),
                ("M", "large lead sphere mass", "kg", dim(1, 0, 0), False),
                ("m", "small test sphere mass", "kg", dim(1, 0, 0), False),
                ("r_g", "center-to-center separation", "m", dim(0, 1, 0), False),
            ),
            equation="G * M * m / r_g^2",
            assumption="Gravitational force scales with the product of both masses and inversely with the square of separation.",
            swap_assumption_template="Output {target} scales with {s0}, {s1}, and {s2}, and inversely with the square of {s3}.",
            units_note_template="[M^-1 L^3 T^-2] * [M]^2 / [L]^2 = [M L T^-2]",
            eval_fn=lambda d: d["G"] * d["M"] * d["m"] / (d["r_g"] ** 2),
            sample_ranges={"G": (6.6743e-11, 6.6743e-11), "M": (50.0, 500.0), "m": (0.5, 5.0), "r_g": (0.15, 0.80)},
        ),
        MechanicalLawV2(
            law_id="v2_couette_viscous_shear",
            split="train",
            title="Newton Viscous Plate Shear Note (1687)",
            year=1687,
            context="Measurements of viscous shear force F_d on a flat plate of area A_s moving at speed v_s across fluid gap z_g with viscosity mu_f.",
            target_symbol="F_d",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("mu_f", "dynamic fluid viscosity", "kg/m/s", dim(1, -1, -1), False),
                ("A_s", "wetted plate area", "m^2", dim(0, 2, 0), False),
                ("v_s", "plate sliding speed", "m/s", dim(0, 1, -1), False),
                ("z_g", "fluid film thickness", "m", dim(0, 1, 0), False),
            ),
            equation="mu_f * A_s * v_s / z_g",
            assumption="Viscous shear force scales with viscosity, area, and speed, and inversely with film gap thickness.",
            swap_assumption_template="Output {target} scales with {s0}, {s1}, and {s2}, and inversely with {s3}.",
            units_note_template="[M L^-1 T^-1] * [L^2] * [L T^-1] / [L] = [M L T^-2]",
            eval_fn=lambda d: d["mu_f"] * d["A_s"] * d["v_s"] / d["z_g"],
            sample_ranges={"mu_f": (0.001, 0.08), "A_s": (0.01, 0.25), "v_s": (0.05, 1.5), "z_g": (0.001, 0.01)},
        ),
        MechanicalLawV2(
            law_id="v2_pendulum_period",
            split="train",
            title="Simple Pendulum Isochronism Note (1673)",
            year=1673,
            context="Measurements of small-angle oscillation period T_p of a pendulum of length L_p under gravity g_0 with bob mass m0.",
            target_symbol="T_p",
            target_unit="s",
            target_dim=dim(0, 0, 1),
            symbols=(
                ("L_p", "pendulum length", "m", dim(0, 1, 0), False),
                ("g_0", "gravitational acceleration", "m/s^2", dim(0, 1, -2), True),
                ("m0", "bob mass", "kg", dim(1, 0, 0), True),
            ),
            equation="2 * pi * sqrt(L_p / g_0)",
            assumption="Pendulum period scales with the square root of length divided by gravity and is independent of bob mass.",
            swap_assumption_template="Output {target} scales with the square root of {s0} divided by {s1}, independent of {s2}.",
            units_note_template="sqrt([L] / [L T^-2]) = [T]",
            eval_fn=lambda d: 2.0 * np.pi * np.sqrt(d["L_p"] / d["g_0"]),
            sample_ranges={"L_p": (0.2, 3.5), "g_0": (9.80665, 9.80665), "m0": (0.5, 0.5)},
        ),
        MechanicalLawV2(
            law_id="v2_torricelli_efflux",
            split="train",
            title="Torricelli Orifice Efflux Note (1643)",
            year=1643,
            context="Measurements of water jet exit speed v_e from a small orifice at depth z_h below surface under gravity g_0.",
            target_symbol="v_e",
            target_unit="m/s",
            target_dim=dim(0, 1, -1),
            symbols=(
                ("g_0", "gravitational acceleration", "m/s^2", dim(0, 1, -2), True),
                ("z_h", "fluid head depth", "m", dim(0, 1, 0), False),
                ("m0", "tank empty mass", "kg", dim(1, 0, 0), True),
            ),
            equation="sqrt(2 * g_0 * z_h)",
            assumption="Jet exit velocity scales as the square root of twice gravity times depth, independent of tank mass.",
            swap_assumption_template="Output {target} equals the square root of twice {s0} times {s1}, independent of {s2}.",
            units_note_template="sqrt([L T^-2] * [L]) = [L T^-1]",
            eval_fn=lambda d: np.sqrt(2.0 * d["g_0"] * d["z_h"]),
            sample_ranges={"g_0": (9.80665, 9.80665), "z_h": (0.15, 4.0), "m0": (8.0, 8.0)},
        ),
        MechanicalLawV2(
            law_id="v2_string_wave_speed",
            split="train",
            title="Mersenne-Taylor String Wave Note (1715)",
            year=1715,
            context="Measurements of transverse wave speed v_w along a taut wire under tension F_t with linear density mu_w.",
            target_symbol="v_w",
            target_unit="m/s",
            target_dim=dim(0, 1, -1),
            symbols=(
                ("F_t", "wire tension", "N", dim(1, 1, -2), False),
                ("mu_w", "wire linear mass density", "kg/m", dim(1, -1, 0), False),
            ),
            equation="sqrt(F_t / mu_w)",
            assumption="Transverse wave velocity equals the square root of wire tension divided by linear mass density.",
            swap_assumption_template="Output {target} equals the square root of {s0} divided by {s1}.",
            units_note_template="sqrt([M L T^-2] / [M L^-1]) = [L T^-1]",
            eval_fn=lambda d: np.sqrt(d["F_t"] / d["mu_w"]),
            sample_ranges={"F_t": (10.0, 200.0), "mu_w": (0.001, 0.02)},
        ),
        MechanicalLawV2(
            law_id="v2_poiseuille_resistance",
            split="train",
            title="Hagen-Poiseuille Capillary Flow Note (1840)",
            year=1840,
            context="Measurements of hydraulic flow resistance R_h of a capillary tube of length L_c, radius r_c, and fluid viscosity mu_f.",
            target_symbol="R_h",
            target_unit="kg/m^4/s",
            target_dim=dim(1, -4, -1),
            symbols=(
                ("mu_f", "fluid dynamic viscosity", "kg/m/s", dim(1, -1, -1), False),
                ("L_c", "capillary length", "m", dim(0, 1, 0), False),
                ("r_c", "capillary inner radius", "m", dim(0, 1, 0), False),
            ),
            equation="8 * mu_f * L_c / (pi * r_c^4)",
            assumption="Laminar capillary resistance scales linearly with viscosity and length and inversely with the fourth power of radius.",
            swap_assumption_template="Output {target} scales with {s0} and {s1} and inversely with the fourth power of {s2}.",
            units_note_template="[M L^-1 T^-1] * [L] / [L^4] = [M L^-4 T^-1]",
            eval_fn=lambda d: 8.0 * d["mu_f"] * d["L_c"] / (np.pi * (d["r_c"] ** 4)),
            sample_ranges={"mu_f": (0.001, 0.02), "L_c": (0.05, 0.5), "r_c": (0.001, 0.005)},
        ),
        MechanicalLawV2(
            law_id="v2_torque_div_lever",
            split="train",
            title="Archimedean Lever Force Note (1687)",
            year=1687,
            context="Measurements of balancing force F_l required at lever arm r_l to produce torque tau_l with beam mass m0.",
            target_symbol="F_l",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("tau_l", "applied shaft torque", "N*m", dim(1, 2, -2), False),
                ("r_l", "lever arm length", "m", dim(0, 1, 0), False),
                ("m0", "lever beam mass", "kg", dim(1, 0, 0), True),
            ),
            equation="tau_l / r_l",
            assumption="Balancing force equals torque divided by lever arm length, independent of beam mass.",
            swap_assumption_template="Output {target} scales directly with {s0} and inversely with {s1}, independent of {s2}.",
            units_note_template="[M L^2 T^-2] / [L] = [M L T^-2]",
            eval_fn=lambda d: d["tau_l"] / d["r_l"],
            sample_ranges={"tau_l": (2.0, 60.0), "r_l": (0.15, 1.5), "m0": (3.2, 3.2)},
        ),
        MechanicalLawV2(
            law_id="v2_hydrostatic_pressure",
            split="train",
            title="Pascal Column Pressure Note (1663)",
            year=1663,
            context="Measurements of gauge fluid pressure P_h at depth z_d in liquid of density rho under gravity g_0.",
            target_symbol="P_h",
            target_unit="Pa",
            target_dim=dim(1, -1, -2),
            symbols=(
                ("rho", "liquid mass density", "kg/m^3", dim(1, -3, 0), False),
                ("g_0", "gravitational acceleration", "m/s^2", dim(0, 1, -2), True),
                ("z_d", "column depth", "m", dim(0, 1, 0), False),
            ),
            equation="rho * g_0 * z_d",
            assumption="Hydrostatic column pressure equals liquid density times gravity times depth.",
            swap_assumption_template="Output {target} equals the product of {s0}, {s1}, and {s2}.",
            units_note_template="[M L^-3] * [L T^-2] * [L] = [M L^-1 T^-2]",
            eval_fn=lambda d: d["rho"] * d["g_0"] * d["z_d"],
            sample_ranges={"rho": (700.0, 13600.0), "g_0": (9.80665, 9.80665), "z_d": (0.1, 3.0)},
        ),
        MechanicalLawV2(
            law_id="v2_power_div_time",
            split="train",
            title="Watt Steam Engine Power Note (1782)",
            year=1782,
            context="Measurements of average mechanical power P_w delivering work W_e over duration t_e using flywheel mass m0.",
            target_symbol="P_w",
            target_unit="W",
            target_dim=dim(1, 2, -3),
            symbols=(
                ("W_e", "mechanical work output", "J", dim(1, 2, -2), False),
                ("t_e", "operating duration", "s", dim(0, 0, 1), False),
                ("m0", "flywheel mass", "kg", dim(1, 0, 0), True),
            ),
            equation="W_e / t_e",
            assumption="Average mechanical power equals work delivered divided by operating duration, independent of flywheel mass.",
            swap_assumption_template="Output {target} is directly proportional to {s0} and inversely proportional to {s1}, independent of {s2}.",
            units_note_template="[M L^2 T^-2] / [T] = [M L^2 T^-3]",
            eval_fn=lambda d: d["W_e"] / d["t_e"],
            sample_ranges={"W_e": (100.0, 5000.0), "t_e": (2.0, 30.0), "m0": (45.0, 45.0)},
        ),
        MechanicalLawV2(
            law_id="v2_cylinder_inertia",
            split="train",
            title="Euler Solid-Cylinder Inertia Note (1765)",
            year=1765,
            context="Measurements of axial moment of inertia I_c of a solid brass cylinder of mass m and radius r_c.",
            target_symbol="I_c",
            target_unit="kg*m^2",
            target_dim=dim(1, 2, 0),
            symbols=(
                ("m", "cylinder mass", "kg", dim(1, 0, 0), False),
                ("r_c", "cylinder radius", "m", dim(0, 1, 0), False),
                ("t0", "spin test duration", "s", dim(0, 0, 1), True),
            ),
            equation="m * r_c^2 / 2",
            assumption="Solid cylinder axial moment of inertia equals half its mass times the square of its radius, independent of spin duration.",
            swap_assumption_template="Output {target} equals half {s0} times the square of {s1}, independent of {s2}.",
            units_note_template="[M] * [L]^2 = [M L^2]",
            eval_fn=lambda d: 0.5 * d["m"] * (d["r_c"] ** 2),
            sample_ranges={"m": (0.5, 12.0), "r_c": (0.05, 0.45), "t0": (10.0, 10.0)},
        ),
        MechanicalLawV2(
            law_id="v2_inverse_square_flux",
            split="train",
            title="Photometric Inverse-Square Irradiance Note (1760)",
            year=1760,
            context="Measurements of radiant power flux J_r from an isotropic lamp of power P_0 at distance r_d.",
            target_symbol="J_r",
            target_unit="W/m^2",
            target_dim=dim(1, 0, -3),
            symbols=(
                ("P_0", "isotropic lamp power", "W", dim(1, 2, -3), False),
                ("r_d", "receiver distance", "m", dim(0, 1, 0), False),
                ("m0", "photometer mass", "kg", dim(1, 0, 0), True),
            ),
            equation="P_0 / (4 * pi * r_d^2)",
            assumption="Radiant irradiance equals lamp power divided by spherical area 4 pi r^2, independent of photometer mass.",
            swap_assumption_template="Output {target} equals {s0} divided by 4 pi times the square of {s1}, independent of {s2}.",
            units_note_template="[M L^2 T^-3] / [L^2] = [M T^-3]",
            eval_fn=lambda d: d["P_0"] / (4.0 * np.pi * (d["r_d"] ** 2)),
            sample_ranges={"P_0": (10.0, 200.0), "r_d": (0.5, 5.0), "m0": (1.5, 1.5)},
        ),
        # ---------------- TRAIN: BALANCED MULTIPLICATIVE & 1-INPUT+2-CONST LAWS ----------------
        MechanicalLawV2(
            law_id="v2_weight_prod_1var",
            split="train",
            title="Galilean Gravitational Weight Calibration (1687)",
            year=1687,
            context="Measurements of downward gravitational weight F_w of brass test masses m_b under standard gravity g_0 on a balance arm of length L0.",
            target_symbol="F_w",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("g_0", "standard gravitational acceleration", "m/s^2", dim(0, 1, -2), True),
                ("m_b", "brass test mass", "kg", dim(1, 0, 0), False),
                ("L0", "balance beam length", "m", dim(0, 1, 0), True),
            ),
            equation="g_0 * m_b",
            assumption="Gravitational weight equals standard gravity multiplied by test mass and is independent of balance beam length.",
            swap_assumption_template="Output {target} equals constant {s0} multiplied by input {s1}, independent of {s2}.",
            units_note_template="[L T^-2] * [M] = [M L T^-2]",
            eval_fn=lambda d: d["g_0"] * d["m_b"],
            sample_ranges={"g_0": (9.80665, 9.80665), "m_b": (0.5, 15.0), "L0": (1.2, 1.2)},
        ),
        MechanicalLawV2(
            law_id="v2_hooke_const_prod_1var",
            split="train",
            title="Calibrated Brass Spring Dynamometer Note (1676)",
            year=1676,
            context="Measurements of restoring force F_s of a fixed brass coil of stiffness k_0 stretched to extension x_e over settling period t0.",
            target_symbol="F_s",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("k_0", "calibrated spring stiffness", "N/m", dim(1, 0, -2), True),
                ("x_e", "measured extension", "m", dim(0, 1, 0), False),
                ("t0", "settling duration", "s", dim(0, 0, 1), True),
            ),
            equation="k_0 * x_e",
            assumption="Spring restoring force equals calibrated stiffness times extension, independent of settling duration.",
            swap_assumption_template="Output {target} equals constant {s0} multiplied by {s1}, independent of {s2}.",
            units_note_template="[M T^-2] * [L] = [M L T^-2]",
            eval_fn=lambda d: d["k_0"] * d["x_e"],
            sample_ranges={"k_0": (42.5, 42.5), "x_e": (0.02, 0.35), "t0": (6.0, 6.0)},
        ),
        MechanicalLawV2(
            law_id="v2_buoyant_force_prod_1var",
            split="train",
            title="Archimedean Immersed Buoyancy Note (1663)",
            year=1663,
            context="Measurements of upward buoyant thrust F_b on immersed solids of displaced volume V_i in water of specific weight gamma_0 over immersion time t0.",
            target_symbol="F_b",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("gamma_0", "water specific weight", "N/m^3", dim(1, -2, -2), True),
                ("V_i", "displaced fluid volume", "m^3", dim(0, 3, 0), False),
                ("t0", "immersion interval", "s", dim(0, 0, 1), True),
            ),
            equation="gamma_0 * V_i",
            assumption="Buoyant upward thrust equals fluid specific weight multiplied by displaced volume, independent of immersion time.",
            swap_assumption_template="Output {target} equals constant {s0} times {s1}, independent of {s2}.",
            units_note_template="[M L^-2 T^-2] * [L^3] = [M L T^-2]",
            eval_fn=lambda d: d["gamma_0"] * d["V_i"],
            sample_ranges={"gamma_0": (9806.65, 9806.65), "V_i": (0.0005, 0.012), "t0": (8.0, 8.0)},
        ),
        MechanicalLawV2(
            law_id="v2_uniform_travel_prod_1var",
            split="train",
            title="Chronograph Conveyor Distance Note (1638)",
            year=1638,
            context="Measurements of belt travel distance s_t at fixed steady drive speed u_0 over run duration t_r with carriage mass m0.",
            target_symbol="s_t",
            target_unit="m",
            target_dim=dim(0, 1, 0),
            symbols=(
                ("u_0", "steady conveyor speed", "m/s", dim(0, 1, -1), True),
                ("t_r", "elapsed run duration", "s", dim(0, 0, 1), False),
                ("m0", "carriage frame mass", "kg", dim(1, 0, 0), True),
            ),
            equation="u_0 * t_r",
            assumption="Travelled distance equals steady speed multiplied by run duration, independent of carriage mass.",
            swap_assumption_template="Output {target} equals constant {s0} multiplied by {s1}, independent of {s2}.",
            units_note_template="[L T^-1] * [T] = [L]",
            eval_fn=lambda d: d["u_0"] * d["t_r"],
            sample_ranges={"u_0": (2.40, 2.40), "t_r": (1.5, 25.0), "m0": (7.5, 7.5)},
        ),
        MechanicalLawV2(
            law_id="v2_impulse_prod",
            split="train",
            title="Newtonian Impact Impulse Note (1687)",
            year=1687,
            context="Measurements of mechanical impulse J_m imparted by steady force F_a over contact interval t_c on a rail of length L0.",
            target_symbol="J_m",
            target_unit="kg*m/s",
            target_dim=dim(1, 1, -1),
            symbols=(
                ("F_a", "steady impact force", "N", dim(1, 1, -2), False),
                ("t_c", "contact duration", "s", dim(0, 0, 1), False),
                ("L0", "test rail length", "m", dim(0, 1, 0), True),
            ),
            equation="F_a * t_c",
            assumption="Imparted impulse equals steady force multiplied by contact duration, independent of rail length.",
            swap_assumption_template="Output {target} equals the product of {s0} and {s1}, independent of {s2}.",
            units_note_template="[M L T^-2] * [T] = [M L T^-1]",
            eval_fn=lambda d: d["F_a"] * d["t_c"],
            sample_ranges={"F_a": (10.0, 180.0), "t_c": (0.02, 0.40), "L0": (2.5, 2.5)},
        ),
        MechanicalLawV2(
            law_id="v2_torque_prod",
            split="train",
            title="Archimedean Wrench Torque Note (1687)",
            year=1687,
            context="Measurements of turning torque tau_w produced by perpendicular force F_p at lever arm r_a over observation interval t0.",
            target_symbol="tau_w",
            target_unit="N*m",
            target_dim=dim(1, 2, -2),
            symbols=(
                ("F_p", "perpendicular wrench force", "N", dim(1, 1, -2), False),
                ("r_a", "lever arm radius", "m", dim(0, 1, 0), False),
                ("t0", "observation interval", "s", dim(0, 0, 1), True),
            ),
            equation="F_p * r_a",
            assumption="Turning torque equals perpendicular force multiplied by lever arm radius, independent of observation interval.",
            swap_assumption_template="Output {target} equals the product of {s0} and {s1}, independent of {s2}.",
            units_note_template="[M L T^-2] * [L] = [M L^2 T^-2]",
            eval_fn=lambda d: d["F_p"] * d["r_a"],
            sample_ranges={"F_p": (8.0, 120.0), "r_a": (0.15, 1.4), "t0": (4.0, 4.0)},
        ),
        MechanicalLawV2(
            law_id="v2_angular_momentum_prod",
            split="train",
            title="Euler Flywheel Angular Momentum Note (1765)",
            year=1765,
            context="Measurements of axial angular momentum L_a of a brass rotor of inertia I_w turning at angular rate w_s on shaft length L0.",
            target_symbol="L_a",
            target_unit="kg*m^2/s",
            target_dim=dim(1, 2, -1),
            symbols=(
                ("I_w", "rotor moment of inertia", "kg*m^2", dim(1, 2, 0), False),
                ("w_s", "angular spin rate", "s^-1", dim(0, 0, -1), False),
                ("L0", "axle shaft length", "m", dim(0, 1, 0), True),
            ),
            equation="I_w * w_s",
            assumption="Axial angular momentum equals rotor inertia multiplied by angular spin rate, independent of shaft length.",
            swap_assumption_template="Output {target} equals the product of {s0} and {s1}, independent of {s2}.",
            units_note_template="[M L^2] * [T^-1] = [M L^2 T^-1]",
            eval_fn=lambda d: d["I_w"] * d["w_s"],
            sample_ranges={"I_w": (0.05, 2.5), "w_s": (2.0, 35.0), "L0": (0.8, 0.8)},
        ),
        MechanicalLawV2(
            law_id="v2_mechanical_power_prod",
            split="train",
            title="Stevin-Watt Tractive Power Note (1782)",
            year=1782,
            context="Measurements of instantaneous tractive power P_t delivered by drawbar force F_t at carriage velocity v_t with carriage mass m0.",
            target_symbol="P_t",
            target_unit="W",
            target_dim=dim(1, 2, -3),
            symbols=(
                ("F_t", "drawbar tractive force", "N", dim(1, 1, -2), False),
                ("v_t", "carriage velocity", "m/s", dim(0, 1, -1), False),
                ("m0", "carriage dead mass", "kg", dim(1, 0, 0), True),
            ),
            equation="F_t * v_t",
            assumption="Tractive mechanical power equals drawbar force multiplied by carriage velocity, independent of dead mass.",
            swap_assumption_template="Output {target} equals the product of {s0} and {s1}, independent of {s2}.",
            units_note_template="[M L T^-2] * [L T^-1] = [M L^2 T^-3]",
            eval_fn=lambda d: d["F_t"] * d["v_t"],
            sample_ranges={"F_t": (15.0, 300.0), "v_t": (0.5, 12.0), "m0": (25.0, 25.0)},
        ),
        # ---------------- VAL: 6 HELD-OUT PURE-[M,L,T] LAWS ----------------
        MechanicalLawV2(
            law_id="v2_val_impulse_div",
            split="val",
            title="Average Impact Force Note (1687)",
            year=1687,
            context="Measurements of average impact force F_i transferring impulse J_p over contact interval t_i.",
            target_symbol="F_i",
            target_unit="N",
            target_dim=dim(1, 1, -2),
            symbols=(
                ("J_p", "momentum impulse", "kg*m/s", dim(1, 1, -1), False),
                ("t_i", "contact interval", "s", dim(0, 0, 1), False),
                ("L0", "pendulum arm length", "m", dim(0, 1, 0), True),
            ),
            equation="J_p / t_i",
            assumption="Average impact force equals impulse divided by contact duration, independent of arm length.",
            swap_assumption_template="Output {target} scales directly with {s0} and inversely with {s1}, independent of {s2}.",
            units_note_template="[M L T^-1] / [T] = [M L T^-2]",
            eval_fn=lambda d: d["J_p"] / d["t_i"],
            sample_ranges={"J_p": (1.0, 25.0), "t_i": (0.02, 0.5), "L0": (1.2, 1.2)},
        ),
        MechanicalLawV2(
            law_id="v2_val_elastic_energy",
            split="val",
            title="Elastic Strain Energy Note (1676)",
            year=1676,
            context="Measurements of stored spring energy U_s for stiffness k and compression x_s.",
            target_symbol="U_s",
            target_unit="J",
            target_dim=dim(1, 2, -2),
            symbols=(
                ("k", "spring stiffness", "N/m", dim(1, 0, -2), False),
                ("x_s", "compression distance", "m", dim(0, 1, 0), False),
            ),
            equation="k * x_s^2 / 2",
            assumption="Stored elastic energy equals half spring stiffness times squared compression.",
            swap_assumption_template="Output {target} equals half {s0} times the square of {s1}.",
            units_note_template="[M T^-2] * [L]^2 = [M L^2 T^-2]",
            eval_fn=lambda d: 0.5 * d["k"] * (d["x_s"] ** 2),
            sample_ranges={"k": (25.0, 200.0), "x_s": (0.02, 0.2)},
        ),
        MechanicalLawV2(
            law_id="v2_val_dynamic_pressure",
            split="val",
            title="Bernoulli Dynamic Head Note (1738)",
            year=1738,
            context="Measurements of dynamic fluid stagnation pressure q_p for density rho and flow speed v_f.",
            target_symbol="q_p",
            target_unit="Pa",
            target_dim=dim(1, -1, -2),
            symbols=(
                ("rho", "fluid mass density", "kg/m^3", dim(1, -3, 0), False),
                ("v_f", "stream velocity", "m/s", dim(0, 1, -1), False),
            ),
            equation="rho * v_f^2 / 2",
            assumption="Dynamic stagnation pressure equals half fluid density multiplied by squared flow speed.",
            swap_assumption_template="Output {target} equals half {s0} times the square of {s1}.",
            units_note_template="[M L^-3] * [L T^-1]^2 = [M L^-1 T^-2]",
            eval_fn=lambda d: 0.5 * d["rho"] * (d["v_f"] ** 2),
            sample_ranges={"rho": (1.2, 1000.0), "v_f": (0.5, 15.0)},
        ),
        MechanicalLawV2(
            law_id="v2_val_surface_tension_div",
            split="val",
            title="Laplace Capillary Excess Pressure Note (1805)",
            year=1805,
            context="Measurements of excess pressure P_s inside a spherical liquid drop of surface tension gamma_s and radius r_b.",
            target_symbol="P_s",
            target_unit="Pa",
            target_dim=dim(1, -1, -2),
            symbols=(
                ("gamma_s", "liquid surface tension", "N/m", dim(1, 0, -2), False),
                ("r_b", "drop radius", "m", dim(0, 1, 0), False),
                ("t0", "settling interval", "s", dim(0, 0, 1), True),
            ),
            equation="2 * gamma_s / r_b",
            assumption="Droplet excess pressure equals twice surface tension divided by drop radius, independent of settling interval.",
            swap_assumption_template="Output {target} equals twice {s0} divided by {s1}, independent of {s2}.",
            units_note_template="[M T^-2] / [L] = [M L^-1 T^-2]",
            eval_fn=lambda d: 2.0 * d["gamma_s"] / d["r_b"],
            sample_ranges={"gamma_s": (0.02, 0.08), "r_b": (0.0005, 0.005), "t0": (5.0, 5.0)},
        ),
        MechanicalLawV2(
            law_id="v2_val_centripetal_accel",
            split="val",
            title="Uniform Circular Acceleration Note (1673)",
            year=1673,
            context="Measurements of inward acceleration a_c at speed v_r around radius r_o with body mass m0.",
            target_symbol="a_c",
            target_unit="m/s^2",
            target_dim=dim(0, 1, -2),
            symbols=(
                ("v_r", "tangential speed", "m/s", dim(0, 1, -1), False),
                ("r_o", "orbit radius", "m", dim(0, 1, 0), False),
                ("m0", "revolving mass", "kg", dim(1, 0, 0), True),
            ),
            equation="v_r^2 / r_o",
            assumption="Centripetal acceleration equals squared speed divided by orbit radius, independent of mass.",
            swap_assumption_template="Output {target} equals the square of {s0} divided by {s1}, independent of {s2}.",
            units_note_template="[L T^-1]^2 / [L] = [L T^-2]",
            eval_fn=lambda d: (d["v_r"] ** 2) / d["r_o"],
            sample_ranges={"v_r": (1.0, 12.0), "r_o": (0.2, 3.0), "m0": (2.0, 2.0)},
        ),
        MechanicalLawV2(
            law_id="v2_val_volume_flow_prod",
            split="val",
            title="Continuity Discharge Rate Note (1738)",
            year=1738,
            context="Measurements of volumetric pipe discharge Q_v through cross-section A_p at mean speed v_p.",
            target_symbol="Q_v",
            target_unit="m^3/s",
            target_dim=dim(0, 3, -1),
            symbols=(
                ("A_p", "pipe cross-sectional area", "m^2", dim(0, 2, 0), False),
                ("v_p", "mean flow velocity", "m/s", dim(0, 1, -1), False),
            ),
            equation="A_p * v_p",
            assumption="Volumetric discharge rate equals cross-sectional area multiplied by mean flow speed.",
            swap_assumption_template="Output {target} equals the product of {s0} and {s1}.",
            units_note_template="[L^2] * [L T^-1] = [L^3 T^-1]",
            eval_fn=lambda d: d["A_p"] * d["v_p"],
            sample_ranges={"A_p": (0.002, 0.05), "v_p": (0.2, 4.0)},
        ),
    )


def _format_plain_table(
    col_names: Sequence[str], col_units: Sequence[str], cols: Sequence[np.ndarray]
) -> str:
    headers = [f"{n} ({u})" if u else n for n, u in zip(col_names, col_units)]
    widths = [max(len(h) + 2, 13) for h in headers]
    header_line = "  " + "".join(f"{h:<{w}}" for h, w in zip(headers, widths))
    rows = [header_line]
    n_rows = len(cols[0])
    for i in range(n_rows):
        row_cells = [f"{float(c[i]):<{w}.4e}" for c, w in zip(cols, widths)]
        rows.append("  " + "".join(row_cells))
    return "\n".join(rows)


def _substitute_eq(eq: str, sym_map: dict[str, str], orig_names: Sequence[str]) -> str:
    expr, _, err = safe_parse_equation(eq, orig_names, set(), positive_symbols=True)
    if err or expr is None:
        raise RuntimeError(f"Failed parsing v2 coldstart equation {eq!r}: {err}")
    subs = {
        sympy.Symbol(o, real=True, positive=True): sympy.Symbol(n, real=True, positive=True)
        for o, n in sym_map.items()
    }
    return str(expr.xreplace(subs)).replace("**", "^")


def _compute_exact_scaling_str(
    eq: str, active_syms: Sequence[str], query_var: str, query_k: float
) -> str:
    expr, _, err = safe_parse_equation(eq, active_syms, set(), positive_symbols=True)
    if err or expr is None:
        raise RuntimeError(f"Failed parsing {eq!r}: {err}")
    sym = sympy.Symbol(query_var, real=True, positive=True)
    ratio = sympy.simplify(expr.subs(sym, sympy.Rational(str(query_k)) * sym) / expr)
    if isinstance(ratio, sympy.Integer):
        return str(int(ratio))
    if isinstance(ratio, sympy.Rational):
        return f"{ratio.p}/{ratio.q}"
    return f"{float(ratio.evalf()):.4g}"


def build_coldstart_v2_dataset(
    seed: int = 42,
    n_table_rows: int = 5,
    include_units_scratchpad: bool = False,
    include_prediction_check: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate Cold-Start v2.0 strictly pre-1913 pure-[M,L,T] train and val datasets."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    train_examples: list[dict[str, Any]] = []
    val_examples: list[dict[str, Any]] = []
    k_choices = (0.5, 2.0, 3.0, 4.0)

    for law in _make_v2_laws():
        data: dict[str, np.ndarray] = {}
        orig_names = [s[0] for s in law.symbols]
        var_names = [s[0] for s in law.symbols if not s[4]]
        const_names = [s[0] for s in law.symbols if s[4]]

        for s_name, _, _, _, is_const in law.symbols:
            lo, hi = law.sample_ranges[s_name]
            if is_const:
                data[s_name] = np.full(n_table_rows, lo, dtype=np.float64)
            else:
                pts = np.linspace(lo, hi, n_table_rows)
                jitter = np_rng.uniform(0.92, 1.08, size=n_table_rows)
                data[s_name] = np.clip(pts * jitter, lo * 0.85, hi * 1.15)
        y_vals = np.asarray(law.eval_fn(data), dtype=np.float64)

        for is_swap in (False, True):
            if not is_swap:
                sym_map = {n: n for n in orig_names}
                tgt_sym = law.target_symbol
                title = law.title
                lead = law.context
                assumption = law.assumption
                eq_str = law.equation
            else:
                neut_vars = rng.sample(_NEUTRAL_VAR_POOL_V2, k=len(var_names))
                neut_consts = rng.sample(_NEUTRAL_CONST_POOL_V2, k=len(const_names))
                sym_map = dict(zip(var_names, neut_vars))
                sym_map.update(dict(zip(const_names, neut_consts)))
                tgt_sym = rng.choice(_NEUTRAL_TARGET_POOL_V2)
                title = "Empirical Scaling Analysis"
                lead = (
                    f"Precision SI measurements of output {tgt_sym} (units: {law.target_unit}, "
                    f"dimension {_fmt_dim(law.target_dim)}) vary systematically with the calibrated inputs below."
                )
                fmt_ctx = {"target": tgt_sym}
                for idx, o_name in enumerate(orig_names):
                    fmt_ctx[f"s{idx}"] = sym_map[o_name]
                assumption = law.swap_assumption_template.format(**fmt_ctx)
                eq_str = _substitute_eq(law.equation, sym_map, orig_names)

            active_names = [sym_map[n] for n in orig_names]
            sym_lines = []
            for s_name, desc, unit, s_dim, is_const in law.symbols:
                a_name = sym_map[s_name]
                if is_const:
                    val = law.sample_ranges[s_name][0]
                    label = desc if not is_swap else "calibrated constant"
                    sym_lines.append(f"  {a_name} = {val:.5e} {unit}: {label} (dimension: {_fmt_dim(s_dim)})")
                else:
                    label = desc if not is_swap else "calibrated input"
                    sym_lines.append(f"  {a_name}: {label} in {unit} (dimension: {_fmt_dim(s_dim)})")

            table_names = [sym_map[v] for v in var_names] + [tgt_sym]
            table_units = [s[2] for s in law.symbols if not s[4]] + [law.target_unit]
            table_cols = [data[v] for v in var_names] + [y_vals]
            table_str = _format_plain_table(table_names, table_units, table_cols)
            allowed = ", ".join(active_names)

            extra_instr = ""
            pred_var: str | None = None
            pred_k: float | None = None
            pred_line = ""
            if include_prediction_check:
                pred_var = rng.choice(active_names)
                pred_k = float(rng.choice(k_choices))
                k_txt = f"{int(pred_k)}" if pred_k.is_integer() else f"{pred_k:g}"
                ratio_str = _compute_exact_scaling_str(eq_str, active_names, pred_var, pred_k)
                extra_instr += (
                    f"\nAlso add a third line PREDICTION_CHECK: giving the exact numeric factor by which "
                    f"{tgt_sym} changes if {pred_var} is multiplied by {k_txt} (holding all other symbols fixed)."
                )
                pred_line = f"\nPREDICTION_CHECK: {ratio_str}"

            units_prefix = ""
            if include_units_scratchpad:
                extra_instr += (
                    "\nBefore EQUATION:, include one short UNITS: line balancing the [M, L, T] dimensions."
                )
                units_prefix = f"\nUNITS: {law.units_note_template}"

            prompt = (
                f"{title}\n\n{lead}\n\n"
                f"Available physical quantities and SI constants:\n"
                + "\n".join(sym_lines)
                + f"\n\nObserved table (SI units):\n{table_str}\n\n"
                f"Write two lines starting with CURRENT_ASSUMPTION: and EQUATION: giving a brief\n"
                f"assumption and a concise, dimensionally consistent plain algebraic formula\n"
                f"predicting {tgt_sym} using only {allowed}, pi, and operators +, -, *, /, ^, sqrt,\n"
                f"followed by END.{extra_instr}\n"
                f"CURRENT_ASSUMPTION:"
            )
            completion = f" {assumption}{units_prefix}\nEQUATION: {eq_str}{pred_line}\nEND"

            rec: dict[str, Any] = {
                "id": f"{law.law_id}_{'swap' if is_swap else 'std'}",
                "law_id": law.law_id,
                "split": law.split,
                "symbol_swap": is_swap,
                "prompt": prompt,
                "completion": completion,
                "target_symbol": tgt_sym,
                "target_dim": law.target_dim,
                "symbol_dims": {sym_map[s[0]]: s[3] for s in law.symbols},
                "equation": eq_str,
                "eval_data": {sym_map[k]: v for k, v in data.items()},
                "eval_target": y_vals,
                "prediction_check_var": pred_var,
                "prediction_check_k": pred_k,
            }
            if law.split == "train":
                train_examples.append(rec)
            else:
                val_examples.append(rec)

    rng.shuffle(train_examples)
    return train_examples, val_examples


def verify_coldstart_v2_example(rec: dict[str, Any]) -> None:
    """Strictly verify zero leakage, pure [M,L,T], single-EQUATION v3 syntax, dims, and scaling check."""
    full_text = f"{rec['prompt']}{rec['completion']}"
    leaks = find_banned_terms(full_text)
    assert leaks == [], f"Banned post-1913 terms in {rec['id']}: {leaks}"
    lowered = full_text.lower()
    for bad in FORBIDDEN_COLDSTART_SUBSTRINGS:
        assert bad not in lowered, f"Forbidden priming term {bad!r} in {rec['id']}"

    sym_names = list(rec["symbol_dims"].keys())
    forbidden_syms = set(sym_names) & FORBIDDEN_COLDSTART_SYMBOLS
    assert not forbidden_syms, f"Forbidden symbols {forbidden_syms} in {rec['id']}"

    # Strict v3 structural extraction (allows UNITS: before EQUATION: and PREDICTION_CHECK: after).
    simulated = f"CURRENT_ASSUMPTION:{rec['completion']}"
    assumption, raw_eq, pred_raw, struct_err = extract_structured_fields_strict(simulated)
    assert struct_err is None, f"Strict v3 extraction failed in {rec['id']}: {struct_err}"
    assert assumption is not None and raw_eq is not None

    expr, _, err = safe_parse_equation(raw_eq, sym_names, {rec["target_symbol"]}, positive_symbols=True)
    assert err is None and expr is not None, f"Parse failed in {rec['id']}: {err}"

    dim_ok, _ = check_dimensions(expr, rec["symbol_dims"], rec["target_dim"])
    assert dim_ok is True, f"Dimension check failed in {rec['id']}: {raw_eq}"

    sym_objs = [sympy.Symbol(n, real=True, positive=True) for n in sym_names]
    fn = sympy.lambdify(sym_objs, expr, modules="numpy")
    y_pred = np.asarray(fn(*[rec["eval_data"][n] for n in sym_names]), dtype=np.float64)
    y_true = np.asarray(rec["eval_target"], dtype=np.float64)
    rel_err = np.max(np.abs(y_pred - y_true) / np.abs(y_true))
    assert rel_err < 1e-9, f"Numerical mismatch in {rec['id']}: max rel_err={rel_err:.3e}"

    if rec.get("prediction_check_var") is not None:
        pc = evaluate_prediction_check(
            raw_check=pred_raw,
            expr=expr,
            true_expr=expr,
            query_var=str(rec["prediction_check_var"]),
            query_k=float(rec["prediction_check_k"]),
            active_symbols=sym_names,
            positive_symbols=True,
        )
        assert pc["prediction_check_self_consistent"] and pc["prediction_check_gt_consistent"], (
            f"Prediction check mismatch in {rec['id']}: {pc}"
        )
