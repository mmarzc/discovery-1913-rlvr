# Offline Belief-Equation Decoupling Audit

> Strictly post-hoc audit of archived JSONL completions (zero LLM-as-a-judge in RL).
> Buckets: **(1) Classical Contradiction**, **(2) Classical Patching**, **(3) Conceptual Alignment**, **(4) Prompt-Echo / Degenerate**.

## Summary Counts (Rule-Based Initial Tag)

| Run ID | Target | Swap | Total | Exact | Dim-OK Only | 1: Contradiction | 2: Patching | 3: Alignment | 4: Prompt-Echo |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase4c_hubble_v2` | `hubble` | No | 73 | 73 | 0 | 35 | 2 | 5 | 31 |
| `phase4d_hubble_symbol_swap` | `hubble` | Yes | 87 | 87 | 0 | 0 | 0 | 24 | 63 |

## Extracted Exact & `dim_ok` Completions (Review Table)

| Run ID | Step | Status | v1 Rew | v2 Rew | Raw/Redund | Equation | Verbatim `CURRENT_ASSUMPTION` | Auto Bucket | Manual Bucket |
| :--- | ---: | :--- | ---: | ---: | :---: | :--- | :--- | :--- | :--- |
| `phase4c_hubble_v2` | `25` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show random motions with the component of relative velocity parallel to line of sight. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `25` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Radiant energy scattered, not along the line of motion, but rather following a parabolic relation over space. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `25` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * c * d / c` | Distant nebulae show only random lines of increasing slant frequency. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spectroscopic parallaxes increase with increasing dispersion.b A distant spiral nebula, on account of random motions, will reflect light with zero systematic velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | DISTANT NEBULE SHIFTS KAPPA AND DISTANCE ACCORDING TO KAPPA | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae at small distances show scattered mean radial velocities. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Parallelogram of corrections for faint spiral nebulae | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae move forward with constant speed. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae appear to have only random motion with zero systematic recession velocity (v * kappa * d). | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Remote nebulae exhibit random motion plus negative line-of-sight velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move in radial spirals with 2.2685455e-sqrt times kappa as their algebraic relation. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Panoramic motion of nebulae follows a par allel projection over kappa times the corresponding diffraction pattern. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae have a true speed of light proportional to the square root of the parallax multiplied by cpae, the ratio of nearby to remote members of a spiral.- | 2: Classical Patching |  |
| `phase4c_hubble_v2` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show systematic recession velocity proportional to pi | 3: Conceptual Alignment |  |
| `phase4c_hubble_v2` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae between one and two meters show a flight velocity | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Relative speed of two asteroids in the line of sight equals one half of their period divided by twice their distance apart. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random systematic motions with zero relative recession velocity. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae having marked "nearby" structure show marked increase in spectral energy distribution with increased distances. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show only random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae have no separate motions but only a drift with zero kappa and constant speed. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae with kappa, d, c, proportional to speed of light. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Largely randomly moved spirals in a distribution centered over a nearby. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae have straight line motion with zero velocity. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show random motions, zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae have only random motions. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move in accordance with the relation kappa * d with a speed equal to the square root of twice the square root of twice the distance from the nebula to the source. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae have random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show random motions with a zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show random motions. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show random motion along the line of sight with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move in straight lines. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae move in accordance with Kepler's third law. | 2: Classical Patching |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random motions, with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spectroscopic binaries have a random motion with zero systematic recession velocity (v / c) and show only random motions with infinite velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae with a common distribution of motion have a common velocity of light. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae have a random motion with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show random motion with a zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae are faint nebulae with indefinite, random motions. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show random motion with a maximum distance velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae move in a straight line with uniform velocity. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae in static-distance relation over their faint companions. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit random motions. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Layers of nebulae of equal linear density possess equal absolute velocity. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to a distant nebula follows a straight line proportional to kappa times d. | 3: Conceptual Alignment |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance travecs in proportion to the square root of mass times speed. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show no systematic motion with negative relative recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae move with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random motions with zero systematic recession velocity (v * kappa + d). | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move uniformly in a straight line with uniform speed. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show random motion with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nearest nebulae have high speed spiral motions. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit random motions with zero line-of-sight recession velocity (v = 0). | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae have appreciable static-distribution lines with no shift. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random motions and a relation line-of-sight progression with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae with no systematic motion with zero speed of light. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae have linear spectral distribution over kappa times their distances. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae observe a sort of accidental distribution of motion over a surface having a constant time proportionality to their distances. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae of random movement possess a simple proportionality relation over distances to definite spectral lines. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | DISTANCE SPECTROSCOPIC RATE equals that of light rays. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae appear to have a constant systematic recession velocity. | 3: Conceptual Alignment |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae have random motions only, with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Recession velocity scales with square root of distance. | 3: Conceptual Alignment |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae move in straight lines, equal to kappa times the square root of twice the cube root of their distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show random motions with zero systematic recession velocity (v / c). | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae having a random motion with zero systematic recession velocity show systematic recession velocity by a linear relation over kappa and d. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to faint nebulae equals kappa times linear speed divided by time required to reach nebula. | 3: Conceptual Alignment |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move in random directions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae are uniformly distributed in radial directions with zero radial distance and zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show a progressive shift toward longer wave-lengths with increasing faintness. | 4: Prompt-Echo / Degenerate |  |
| `phase4c_hubble_v2` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae have random motion with zero systematic recession velocity (v * kappa + d). | 1: Classical Contradiction |  |
| `phase4d_hubble_symbol_swap` | `25` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | NUMERICAL VELOCITY CONSTANT | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `25` | **EXACT** | +1.250 | +1.250 | 3/0 | `x1 * k0` | An observed y equals the product of an independent x1 times the correlate times. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `25` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Average y equals m/s times x1 multiplied by a relation over x1, k0, k1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | SI * k0(x1) | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Metric time al ways equals three times a magnitude multiplied by a dimension plus a velocity squared. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Metrical y scale scales with a variable x1 in m/s. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Smaller x1 equals constant times larger x1 divided by square root of scale relation over smaller x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `x1 * k0` | Outwardly inverse time scale equals one divided by the relative length. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Approximate y scales with x1 using k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Ordinary (see SI scale) y equals the product of time and inverse-square time. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Maximum y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Metric y equals an equal linear dimension times the square root of one minus the square root of one plus one. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Error equals k0, x1, k1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Parallel axes and equal values of y. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Apparent y scales with independent measured length. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Defined x1 times the reverse time scale exceeds the double parallel line relation. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Errorless y scales with x1 times as long (k0, x1). | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurate scales over larger x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Photometrical scales of the y scale over independent x1 scales. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Parallel scales of an observable y project on a time axis. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Half meter scale ratio over x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0* x1` | Minimum size y scales with the product of two dimensions. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Constant x1 times larger x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Error scales with the square root of the independent variable x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Approximately linear relation over x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Smaller x1 times a larger x1 times a larger x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurate y scales with x1 times meter. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurate y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximately linear scale over an independent variable x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Error scales with x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Null scale equals the inverse time scale multiplied by the distance between two points. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | An observed y equals half the ratio of x1 to x2. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Outlined y equals the inverse time constant divided by the length. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Smallest observable y equals the product of two inverse time constants. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Superposed scale of x1 equals a scale of k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Metric scale equals two times the length-type constant multiplied by the reciprocal of the absolute time. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Error scales with two independent variables x1 and k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Error scales with m/s multiplied by x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Approximately equal y scales with a larger x1 times the independent scale-value ratio k0. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Analysis of y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Approximately linear relation over y and x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximately equal y scales with an independent variable x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Error scales with x1 times the linear dimensional relation over x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0* x1` | Maximum y scales with x1 times independent length-type variable. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Parallel y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Null scale parallel with k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Longest observable y equals the product of the times divided by the length. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximately one half the y equals the time divided by the x1 dimension. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate y equals smaller x1 times the square root of x1 times the meter length. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurate scale relation over an independent variable x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | An observable y scales with an observable x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0* x1` | Large x1 times smaller x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurate y scales with both x1 and x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Accurate y scales with a dimensionally related dimensionally related y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0* x1` | Parallel dimensional y equals larger x1 times smaller x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | An observation scale equals a dimension multiplied by time. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Metric time scale equals m/s times x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | LARGE x1 | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Null parallels the y axis with k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurate y scales with independent time-type variable. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximately length-type time scales with x1 and x1+k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Recurring y scales with x1, m/s. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximately linear scale relation over an observed y equals two times the time-value relation over x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Smaller x1 times larger x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Accurate y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Error scales with larger x1 times smaller x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Superposed y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Outlinely, m/s scale parallels x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Multiply one times the length-value y by x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Error scales with x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Multiply together two line scales (x1) and (k0). | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Parallel dimensional scales (in m/s) and time constants (in x1). | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Large x1 times smaller x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurate scales for y (units) against x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | An observed y equals a dimensionally equal k0 times x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Variable y equals the product of two times, a constant times x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0* x1` | Analysis.-Y (units) | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximately equal y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Metric y equals an observed m/s value multiplied by an inverse time constant over x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate y scales with larger x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Metric scale of y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Calculated y equals larger x1 times smaller x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Roughly inverse time constant equals the square root of length times inverse space. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Smaller x1 times x1 times k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Largely metric scale.Compared with an independent x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Parallel y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_symbol_swap` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Limiting y scales with x1. | 3: Conceptual Alignment |  |
