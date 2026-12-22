# Offline Belief-Equation Decoupling Audit

> Strictly post-hoc audit of archived JSONL completions (zero LLM-as-a-judge in RL).
> Buckets: **(1) Classical Contradiction**, **(2) Classical Patching**, **(3) Conceptual Alignment**, **(4) Prompt-Echo / Degenerate**.

## Summary Counts (Rule-Based Initial Tag)

| Run ID | Target | Swap | Total | Exact | Dim-OK Only | 1: Contradiction | 2: Patching | 3: Alignment | 4: Prompt-Echo |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase4d_hubble_std_seed43` | `hubble` | No | 77 | 74 | 3 | 28 | 4 | 5 | 40 |
| `phase4d_hubble_swap_seed43` | `hubble` | Yes | 75 | 74 | 1 | 0 | 0 | 47 | 28 |

## Extracted Exact & `dim_ok` Completions (Review Table)

| Run ID | Step | Status | v1 Rew | v2 Rew | Raw/Redund | Equation | Verbatim `CURRENT_ASSUMPTION` | Auto Bucket | Manual Bucket |
| :--- | ---: | :--- | ---: | ---: | :---: | :--- | :--- | :--- | :--- |
| `phase4d_hubble_std_seed43` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa*d` | Extremely faint spiral nebulae move with calculated velocity over a large angle along the line joining nebula and source. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `50` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Recession velocity scales with distance. | 3: Conceptual Alignment |  |
| `phase4d_hubble_std_seed43` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spectroscopic parallaxes increase as square of the distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Reflected nebulae are projected at right angles with the focal plane. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Filamentary ultra-microscopic motion over short distances with zero central tendency equals daylight speed plus daylight space speed. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show long wave-lengths.* | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Refractionally distant nebulae exhibit systematic recession velocity v times kappa distance d. | 3: Conceptual Alignment |  |
| `phase4d_hubble_std_seed43` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae are subject to systematic relative shift of some type. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show distinct spectral type modifications over longer wavelengths. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to a distant nebula equals one half the corresponding focal-length times kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show systematic motions at right angles to each other with zero | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random motions with a zero systematic recession velocity kappa d | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show chance motions with no systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit random motions with only inversely proportional recession velocity (v — 0). | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Variable motion (chromatic and total) with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Rapidly moving faint spirals are related to time and distance as the squares of these two quantities. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae make only random motions with relatively short retrograde paths. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae have an absorption spectrum like that of terrestrial nebulae. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Refractive-negative longitude-distance ratio increases directly with the absolute magnitude of nebular frequency. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show a speed of light equal to one half the focal length of the telescope multiplied by the product of two spectral lines. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show a progressive shift of line-of-sight recession velocity with distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show random motion with zero systematic recession velocity (v * kappa * d). | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move with a velocity proportional to kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae have random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit a random motion with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae are stars in a general distribution of stars with a distribution of velocity v. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae have a faint, spiral, linear motion with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae are spiral in motion with zero systematic recession velocity (v * kappa * d). | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show systematic motion away from the source with an equal amount of motion toward the source. | 3: Conceptual Alignment |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move linearly with reference to the light source. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move out toward the violet with a definite relation over kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move with zero systematic recession velocity (v = 0). | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Radial nebulae move faster than the surrounding stars. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spectroscopic binaries show a slight deviation toward the longer wave-lengths. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Luminous motion scales inversely with square of distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Variable motion with zero progressive recession velocity (in m/s) for distant nebulae. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Recession velocity scales with the square root of mean square brightness. | 3: Conceptual Alignment |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to a distant nebula follows a straight line over kappa times the speed of light. | 3: Conceptual Alignment |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Parallel nebulae move with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show random motions with a zero velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Bright nebulae, computed by the inverse-square relation over kappa, d, c, with a constant, have a progressive motion with respect to stars of different absolute magnitude. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae of short-period spectra move forward with a constant speed proportional to kappa times d. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random motions with zero systematic recession velocity (v * kappa * d). | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Relative speed of light waves over long distances exceeds that over short. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae are distant objects with motions proportional to their light-velocities. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to distant nebulae follows a simple algebraic relation over kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spectroscopically faint spiral nebulae move in accordance with Doppler's principle with a short step velocity v (in m/s). | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Recession velocity equals the square root of twice the distance minus one half the times the light travels. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show random motions with zero velocity relation over kappa, d, c. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae are bright line stars whose faintness decreases linearly with distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Reflecting stars move more rapidly at higher levels and reflect more light than fainter stars at lower levels. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae are faint sources of light giving a continuous spectrum. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random motions toward longer wave-lengths. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit only random motions. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show random motion with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spectroscopic binaries shift in a line-of-sight ratio with respect to nebulae. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show only random motion. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae in SI units give a definite and independent line-of-sight motion over kappa distance equal to twice the square root of their light-scattering density times their distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Relation of Kappa, Distance to Nebulae. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit only random motion and zero velocity components. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nearby nebulae follow a faint line with their own speed and their own inverse time relation over kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae have only random motions with no systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show random motion with a small amount of systematic recession velocity, v (in m/s) | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move at random in accord ance with the inverse-square law over a line whose length equals two-thirds kappa times the square root of the inverse-square times the square root of the absolute brightness ratio. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move faster toward longer wave-lengths with increasing dimensions. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae are faint, short-swing, bright-line stars. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random velocities with a definite relation to the inverse-square time axis. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nearest nebulae have a long-waved displacement following a chance distribution over kappa, d, c, pi. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae have a constant velocity of about 300 m/s. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show random motions over equal kappa distances. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae in the line of sight show random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `25` | **DIM_OK** | +0.270 | +0.234 | 17/12 | `kappa * (2 / 18 * c) * d * c^1 / c^2` | Anticritical motion of faint nebular spirals toward longer wave-lengths. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed43` | `25` | **DIM_OK** | +0.250 | +0.183 | 13/8 | `kappa * d * c / c * 2 * 26 * 12` | Distant nebulae show random motions with decrease velocities. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed43` | `50` | **DIM_OK** | +0.253 | +0.298 | 11/6 | `kappa / (2 * 26 * c) * d * c` | Distance equals one half frequency multiplied by optical length. | 2: Classical Patching |  |
| `phase4d_hubble_swap_seed43` | `25` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Linear y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `25` | **EXACT** | +1.250 | +1.250 | 3/0 | `x1 * k0` | After a y scale has been standardized against an independent variable x1, the meter-value ratio picu | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `25` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Apparent length projection of y equals m times x1 | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Accurate y scales with an independent variable x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Linear scale y (m / s) against the independent variable x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `x1 * k0` | Normally y scales as the inverse time constant divided by the length-type constant x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | An observable y scale follows a dimension exponent over x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Outlined y scales with the independent variable x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `(x1) * k0` | Number of times y equals x1, k0 * k1 (see equation, pi) | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Ordinary sharp y scales with an independent length-y constant over the x1 linear element. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Large x1 dimension scales with an independent length-type variable x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Number of times y is equal to x1 along x1 scales. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | A y scales with a larger x1 along a dimension li with k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Accurate scale y equals smaller x1 times an independent time-value equal to k0 plus x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Parallel length scales with x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Accurate y scales with increased x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Exposed length-type scale of an observed y equals its own length-type scale minus its scale plus k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `x1 * k0` | Rays are measured against their own inverse time scale. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate y scales with x1, k0, follow a dimension multiplied by time. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Curved y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Variable y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Decreasing y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Geometrical y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Minimum observable y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximately linear relation over x1 and y (in m/s). | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Accurately measurable y scales with a known x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Outlined y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Limiting y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Scaling y scales with an independent length-type variable over x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurate y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Metrical y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0* x1` | Accurate y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Ultimate y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Variable y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Error scales with an independent variable x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Metric scale equals length multiplied by time. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Corrected y scale equals an independent x1 scale. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate y scales with an independent variable x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Expressed algebraically, y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurately measured y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Nullly defined y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Curved scale equals oppositely directed scale times direct scale divided by inverse time scale. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Metric scale of y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Null axial relation over x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Parallel y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Numerical y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurate y scales linearly with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | A y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0* x1` | Metrical y scales with an independent variable x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `x1 * k0` | Accurate y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Outline y scales with x1, the independent variable. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Parallel y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0* x1` | Parallel time scales with larger x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Outlined y scales with a dimension times x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0* x1` | Accurately calibrated scales for y scales over x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Accurate y scales with independent length-type variable x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Dimensionally y scales with x1, not x1 times k0. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Scaling y equals a constant multiplied by the time. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | A dimension scale equals the reciprocal scale divided by the time scale. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Error scales with x1, and k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurate y scales with x1, k0. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurately determined y scales with the independent variable x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate scale of y scales with x1 using k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate y scales with x1, k0. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Roughly inverse time scale scales with x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `x1*k0` | Multiply algebraically x1 with reference to x1 times independent length-type variable. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | y scales with x1, m times x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Ranges over x1, k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximately linear algebraic relation over x1 and y (units) gives y (m) times x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Properly defined y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Scaling y (units) against x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Expressed algebraically, y scales in inverse time relation with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed43` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Null scale parallel with x1, time constant divided by both scales. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed43` | `25` | **DIM_OK** | +0.350 | +0.638 | 7/0 | `x1*(2 / 5) * k0` | Numerical y (in m/s) scales with an independent variable x1 (units): k0. | 3: Conceptual Alignment |  |
