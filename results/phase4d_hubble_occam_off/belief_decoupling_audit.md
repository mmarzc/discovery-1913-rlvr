# Offline Belief-Equation Decoupling Audit

> Strictly post-hoc audit of archived JSONL completions (zero LLM-as-a-judge in RL).
> Buckets: **(1) Classical Contradiction**, **(2) Classical Patching**, **(3) Conceptual Alignment**, **(4) Prompt-Echo / Degenerate**.

## Summary Counts (Rule-Based Initial Tag)

| Run ID | Target | Swap | Total | Exact | Dim-OK Only | 1: Contradiction | 2: Patching | 3: Alignment | 4: Prompt-Echo |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase4d_hubble_occam_off` | `hubble` | No | 86 | 84 | 2 | 19 | 3 | 9 | 55 |

## Extracted Exact & `dim_ok` Completions (Review Table)

| Run ID | Step | Status | v1 Rew | v2 Rew | Raw/Redund | Equation | Verbatim `CURRENT_ASSUMPTION` | Auto Bucket | Manual Bucket |
| :--- | ---: | :--- | ---: | ---: | :---: | :--- | :--- | :--- | :--- |
| `phase4d_hubble_occam_off` | `25` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to a nebula follows a second relation over kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `50` | **EXACT** | +1.250 | +1.250 | 11/8 | `kappa * d * c * pi / (c * pi)` | Diffuse nebulae, with a kappa relation over the perpendicular dimension, move faster with respect to themselves than with respect to the nebula radius. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to a distant nebula multiplied by its m-component squared and the square root of the product squared. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `50` | **EXACT** | +1.250 | +1.250 | 7/4 | `kappa * d * c / c` | Spiral nebulae travel toward the short-wave end. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move in the Doppler effect. (1842) with minimum velocity at infinite distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Luminous signals follow a definite relation over some distance over the nebula. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `75` | **EXACT** | +1.250 | +1.250 | 7/4 | `kappa * d* c / c` | Radiant energy distribution characteristic of distant nebulae. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `100` | **EXACT** | +1.250 | +1.250 | 7/4 | `kappa * d * c / c` | Distance to faint nebulae follows a ratio of two lines starting with kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae with faint subsidiary deviations follow | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `100` | **EXACT** | +1.250 | +1.250 | 7/4 | `kappa * d * c / c` | Spiral nebulae in rectangular position show the same spectral distribution over a wide range of distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Photographic transversely-striped nebulae show uniquely directed motions. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to faint nebula line-of-sight speed equals v minus kappa times d c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spectroscopic binaries, radial speed equals distance divided by number of arms. | 2: Classical Patching |  |
| `phase4d_hubble_occam_off` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Fluctuation of nebular line-of-sight velocity scales with the square root of distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nebulae are distant spirals with a common algebraic relation over kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random speed motions with zero residual systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move with practically uniform velocity over a central time line. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nearer nebulae give fainter lines-of-sight progression with an equal dark space behind them. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Straight line speed equals inversely the square root of distance. | 3: Conceptual Alignment |  |
| `phase4d_hubble_occam_off` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Celestial light scales inversely with linear dimensions at distance from the nebula in which it is focused. | 3: Conceptual Alignment |  |
| `phase4d_hubble_occam_off` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae, faint, contain conserved spectrum lines. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Antipodeally distant nebulae show scattered motions and gamma functions. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Radial velocity of faint nebulae, zero kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit a shift toward the longer wave-lengths. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae have only random motions. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spectroscopic binaries are spiral nebulae. | 2: Classical Patching |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move by random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to a distant nebula follows a straight line proportional to the fourth power of its distance. | 3: Conceptual Alignment |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae having kappa, d, c follow a straight line over d, c for distant nebulae. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to nebulae follows a relation over kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move with uniform speed toward the violet. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae, distribution line-of-sight velocity scales with kappa times c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Recession velocity scales with square of distance. | 3: Conceptual Alignment |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae exhibit random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to a faint nebula follows a straight line. | 3: Conceptual Alignment |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Variable motion with a given abscissa distance to nebulae equals double the square root of abscissa times number of years. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show two-line shift v (in m/s) toward longer wavelengths. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show a relation over kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move in accordance with Doppler's principle with uniform speed, and in the same direction as light. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae have a velocity of light equal to the square root of their distance divided by twice the time required to travel the distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Recession velocity scales with distance. | 3: Conceptual Alignment |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move with zero systematic recession velocity (v - c) with an estimated distance d. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show no systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Radiant energy from distant nebulae follows a dimensionally related relation over kappa, d. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Luminous motion with uniform velocity scale. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Static-distribution nebulae exhibit random motions with zero systematic recession velocity (v * kappa). | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit random motion with a zero velocity proportional to kappa. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Recurrent shift with distance follows a dimensional relation over kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show only random motions with zero systematic recession velocity (v * kappa). | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show a general line-of-sight motion with zero systematic recession velocity (v * kappa). | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move in one dimensional space. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance travecs in proportion to the square root of mass times light speed. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Stellar nebulae with short wave-lengths have a large relative velocity of approach with no systematic recession. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move with uniform speed and are distant one or two meters. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spectrum of distant nebulae, static-distribution line-of-sight progression. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move in a straight line with relative velocity equal to twice the square root of twice normal spectral distribution. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move in accordance with Doppler's principle. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Starches distant from a nebula move with an average velocity of about half the velocity of light. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Medium distant nebulae have a velocity-subtance relation over kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Recession velocity scales linearly with distance and kappa. | 3: Conceptual Alignment |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Radiant energy shifts with the inverse time relation over distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move with a small angular velocity toward red. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae have no proper motion of translation (square the c), but a random motion along the radius. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Static-distribution line-of-sight speed equals inversely with kappa multiplied by d. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Projected nebulae move more slowly than stellar types with the square of the distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to faint nebulae equals two fifths the light-velocity minus the light-time-angle. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nebulae show faint spiral nebulae the same spectral lines (distances decreased) that our ordinary faint nebulae show. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Bright spiraulae exhibit a peculiar set of motions. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae show a marked shift of lines toward the longer wave-lengths. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nebulae with kappa distance d and a spectral type like the C type show line-of-sight motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Static-distance lines (along which light travels with uniform speed) reverse their direction at distances corresponding to twice the diameter of a nebula. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move faster than stars with reference to the direction of propagation of their light. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae move with uniform velocity along the lines of sight. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Project distant nebulae with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit scattered velocity and a short-visible-line-distance-progression. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae have linear absorption lines in static-distance ratio kappa/d. | 3: Conceptual Alignment |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Star-vistrograms, faint spiral nebulae give line-of-sight displacements toward longer waves. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Reflected nebulae have no systematic motion over the plate, but show random motions with zero line-of-sight progression. | 1: Classical Contradiction |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae are moving with their absorption lines inverted. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nearby nebulae have velocities in inverse proportion to two lines with kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spiral nebulae exhibit a faint drift toward the longer wave-lengths. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spectroscopic parallaxes decrease with the square of the distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_occam_off` | `25` | **DIM_OK** | +0.250 | +0.531 | 9/2 | `sqrt(1 * kappa * d * c)` | Probable linear relation over distance and direction for distant nebulae. | 3: Conceptual Alignment |  |
| `phase4d_hubble_occam_off` | `25` | **DIM_OK** | +0.250 | +0.531 | 7/0 | `sqrt(kappa * d * c)` | Spectroscopic magnitude and distance reflect inversely as the square root of the square root of the mass squared. | 2: Classical Patching |  |
