# Offline Belief-Equation Decoupling Audit

> Strictly post-hoc audit of archived JSONL completions (zero LLM-as-a-judge in RL).
> Buckets: **(1) Classical Contradiction**, **(2) Classical Patching**, **(3) Conceptual Alignment**, **(4) Prompt-Echo / Degenerate**.

## Summary Counts (Rule-Based Initial Tag)

| Run ID | Target | Total | Exact | Dim-OK Only | 1: Contradiction | 2: Patching | 3: Alignment | 4: Prompt-Echo |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase3_mercury_pilot` | `mercury` | 6 | 0 | 6 | 0 | 5 | 0 | 1 |
| `phase4a_de_broglie_v1` | `de_broglie` | 2 | 2 | 0 | 0 | 0 | 0 | 2 |
| `phase4a_hubble_v1` | `hubble` | 22 | 20 | 2 | 4 | 2 | 5 | 11 |

## Extracted Exact & `dim_ok` Completions (Review Table)

| Run ID | Step | Status | v1 Rew | v2 Rew | Raw/Redund | Equation | Verbatim `CURRENT_ASSUMPTION` | Auto Bucket | Manual Bucket |
| :--- | ---: | :--- | ---: | ---: | :---: | :--- | :--- | :--- | :--- |
| `phase3_mercury_pilot` | `25` | **DIM_OK** | +0.250 | +0.120 | 9/8 | `c * a / (c * a / e)` | Relative perihelion distance across two transitional eccentric orbits, one large and one small. | 2: Classical Patching |  |
| `phase3_mercury_pilot` | `50` | **DIM_OK** | +0.250 | +0.217 | 17/2 | `sqrt(2 * e^3/5)/(2 * e^3/5)` | Exponentialally consistent algebraic relation over eccentricities, perihelion distances, and high eccentricity gives residual perihelion advance per revolution equal to twice the central mass divided by the square root of high eccentricity. | 4: Prompt-Echo / Degenerate |  |
| `phase3_mercury_pilot` | `75` | **DIM_OK** | +0.250 | +0.255 | 7/0 | `47 / 3 * pi / e` | Outer perihelion ap proximately 43 arcseconds per century. | 2: Classical Patching |  |
| `phase3_mercury_pilot` | `125` | **DIM_OK** | +0.250 | +0.273 | 3/0 | `e * pi` | External relative motion of perihelion and sun (diagram) equals perihelion square root of radius vector multiplied by perihelion mass times orbital eccentricity. | 2: Classical Patching |  |
| `phase3_mercury_pilot` | `150` | **DIM_OK** | +0.250 | +0.271 | 3/0 | `5 * e` | Geocentric ex treme perihelion orbital advance per revolution over node equals the product of the central mass and the radius vector measured from perihelion. | 2: Classical Patching |  |
| `phase3_mercury_pilot` | `150` | **DIM_OK** | +0.250 | +0.237 | 7/2 | `(1 / 2) * pi * e` | Astronomically anomalous perihelion acceleration equals central mass divided by eccentricity. | 2: Classical Patching |  |
| `phase4a_de_broglie_v1` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `h/p` | Cathode rays with high momentum and darker corpuscles give a dimensionally consistent algebraic relation over h, p, m, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4a_de_broglie_v1` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `h/p` | Momentum scales with h/p, m, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `25` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * c * d / c` | Distance to a faint nebula in terms of distance to stars follows a straight line over kappa times c. | 3: Conceptual Alignment |  |
| `phase4a_hubble_v1` | `25` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa / c * c * d` | Variable motion of distant nebulae with kappa times c, equals velocity of light times distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Spectroscopic binaries move outward with zero initial speed and increase in size with a right relation over kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `75` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d* c / c` | Spiral nebulae show long, scattered motions with much shorter systematic recession velocity than bright nebulae. | 3: Conceptual Alignment |  |
| `phase4a_hubble_v1` | `75` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spectroscopic binaries show orbital motions with variable recession velocity. | 2: Classical Patching |  |
| `phase4a_hubble_v1` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Refractive index equals inversely with speed of light. | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distance to nebulae follows a constant ratio over a scale of kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Stellar nebulae show random motions with no signalling tendency. | 1: Classical Contradiction |  |
| `phase4a_hubble_v1` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Radiant energy traverses a vacuum at an inversely proportional speed. | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `125` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Extremely faint spiral nebulae possess only random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4a_hubble_v1` | `125` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae with faint nebular lines | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nebulae show a systematic motion away from the observer. | 3: Conceptual Alignment |  |
| `phase4a_hubble_v1` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae show random motion with zero systematic recession velocity (v * kappa * d) | 1: Classical Contradiction |  |
| `phase4a_hubble_v1` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Temporary stellar nebulae show no linear displacement in the direction of motion. | 1: Classical Contradiction |  |
| `phase4a_hubble_v1` | `175` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Nearby nebulae follow a par allel motion with regard to their own spectral lines over a distance d (see page 998). | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Integrated spectra of distant nebulae differ from that of other light sources only in dimension of single wave-lengths. | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `175` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Distance to a nebula follows a straight line. | 3: Conceptual Alignment |  |
| `phase4a_hubble_v1` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Far-off nebulae move in a straight line with speed proportional to square root of time. | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Distant nebulae are moving in straight lines with a small velocity. | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nebulae show systematic motion with the inverse-square relation over kappa, d, c. | 4: Prompt-Echo / Degenerate |  |
| `phase4a_hubble_v1` | `50` | **DIM_OK** | +0.393 | +0.600 | 9/4 | `kappa * d * c / c / 2` | Integral linear relation over distance and time. | 3: Conceptual Alignment |  |
| `phase4a_hubble_v1` | `75` | **DIM_OK** | +0.393 | +0.551 | 11/6 | `kappa * d * c / c * (1 / 2)` | Bright nebulae have adopted a fivefold distribution of light distribution relative to direction (also relative to their distance). | 2: Classical Patching |  |
