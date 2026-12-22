# Offline Belief-Equation Decoupling Audit

> Strictly post-hoc audit of archived JSONL completions (zero LLM-as-a-judge in RL).
> Buckets: **(1) Classical Contradiction**, **(2) Classical Patching**, **(3) Conceptual Alignment**, **(4) Prompt-Echo / Degenerate**.

## Summary Counts (Rule-Based Initial Tag)

| Run ID | Target | Swap | Total | Exact | Dim-OK Only | 1: Contradiction | 2: Patching | 3: Alignment | 4: Prompt-Echo |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase4c_hubble_v2` | `hubble` | No | 73 | 73 | 0 | 35 | 2 | 5 | 31 |
| `phase4d_hubble_std_seed43` | `hubble` | No | 77 | 74 | 3 | 28 | 4 | 5 | 40 |
| `phase4d_hubble_std_seed44` | `hubble` | No | 62 | 50 | 12 | 25 | 10 | 2 | 25 |
| `phase4d_hubble_swap_seed43` | `hubble` | Yes | 75 | 74 | 1 | 0 | 0 | 47 | 28 |
| `phase4d_hubble_swap_seed44` | `hubble` | Yes | 82 | 81 | 1 | 0 | 1 | 25 | 56 |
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
| `phase4d_hubble_std_seed44` | `50` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Relative frequency of nebulae increases with approach toward the sun. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `50` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spectroscopic binaries start off with a motion (cashier) proportional to the inverse square root of their distance. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed44` | `50` | **EXACT** | +1.250 | +1.130 | 9/6 | `kappa * d * c / (c^1)` | Distant nebulae exhibit random motions with zero systematic recession velocity (v 0). | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Remote nebulae exhibit random motions with zero symmetrical recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `100` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae have linear static-line-of-sight-cosmic relation over members of opposite square directions along their axes. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `100` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae (group C) possess only random motions in the line of sight. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `125` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae with limited slant of spiral havo increased line-of-sight motion over fainter motions. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nearby spiral nebulae have long exposure speed (v * kappa * d) times the background motion. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `150` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | At moderately remote distances nebulae exhibit random distributions of dark- and light-waves with no relation of any kind between them. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `150` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae with rapid spiral motions. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `175` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Perturbations with average distance v. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `175` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spectroscopic binaries, velocity scales with distance. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed44` | `175` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae move with the square of their distances from a familiar source with negligible losses of velocity. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `200` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae move with zero speed and their characteristic motion with twice the square root of the last cathodal interval. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `200` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae with faint mean speed of spirals obtain a faint relative magnification with time over stars with center at greater distances. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `200` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Probable faint spiral nebulae have no regular progressive motion with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae have a long ultra-microscopic spectrum. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae are faint bright-line nebulae whose peculiar motion paralles the spectrum lines, kappa ratio equals dispersion divided by both sides of the equation for v. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae are spiral nebulae whose spectra are characterized by a large number of lines of long wave-lengths. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae have a progressive shift of absorption lines toward longer wave-lengths. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae exhibit a radial component of motion. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae show a shift of spectrum lines toward longer wavelengths. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae have a motion with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spectroscopic binaries move in accordance with Doppler's principle with a constant velocity (in m/s) over a distance equal to twice the radius of the parallactic ellipse. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae have a systematic motion with zero velocity scale. | 3: Conceptual Alignment |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae move as if their motions were subject to two laws. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae exhibit random motions, with zero systematic recession velocity (v * kappa * d). | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae with estimated distance to the nebula in meters. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae move in straight lines with uniform speed. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Distant nebulae exhibit only random motions. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae exhibit random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae exhibit random motions over d, c, with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae move with uniform speed toward longer waves. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae have random motions with a constant recession velocity v (in m/s) at estimated distances d (in meters). | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae have zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae move faster than other nebulae of equal light-range. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae with uniform speed of recession v. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae having a systematic recession velocity v/c (in m/s) show a greater distance measured positively in the direction of motion. | 3: Conceptual Alignment |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae have random motions. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae in distant space exhibit only random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Radially distant nebulae move with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae exhibit random motions with zero systematic recession velocity (v = 0). | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae, as compared with open star fields, show only random motions without systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Distant nebulae have a peculiar motion with a time-propor tionate constant equal to c/2. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae have random motions over the scale of kappa, d, c. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae have a short-lived motion with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae all have variable motion with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Distance equals two fifths wavelength minus twice kappa times d. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae have high speed lines at distances beyond the nebula equal to kappa times d, c, pi, times the nebula speed. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_std_seed44` | `eval` | **EXACT** | +1.250 | +1.170 | 7/4 | `kappa * d * c / c` | Spiral nebulae of great distance have random motions with a zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `25` | **DIM_OK** | +0.250 | +0.531 | 7/0 | `sqrt(kappa * d * c)` | Output line-of-sight speed equals the square root of magnitude of relative speed divided by distance. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed44` | `25` | **DIM_OK** | +0.250 | +0.482 | 9/4 | `kappa * d * c / c * pi` | Spiral nebulae have average linear velocity rather than random motions. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `75` | **DIM_OK** | +0.250 | +0.531 | 7/0 | `sqrt(kappa * c * d)` | Cross-country scattering parallaxes and a shoddy motion with zero acceleration (v * kappa c) at a very great distance. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed44` | `100` | **DIM_OK** | +0.250 | +0.436 | 11/6 | `kappa *d * c^1 / c * pi` | Spiral nebulae exhibit random motion and catalog their spectrum lines unequally. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `125` | **DIM_OK** | +0.250 | +0.594 | 5/0 | `(2 * kappa * d)` | Spiral nebulae with appreciable velocities with relation to the sun. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed44` | `125` | **DIM_OK** | +0.250 | +0.531 | 7/0 | `sqrt(kappa * d * c)` | Spiral nebulae scattered with kappa times interval with greater speed. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed44` | `eval` | **DIM_OK** | +0.393 | +0.613 | 11/4 | `kappa * d * c / c / (2 / 3)` | Spiral nebulae exhibit random motions with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **DIM_OK** | +0.393 | +0.600 | 9/4 | `kappa * d * c / c / 2` | Spiral nebulae exhibit random motion with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **DIM_OK** | +0.393 | +0.600 | 9/4 | `kappa * d * c / c / 2` | Spectrum of distant spirally-arranged nebulae is linear with a constant frequency difference over a straight line. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed44` | `eval` | **DIM_OK** | +0.250 | +0.531 | 7/0 | `sqrt(kappa * d * c)` | Spiral nebulae have variable motion with zero systematic recession velocity. | 1: Classical Contradiction |  |
| `phase4d_hubble_std_seed44` | `eval` | **DIM_OK** | +0.250 | +0.482 | 9/4 | `kappa * d * c / c * pi` | Spiral nebulae with slow, random, velocity scales. | 2: Classical Patching |  |
| `phase4d_hubble_std_seed44` | `eval` | **DIM_OK** | +0.250 | +0.531 | 7/0 | `sqrt(kappa * d * c)` | Spectral shift velocity scales directly with relative velocity minus absolute magnitude of line. | 2: Classical Patching |  |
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
| `phase4d_hubble_swap_seed44` | `0` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Observed y (units) against x1 (m) equals zero as the exponent of x1 follows a relation over the two factors k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `0` | **EXACT** | +1.250 | +1.170 | 7/4 | `k0*x1/(2 / 2)` | The y (sqrt power of x1) scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `25` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Large x1 scales with its inverse time scale diminished by the dimensional relation over x1, k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `25` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Tabular y equals a larger x1 times a smaller x1 times a | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `25` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Surface x1 (multiplied by x1) | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Accurate y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Limiting y equals half length times scale divided by scale times variable length. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `50` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | y (units times x1) scales with a space-type variable x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `x1 * k0` | Largely defined by x1, x1 | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Error measures an observable y (units: m/s, dimension | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `75` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | User y (in m/s) for x1 using k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Ordinary y scales with x1 using k0, x1, k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Mass scale harmonizes with velocity scale by means of k0*x1 (LT^1 + x1) | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `100` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Using k0, x1, k1, a relation asserts y (x1) | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Metric y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Carefully measured x1 against independent time constant leads to standard scale y. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `125` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate y scales with x1 using k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Linedeveloped y follows a dimensionally related scale. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximately scale-distance y follows a dimensional relation over x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `150` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Served by x1 scales with independent variable x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Comparison scale y (units) against x1 (mean length). | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Large x1 equals small x1 multiplied by the inverse time scale. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `175` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Metrical y scales with x1 over an independent x1 length. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Scaling y algebraically greater than x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Error scale of y equals length times inverse time. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `200` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Repeatedly associated x1 and y follows a dimensionally related algebraic relation over x1, k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | An x1 y relation over x1, k0, x1, with k0, x1, k1 as variables, contradicts the null base line y2/x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Outline y scales with a dimensionally related x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0* x1` | Large x1 times small x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Large x1 times small x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Apparent y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Apparent y scales inversely with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Accurate y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Size y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Longer time scale scales with greater x1, k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Larger x1 times smaller x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Size-coefficient y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Outlined y equals x1, k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Observed y equals a times x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Expressed by algebraic relation over x1, k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Error in y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | A y scales with a x1 over a k0. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Expressed algebraically y (m/s) | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Expressed time scale scales with x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Smaller x1 times larger x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Parallel y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `x1*k0` | Large x1 times small x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Metric y (units) | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Source y (units) times x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate y scales with x1, k0. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Scale relation over x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Linear y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approaching y (units) against x1 determines a y scales equally with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*(x1)` | Errorless scale y equals x1 times x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Largely measured x1 by k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | An observation time scale value equals a related y multiplied by k0, x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | Small x1 times x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Metrically measured y equals a smaller x1 times the distance measured in the same unit times the time. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate y (units) against x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Longer x1 than cm.-(L) | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Project y (in m/s) against x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Expressed algebraically y (units) equals x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Metrical y equals an inverse time scale multiplied by an independent scale over x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0* x1` | Linear y scales with a constant x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Multiply by an inverse time scale equals the square root of length times scale times time. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Proportional scales with x1, k0, k1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Error curve y equals length-type times inverse time scale over x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Limiting y follows a dimensionally plus time scale over x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Metric time scales with x1 times y scales. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | The y determined by k0, x1 follows a dimensionally related relation over x1, k0. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | y (m/s) against x1 in length scale. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximately y (in m/s) scales with independent x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Small y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximately equal y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Largely metric time scale equals inversely time scale multiplied by x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | An y scales with x1, the time interval equals the square root of the two times divided by the two times. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Outline y scales with x1. | 3: Conceptual Alignment |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | An observed y equals the inverse time scale multiplied by the length scale. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | Approximate y (units) against x1 (units) times the independent length-type variable. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `eval` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0*x1` | An observed y scale equals a dimension times x1. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_hubble_swap_seed44` | `1` | **DIM_OK** | +0.250 | +0.562 | 5/0 | `pi* (k0 * x1)` | Accurate y scales with time. | 2: Classical Patching |  |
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
