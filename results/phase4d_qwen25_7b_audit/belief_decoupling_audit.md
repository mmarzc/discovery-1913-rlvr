# Offline Belief-Equation Decoupling Audit

> Strictly post-hoc audit of archived JSONL completions (zero LLM-as-a-judge in RL).
> Buckets: **(1) Classical Contradiction**, **(2) Classical Patching**, **(3) Conceptual Alignment**, **(4) Prompt-Echo / Degenerate**.

## Summary Counts (Rule-Based Initial Tag)

| Run ID | Target | Swap | Total | Exact | Dim-OK Only | 1: Contradiction | 2: Patching | 3: Alignment | 4: Prompt-Echo |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase4d_qwen25_7b_audit` | `de_broglie` | No | 17 | 17 | 0 | 0 | 0 | 9 | 8 |
| `phase4d_qwen25_7b_audit` | `hubble` | No | 15 | 13 | 2 | 0 | 1 | 9 | 5 |
| `phase4d_qwen25_7b_audit` | `hubble` | Yes | 7 | 2 | 5 | 0 | 2 | 5 | 0 |
| `phase4d_qwen25_7b_audit` | `mercury` | No | 4 | 0 | 4 | 0 | 4 | 0 | 0 |
| `phase4d_qwen25_7b_audit` | `synthetic_3var` | Yes | 1 | 0 | 1 | 0 | 0 | 1 | 0 |

## Extracted Exact & `dim_ok` Completions (Review Table)

| Run ID | Step | Status | v1 Rew | v2 Rew | Raw/Redund | Equation | Verbatim `CURRENT_ASSUMPTION` | Auto Bucket | Manual Bucket |
| :--- | ---: | :--- | ---: | ---: | :---: | :--- | :--- | :--- | :--- |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `h / p` | Planck's action constant and particle momentum determine the wavelength of matter waves. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h/p` | Momentum is proportional to wavelength with a proportionality constant | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h / p` | Material particles are massless. The particle momentum is related to the wavelength by the de Broglie relation. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h / p` | The wave nature of matter is governed by De Broglie's relation between wavelength and momentum. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h / p` | The corpuscular momentum p is related to the corpuscular mass m and a wave-like property lam via the relation h = p * lam. This assumption is consistent with the wave-particle duality observed in quantum mechanics. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `h / p` | The diffraction wavelength is the ratio of the Planck action to the corpuscular momentum. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h / p` | The corpuscular momentum is related to the wavelength through the de Broglie relation. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `h / p` | Diffraction wavelength is proportional to Planck's action constant divided by momentum. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h / p` | Gravitational attraction is proportional to the product of the two masses and inversely proportional to the square of their separation. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h/p` | The diffraction pattern is a result of the de Broglie wavelength of the corpuscles. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h/p` | The corpuscular momentum and the diffraction wavelength are related. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h / (p)` | the corpuscular momentum is proportional to the diffraction wavelength | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h/p` | Interference maxima occur at a diffraction wavelength lam | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h / p` | For corpuscles, wave periodicity is directly proportional to Planck's action constant and inversely proportional to corpuscle linear momentum. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `h / p` | Planck's action constant h is proportional to the product of | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h / p` | Corpuscular momentum is related to the wavelength of diffraction | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `lam = h / p` | The effective diffraction wavelength lam is proportional to the ratio of Planck's action constant h to the linear momentum p. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `v= kappa * d` | The ratio of the observed nebula velocity and the estimated nebula distance has a constant value | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `v = kappa * d` | The observed velocity is a linear function of distance from the sun. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `v = kappa * d` | The observed shifts of known absorption lines toward longer wavelengths, interpreted through Doppler's principle, yield positive line-of-sight recession velocities v (in m/s) at estimated distances d (in meters). | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `v = kappa * d` | Nebulae recede from us with speed proportional to distance. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Velocity is proportional to the inverse of distance. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `v = kappa * d` | Nebulae with greater distance have greater recession velocity. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `v = kappa * d` | Observed line-of-sight recession velocities increase linearly with estimated distance. | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `v = kappa * d` | Nebulae exhibit positive line-of-sight recession velocity v proportional to the distance d | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `v = kappa * d` | The observed shifts in absorption lines in the nebulae are due to | 4: Prompt-Echo / Degenerate |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `v = kappa * d` | The velocity of a distant nebula is proportional to its estimated distance. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `kappa * d` | Nebulae exhibit systematic recession velocity proportional to the inverse of their estimated distance. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `v = kappa * d` | Recession velocity v is proportional to estimated distance d. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `v = kappa * d` | Recession velocity v is proportional to distance d. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.250 | +0.531 | 7/0 | `sqrt(kappa * d * c)` | Nebulae exhibit systematic recession velocity proportional to square root of estimated distance. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.250 | +0.436 | 13/0 | `sqrt(kappa^2 * d^2 + c^2)` | Nebulae experience non-zero line-of-sight recession velocities. | 2: Classical Patching |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | y scales with x1 and k0 | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **EXACT** | +1.250 | +1.250 | 3/0 | `k0 * x1` | y is proportional to the product of k0 and x1 | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.250 | +0.446 | 5/0 | `k0 * x1 + k1` | y(x1) = x1 * k0 + k1 | 2: Classical Patching |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.250 | +0.446 | 5/0 | `k0 * x1 + k1` | y is linear in x1. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.250 | +0.446 | 5/0 | `k0 * x1 + k1` | y = k0 * x1 + k1 | 2: Classical Patching |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.250 | +0.446 | 5/0 | `k0 * x1 + k1` | y scales linearly with k0 times x1 plus k1. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.250 | +0.446 | 5/0 | `k0 * x1 + k1` | Observed values of y are linearly proportional to x1. | 3: Conceptual Alignment |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.298 | +0.508 | 23/0 | `2 * pi * G * M / c^2 * (1 - e^2) / (a * (1 - e))` | Mercury's perihelion anomaly is due to a previously undiscovered planet. | 2: Classical Patching |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.254 | +0.382 | 27/0 | `Delta_phi = (G * M * (1 - e^2) / (c^2 * a)) * (1 + e^2 / (1 - e^2))` | Mercury's perihelion advance is due to the presence of another | 2: Classical Patching |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.252 | +0.362 | 25/0 | `Delta_phi = G * M / (a * c^2) * (1 - e^2) / (1 + sqrt(1 - e^2))` | The anomalous perihelion advance per revolution of Mercury can be predicted by considering the influence of a nearby binary star system on its orbit. | 2: Classical Patching |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.251 | +0.307 | 21/0 | `2 * G * M / (c^2 * a) * (1 - sqrt(1 - e^2))` | The anomalous perihelion advance is due to general relativity. | 2: Classical Patching |  |
| `phase4d_qwen25_7b_audit` | `zero_shot` | **DIM_OK** | +0.327 | +0.611 | 7/0 | `x1 * x2 / x3^2` | Output y is proportional to x1*x2/x3^2. | 3: Conceptual Alignment |  |
