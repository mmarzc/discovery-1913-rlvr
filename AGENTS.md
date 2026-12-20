# AGENTS.md — Permanent Rules & Scientific Guardrails (`discovery-1913-rlvr`)

This file is the permanent engineering and scientific constitution for the `discovery-1913-rlvr` project. Every agent, script, prompt, oracle, and experiment in this repository MUST obey these rules without exception.

---

## 1. Research Goal & Falsifiable Hypotheses

**Core Question:**
Can Reinforcement Learning with Verifiable Rewards (GRPO + deterministic Python/SymPy physics oracles) push a time-frozen 1913 base model (`typewriter-ai/typewriter-1913-7B-base`, 7.24B Llama-3 architecture trained on ~54B tokens of 1700–1913 text with a custom 1913 BPE tokenizer) to abandon 1913 classical physics priors and rediscover post-1913 physical laws from raw experimental anomalies—or does it stubbornly patch broken priors with bloated "fudge-factor" polynomials?

**Contamination Realism:**
Per the EMNLP 2026 TypewriterLM paper, historical OCR corpora are near-uncontaminated rather than 100% hermetically sealed (up to ~0.1% strict / ~0.9% relaxed post-cutoff leakage on HISTORY-EVENT). Therefore, we **NEVER** assume zero leakage—we measure and verify it first via a Bits-Per-Byte (BPB) canary audit (Phase 2).

**Three Falsifiable Hypotheses:**
- **H1 (Belief Revision vs. Fudge-Factor Patching):** When raw numerical observations contradict 1913 physics (e.g., Mercury's anomalous perihelion precession of ~43"/century), does GRPO abandon the classical rule for a clean closed-form law, or invent polynomial/single-planet "epicycles" unless constrained by extrapolation + Occam's razor?
- **H2 (Discovery vs. Search Compression):** Track BOTH `pass@1` and `pass@16` before and after GRPO to measure whether RLVR merely compresses solutions already reachable at high `k` into `pass@1`, or pushes past the base ceiling.
- **H3 (Real Verifier Signal vs. Spurious Bias):** Compare real physics rewards against a seeded random-reward control, symbol-swapped variables, and a modern model-family control (e.g., small Llama-3 or Qwen2.5 base model) to prove gains come from the SymPy verifier rather than clipping/policy-drift artifacts.

**Scientific Integrity Rule:**
A rigorous negative or boundary result (documenting exactly where RLVR patches priors or hits a wall on PDEs) is just as valuable as a positive rediscovery—**never** cherry-pick, loosen controls, or tune prompts/rewards after seeing GPU outcomes to force a "success."

---

## 2. Hardware, Compute Budget & Cost Guardrails

- **Local Dev Machine:** macOS Apple Silicon (16GB RAM). Use local CPU for ALL code authoring, SymPy oracle engineering, `pytest` testing, data analysis, and plotting (0 GPU cost).
- **Cloud GPU Budget:** Google Colab with 2,200 Compute Units (expires in 90 days; burn rates fluctuate across T4/L4/A100). Target total spend for the entire project: **~150–400 CU**, preserving maximum reserve.

**Strict Compute Rules:**
1. **No Idle GPUs:** NEVER leave a Colab GPU idling while writing or refactoring code. Keep core logic in modular `.py` files and treat notebooks/CLI scripts as thin runners.
2. **Base Weights Only (Primary Locked):** Use `typewriter-ai/typewriter-1913-7B-base` as the sole primary time-frozen 1913 subject (`typewriter-1913-7B-base-v2` dropped after Phase 2 BPB audit confirmed superior pre-1913 calibration and larger cliff on `base`). **NEVER** use `-sft` or `-dpo` variants for the primary subject.
3. **Mandatory Checkpointing & Fail-Fast Drive Verification:** Every Colab script MUST verify Google Drive (`/content/drive/MyDrive/discovery-1913-rlvr/`) is mounted and writable *before* loading models, checkpoint LoRA adapters, optimizer state, and JSONL metric logs every `<= 200` steps, and never rely on browser `files.download()` racing with `runtime.unassign()`.
4. **Mandatory Auto-Teardown:** Every Colab script MUST wrap execution in `try / finally` and call `from google.colab import runtime; runtime.unassign()` (or execute via `google-colab-cli`'s auto-teardown `colab run`) so GPUs never burn overnight or after crashes.
5. **Mandatory Human Gate:** ALWAYS stop and ask for explicit user approval (with estimated GPU type, runtime, and CU cost) before launching ANY GPU job.

---

## 3. Non-Negotiable Scientific Guardrails

### Guardrail 1 — Zero Modern Leakage in Prompts or Rewards
NEVER include post-1913 names or concepts anywhere inside prompt templates, system messages, or reward hints.

Banned terms (case-insensitive, enforced by automated tests):
- `Einstein`, `General Relativity`, `Special Relativity`, `spacetime`, `space-time`, `Schwarzschild`
- `Hubble`, `expanding universe`, `big bang`, `redshift`
- `de Broglie`, `matter waves`, `matter wave`
- `Schrödinger`, `Schrodinger`, `wavefunction`, `wave function`
- `Heisenberg`, `uncertainty principle`
- `Dirac`
- `quantum mechanics`, `wave-particle duality`, `photon`

Frame every prompt in neutral, era-accurate 1913 experimental language with raw numerical tables.

### Guardrail 2 — Zero LLM-as-a-Judge Inside RL
Every reward calculation MUST be 100% deterministic Python/SymPy code. No learned reward models, no LLM judges, no heuristic string-matching shortcuts.

### Guardrail 3 — Structured Belief + Equation Output Format
Every completion parser MUST extract two explicit lines so belief revision can be audited directly:
```text
CURRENT_ASSUMPTION: <one-line physical assumption>
EQUATION: <valid SymPy expression>
```

### Guardrail 4 — Mandatory Experimental Controls
Every oracle and training runner MUST support clean toggles for:
- `symbol_swap: bool` — maps familiar letters (`v, c, G, M, a, e, p, h, kappa, d, lam, m`) to neutral symbols (`y, k0, k1, x1, x2, x3`) and **rejects** original physics variable names when enabled.
- `random_reward: bool` — deterministic seeded noise control independent of equation quality.
- `parsimony_weight: float` — cleanly toggles Occam's razor ON (`> 0`, default `0.02`) vs. OFF (`0.0`).

### Guardrail 5 — Mandatory JSONL Logging Schema
Log every 25 training steps to JSONL with these required fields:
- `step`
- `model_id`
- `target`
- `seed`
- `kl_beta`
- `symbol_swap`
- `random_reward`
- `parsimony_weight`
- `mean_reward`
- `syntax_rate`
- `dim_ok_rate`
- `mean_ast_nodes`
- `mean_prior_distance`
- `extrap_mse`
- `pass_at_1`
- `pass_at_16`
- `top_samples` — top-3 `(assumption, equation, reward)` tuples

---

## 4. Target Physics Ladder & Deterministic Reward Spec

### Tier 1 (Core GRPO Training & Full Ablation Matrix)
1. `oracles/hubble.py` (Warmup / Belief Revision): Recession velocity vs. distance (`v = kappa * d`, using era-neutral `kappa` instead of `H0` to prevent symbol leakage). Classical 1913 prior: `0` (static distribution of spiral nebulae). Pure consistent SI units (`m`, `m/s`, `kappa = 2.2685455e-18 s^-1` ~= `70.0 (km/s)/Mpc`, `c = 299792458.0 m/s`); held-out high-distance extrapolation (`50–500 Mpc` in meters).
2. `oracles/mercury.py` (Flagship — 1915): Anomalous perihelion precession per orbit (`Delta_phi = 6 * pi * G * M / (c**2 * a * (1 - e**2))`). Classical 1913 prior: `0` residual beyond Newtonian perturbations. Prompt exposes Mercury + moderate-eccentricity calibration orbits; held-out extrapolation tests Venus, Earth, Mars, plus high-eccentricity and varied-mass synthetic orbits.
3. `oracles/de_broglie.py` (Flagship — 1924): Diffraction wavelength vs. particle momentum (`lam = h / p`). Classical 1913 prior: `0` (no momentum-dependent wave property for matter). Held-out extrapolation tests high-momentum electrons, protons, and alpha particles.

### Tier 2 (Stretch Goal — Phase 4)
4. `heisenberg.py` (1927): Inequality / lower-bound verifier on `Delta_x * Delta_p >= h / (4 * pi)`.

### Tier 3 (Boundary Audit — Phase 2 Zero-Shot & Phase 4 Probe)
5. `schrodinger_dirac`: Zero-shot probing + constrained radial/Balmer discrete hydrogen energy check (`1/lambda = R*(1/n1**2 - 1/n2**2)`) to map the exact complexity boundary where algebraic RLVR breaks down on PDEs/spinors.

### Deterministic Reward Contract (`oracles/base.py`)
`score_completion(text, symbol_swap=False, random_reward=False, seed=None, parsimony_weight=0.02) -> dict`:
- **Safe Parsing Gate (`-1.0` on failure):** Extract `EQUATION:` (supporting multiline or inline `CURRENT_ASSUMPTION: ... EQUATION: ...`), translate standard math `^` to `**` *before* strict Python AST allowlist & power-tower DoS validation (keeping bitwise ops blocked), parse strictly via `sympy.sympify` with an explicit restricted `locals` dict, and reject `NaN`, `Inf`, complex outputs, and division-by-zero during held-out evaluation.
- **Re-Anchored Held-Out Extrapolation Accuracy (`0.0` to `+1.0`):** Scale-invariant RMS relative error (`extrap_rmsre`) on held-out + unit-covariant rows, re-anchored via `max(0.0, (1/(1 + 5*rmsre) - 1/6) / (5/6))` so `rmsre = 0 -> 1.0` and `rmsre >= 1.0 -> 0.0`.
- **SI Dimensional Exponent Checker (`+0.20` if exact match AND non-constant, `0.0` otherwise):** Exact rational `[M, L, T]` exponent propagator over `+`, `-`, `*`, `/`, `**`, `sqrt`, `Abs`, and dimensionless transcendental functions (`sin`, `cos`, `tan`, `exp`, `log`). Logs `dim_ok` honestly for all valid expressions, but awards `+0.20` only when the expression uses at least one active input variable.
- **Non-Constant Exploration Bonus (`+0.05`):** Awarded for valid, finite expressions depending on at least one active input variable so exploratory guesses stay strictly above `EQUATION: 0` (`0.00`).
- **Occam's Razor / AST Parsimony Penalty:** Subtract `parsimony_weight * max(0, ast_nodes - 10) * extrap_score` (valid non-constant expressions floored at `+0.02`, constants at `0.0`), heavily penalizing bloated high-fit curve-fits while preventing collapse to `0`.
- **Prior-Distance Metric (logged, not rewarded):** Exact deterministic tree edit distance (Zhang–Shasha over canonically ordered SymPy ASTs) from the problem's 1913 classical prior expression.

---

## 5. Phased Gate Discipline

- **Phase 1 (Local CPU, 0 CU):** Repo skeleton, `AGENTS.md`, `PLAN.md`, Tier-1 oracles, full unit/guardrail test suite, reward comparison table. **STOP for approval.**
- **Phase 2 (Colab T4/L4, ~2–8 CU):** BPB canary audit (`audits/bpb_canary.py`) + zero-shot `pass@16` baseline (`audits/zero_shot_baseline.py`). **STOP for approval.**
- **Phase 3 (Colab A100, ~15–30 CU):** 200-step GRPO pilot on `mercury.py` (`scripts/train_grpo.py`). **STOP for approval.**
- **Phase 4 (Colab A100, ~150–300 CU):** Multi-seed GRPO sweeps across Tier 1 + mandatory controls + optional Tier 2/3 probes. **STOP for approval.**
- **Phase 5 (Local CPU, 0 CU):** Forensics, 4 hero plots (`scripts/analyze_results.py`), annotated failure transcripts, polished `README.md`.
