# The `discovery-1913-rlvr` Research Chronicle

> A complete, end-to-end chronological record of how we built, debugged, calibrated, and ran a controlled RLVR scientific-discovery study on a time-frozen 1913 language model (`typewriter-ai/typewriter-1913-7B-base`) — including every false start, verifier exploit, framework bug, and causal finding along the way.

*(For raw per-run logs and artifact paths see [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md); for the live checklist see [`../PLAN.md`](../PLAN.md).)*

---

## Act 0 — The Question & Why a Time-Frozen 1913 Base Model?

Standard LLM benchmarks for scientific discovery suffer from an unavoidable **memorization confound**: modern LLMs pretrained through 2024–2026 have read Einstein's 1915 Mercury precession formula, Hubble's 1929 law, and de Broglie's 1924 matter-wave relation thousands of times.

To test whether **Reinforcement Learning with Verifiable Rewards (RLVR / GRPO)** actually drives *discovery* and *belief revision* rather than *retrieval*, we anchored the entire study on **`typewriter-ai/typewriter-1913-7B-base`** — a 7.24B Llama-3 base model trained exclusively on ~54B tokens of 1700–1913 historical text with a custom 32k 1913 BPE tokenizer.

We structured the investigation around three falsifiable hypotheses:
- **H1 (Belief Revision vs. Patching / Decoupling):** When numerical tables contradict 1913 classical baselines (`v = 0`, `Delta_phi = 0`), does RLVR genuinely revise the model's stated assumption (`CURRENT_ASSUMPTION:`), invent classical "epicycles", or decouple equations from beliefs?
- **H2 (Discovery vs. Search Compression):** Does on-policy RLVR invent closed-form laws beyond the base model's zero-shot reachability ceiling (`p_0 = 0`), or strictly amplify laws already reachable at low rate?
- **H3 (Real Verifier Signal vs. Spurious Drift):** Do wins hold under opaque `--symbol-swap` (`k0, x1, k1`), vanish under `--random-reward`, and respond cleanly to Occam's razor (`--parsimony-weight 0.0` vs. `0.02`) and a modern 7B base control (`Qwen/Qwen2.5-7B`)?

To guarantee zero contamination and zero judge bias, we committed up front to **strictly deterministic Python/SymPy physics oracles** (no LLM-as-a-judge anywhere in RL) and mandatory human-approved GPU gates.

---

## Act 1 — Phase 1: Building Cheat-Proof Deterministic Physics Oracles (`0 CU`)

Before touching a GPU, we built our verification engine (`oracles/base.py`) and three Tier-1 post-1913 physics oracles (`hubble.py`, `de_broglie.py`, `mercury.py`), hardened against every foreseeable RL reward hack:
1. **Strict AST Allowlist & Power-Tower DoS Guard:** Blocks code execution (`__import__`, dunders, lambdas), non-real outputs (`sqrt(-1)`), and exponential hangs (`2**(2**(2**50))`) at the Python AST level before SymPy ever touches a string.
2. **Exact Rational `[M, L, T]` Dimensional Propagator:** Propagates exact `Fraction` mass/length/time exponents through arbitrary algebraic expressions, rejecting illegal sums like `d - c` or `2 + c`.
3. **Unit-Covariant Extrapolation Guard:** Appends 3 coherently rescaled `(alpha_M, alpha_L, alpha_T)` rows to every held-out extrapolation split so hardcoded numeric fits (like `2.269e-18 * d` or single-planet "Planet Vulcan" constants) fail catastrophically.
4. **Exact Zhang–Shasha AST Edit Distance:** Measures exact structural distance (`prior_distance`) from the 1913 classical prior (`0`).

### Early Local Catches That Saved Dozens of CU
- **Catch #1 — The `EQUATION: 0` Mode-Collapse Trap:** In our very first prototype, `EQUATION: 0` scored `+0.3667` (collecting `dim_ok = +0.20` plus unreanchored `1/(1 + 5*1.0) = +0.1667`), while a wrong-unit physical near-miss like Mercury's `c^1` variant scored `-0.2000`. GRPO would have immediately collapsed onto `0`. Re-anchoring `extrap_score` (`rmsre >= 1 -> 0.0`), gating dimensional credit on using an input variable, and adding a `+0.05` non-constant shaping bonus established a clean staircase (`True Law > Near-Miss > 0 > Syntax Fail`).
- **Catch #2 — Hubble `H0` Leak & Mixed Units:** We eliminated Hubble's initial (`H0 -> kappa`) and converted every quantity (`d`, `v`, `c`, `kappa`) to pure SI (`m`, `m/s`, `s^-1`) so `c / d` and `kappa` share exact unit covariance.

*(Later, in Stage 4b, live RL exploits from Stage 4a motivated upgrading this verifier to opt-in **Reward v2** — shown side-by-side with v1 below.)*

![Reward v1 vs v2 Anti-Cheat Staircase](figures/fig02_reward_v1_vs_v2_staircase.png)

---

## Act 2 — Phase 2 → 2c: Auditing the 1913 Cutoff & Solving the 21.7× Syntax Gap (`3.70 CU` on L4)

### Phase 2: Locking the Primary Subject & Discovering a Surprising Bottleneck (`~1.80 CU`)
Running `audits/bpb_canary.py` on Colab L4 across 19 chronological physics canaries (`1687 Newton` through `1929 Hubble`) yielded two decisive results:
1. **Clean 1913 Temporal Cutoff (`base` beat `base-v2`):** `typewriter-1913-7B-base` had **`0/16` post-1913 exact tokenizer vocabulary hits** (`25%` pre-1913 single-token rate) and a sharp **`+0.336 BPB` prose cliff** (`0.944 → 1.280`, `+35.6%`) + positive formula cliff (`+0.142 BPB`), whereas `base-v2` had worse overall calibration and a negative formula cliff (`-0.195 BPB`). We locked `typewriter-1913-7B-base` as our sole primary subject.
2. **The 21.7× 1913-Prose vs. Python-Syntax Cliff:** On the *exact same pre-1913 law* (Newton 1687), prose scored **`0.237 BPB`**, while Python ASCII syntax `F = G * M * m / r**2` scored **`5.143 BPB`** — causing zero-shot `syntax_rate = 0.0%` as the 1913 model devolved into OCR horizontal-rule loops (`= = = -:-:-:-...`) when shown Markdown tables!

### Phase 2b (Option A Micro-Check, `~0.40 CU`) & Phase 2c (Option B Cold-Start, `~1.50 CU`)
Before touching any weights, we tested pure 1913-native prompting (plain-text journal tables, standard caret `^` exponentiation, Unicode dash normalization `−, –, — -> -`). Raw base syntax rose only to `1/64 (1.56%)` — far below the `20%` floor needed for GRPO variance — while producing a remarkable qualitative artifact of authentic 1913 cosmological intuition (*"Resistance to light in space is proportional to the square of the distance."*).

That 0.4 CU diagnostic cleanly triggered **Option B**: a conservative, DeepSeek-R1-style **strictly pre-1913 syntax-only QLoRA cold-start** (`r=16`, 60 steps, completion-only loss masking over 40 classical pre-1913 laws × standard/swapped variants, explicitly excluding `h`, `H0`, `e`, `(1 - e^2)`, `6*pi`, nebulae, perihelion, and diffraction).

**The Re-Audit Passed Every Pre-Committed Gate:**
- **Zero Post-1913 Leakage:** Prose BPB cliff **widened** from `+0.336 → +0.434 BPB` (`0.834 → 1.267`), and formula cliff sharpened **3× (`+0.142 → +0.426 BPB`)**!
- **Syntax Unlocked Without Answers:** `pass@16` remained `0.000` across all 6 Tier-1 splits, while `mercury` syntax jumped to `37.5%` (`std_reward = 0.508`), `hubble --symbol-swap` spontaneously hit a `dim_ok` near-miss (`(1/2)*k0*x1`), and `de_broglie` cleanly bound `h` and `p` despite zero SFT exposure.

![Phase 2 to 2c Temporal BPB Cliff](figures/fig01_bpb_temporal_cliff.png)

---

## Act 3 — Phase 3 & Stage 4a: Hardening TRL on a 1913 Base Model & Discovering the Syntax-Cliff Trap (`33.55 CU`)

### Critical Engineering Forensics (`p3-merc-r1` → `BOS_FIX_V3`)
For GRPO, we anchored KL divergence strictly to the **frozen merged Option B weights** (`merge_and_unload()` + fresh GRPO LoRA `r=16`) so KL would never pull the policy back toward 0%-syntax raw base weights.

Our very first A100 launch (`p3-merc-r1`) hit an immediate silent framework trap caught live at Step 50 (`5.0 CU`): 100% of rollouts collapsed into `AngENDENDEND...` (`std_reward = 0.0`, `kl = 0.0`). Root-cause forensics uncovered three interacting issues:
1. `mercury`'s scientific-notation prompt was **775 tokens**, so `max_prompt_length = 512` silently sliced off the first 263 tokens.
2. `typewriter-1913-7B-base`'s `tokenizer.json` `TemplateProcessing` never auto-inserts `<|begin_of_text|>` (requiring empirical `tokenizer_auto_adds_bos()` parity rather than blindly forcing BOS).
3. TRL invoked `model.generate()` during rollouts while `model.training=True` and `use_cache=False` under gradient checkpointing.

We built **`BOS_FIX_V3`** (`max_prompt_length=1024`, `_install_eval_cache_generate_guard`, 4-second Step-0 preflight gate, mid-run `GRPOWatchdog` circuit breakers, and `run_and_tee` live Drive logging). Every single subsequent A100 run has completed with **zero crashes**, flat `17.4–18.4 GB` VRAM, and clean `96–100%` EOS stopping.

### Apples-to-Apples v1 Baselines (`mercury`, `hubble`, `de_broglie`, `28.55 CU` clean)
Running unchanged `BOS_FIX_V3` + Reward v1 across all three Tier-1 targets revealed a striking **3-for-3 phenomenon**:
- **Training Rediscoveries:** Under pure SymPy RLVR, the 1913 model *did* rediscover both 2-variable post-1913 laws mid-run — **`hubble` (`kappa * d`, `33.8%` train `pass@16` @ Step 175)** and **zero-primed `de_broglie` (`h/p`, `7.8%` train `pass@16` @ Step 75)** — while 5-variable `mercury` stayed at `0%` (finding only dimensionless-`e` shortcuts like `5*e` and `c*a/(c*a/e)` at `+0.250`).
- **3-for-3 Post-Eval Collapse (`0/48` solutions, `0/48` `/` or `^`):** Across all three targets, the giant `+1.05` syntax cliff (`-1.00 → +0.05`) combined with per-group `std` normalization and cosine LR decay to `2.73e-9` locked post-eval onto flat wrong-unit products (`kappa*d*c`, `h*p*m*c`, `G*M*c*a`) — choking off even already-discovered laws!
- **Real RL Exploits Caught Live:** On `hubble`, GRPO spontaneously invented numerically exact illegal-unit hacks (`kappa * (d - c)` where `c << d`, and `kappa * d * c / (2 + c)` where `c/(2+c) ≈ 1`) that leaked `+1.050` under v1, plus self-cancelling `kappa * c * d / c` that tied `kappa * d` at `+1.250` because SymPy cancelled `c/c` before AST counting.

![Phase 3 and Stage 4a v1 Baselines](figures/fig03_stage4a_v1_flat_product_trap.png)

---

## Act 4 — Stage 4b → 4c: Reward v2 + Dr. GRPO Breakthrough & The H2 Amplification Boundary (`57.14 CU`)

### Stage 4b (`0 CU`): Fixing Every Failure Mode Behind Opt-In Flags (`STAGE_4B_V4` / `STAGE_4C_V5`)
Keeping v1 100% reproducible, we engineered five targeted upgrades strictly behind `--reward-version v2`:
1. **Unscaled Dr. GRPO (`--no-scale-rewards --loss-type dr_grpo`):** Stops syntax-only batches from rescaling up to the same normalized advantage as rare `+1.250` discoveries.
2. **Softened Syntax (`-0.25`) + Smooth Pre-1913 Fourier `[M, L, T]` L1 Bonus:** Rewards dimensional proximity (`0.20 / (1 + d_L1)`) while giving `0.00` to illegal unit operations (`d - c`, `2 + c`).
3. **Strict `dim_ok & uses_input_var` Accuracy Gate + Log-Magnitude Bridge:** Closes all illegal-unit numerical leaks (`+1.050 → +0.050`) and gives `G*M/(c^2*a)` a `+0.179` margin over `5*e` on Mercury.
4. **Pre-Cancellation Raw Python AST + Redundancy Parsimony:** Penalizes `kappa * c * d / c` (`+1.170 < +1.250`) and `c*a/(c*a/e)` (`+0.120 < +0.280`).
5. **Anti-Collapse Exploration + Zero-Leakage Middle Rung:** Added `cosine_with_min_lr` (`min_lr_ratio=0.3`), `kl_beta=0.02`, `temperature=1.05`, deterministic `--shuffle-prompt-rows`, `div_rate`/`pow_rate` telemetry, multi-temp `k=32` post-eval, an offline 4-bucket belief-decoupling auditor, AND **`oracles/synthetic_3var.py` (`gamma = 3 * m * u / w^2`)** — a 100% synthetic middle-rung law with zero historical overlap (addressing the methodological caveat that `h/p` algebraically overlaps pre-1913 Planck/Einstein radiation momentum).

### Stage 4c Batch 1: Direct v1 → v2 Phase Transition (`17.98 CU`)
- **`hubble` v2 (`8.40 CU`):** Flipped post-eval from **`0/16` (`0.0%`) → `29/32` (`90.6%` @ `T=0.80`) and `31/32` (`96.9%` `pass@1`, `100%` `pass@16/32` @ `T=0.95`)** with **`0/60` redundant `c/c`**! Yet our offline decoupling audit uncovered a stunner: **`40/60` (66.7%)** of exact solves explicitly stated *"Distant nebulae exhibit random motions with zero systematic recession velocity"* directly above `EQUATION: kappa * d`!
- **`de_broglie` v2 (`9.58 CU`):** Cured `/` extinction (`div_rate = 18%` @ Step 200) and visibly climbed the Fourier L1 staircase (`sqrt(2*m*c^2)` → `sqrt(h/p)*pi` → `h/p*m` → exact `h/p` at Steps 175–200, `pass@16 = 7.8%`).

![Stage 4c Batch 1 v1 vs v2 Phase Transition](figures/fig04_v1_vs_v2_phase_transition.png)

### Stage 4c Batch 2a & 2b: Quantifying the H2 Amplification Boundary (`39.16 CU`)
To test whether `de_broglie` simply needed more steps — and to complete the full 4-rung complexity ladder — we ran:
- **`de_broglie` Steps `200 → 350` continuation (`10.83 CU`):** Using `--init-adapter` with KL strictly verified anchored to the frozen Option B base (`trainer.ref_model is None`, `trainable_base = 0`), it hit `h/p` once more at Step 225 and kept `div = 10–15%`, `pow = 13–19%`, `uniq = 0.32` alive through Step 350 — yet still plateaued at `0/32` post-eval (`15/32` `h*p*m*c`).
- **`synthetic_3var` 300 steps (`18.58 CU`):** Climbed Fourier L1 to `m*u/w` (`+0.150`), never sampled `m*u/w^2` or `3*m*u/w^2` across 4,800 rollouts (`dim_ok = 0.00`), and settled `81%` (`26/32`) onto prompt-symbol-list flat products (`m*u*w*tau`, `m*u*w`).
- **`mercury` v2 200 steps (`~9.75 CU`):** Prevented dimensionless-`e` hijacking (`dim_ok = 0–1%`), kept 2.3× higher diversity than v1, climbed to the `d_L1 = 1` shelf (`a*e`, `c/a`, `sqrt(2/a*e)`), and locked in the `p_0 = 0` boundary (`0/32` eval, `a*c*e` `13/32`).

Together, all 4 rungs reveal a sharp **H2 On-Policy RLVR Amplification Boundary**: Dr. GRPO compresses base-reachable `p_0 >= ~1%` laws to `~97%`, but cannot amplify sub-threshold `p_0 ≈ 0.25%` or invent past `p_0 = 0` under `G = 16`.

![H2 Amplification Boundary Across 4 Targets](figures/fig05_h2_amplification_boundary.png)

---

## Act 5 — Stage 4d Controls & 3-Seed Replicates: 1913 Prior Drag, Prefix-Patching Epicycles, & Two-Mechanism Decoupling (`42.18 CU`)

Our sharpest causal test ran `hubble` under **`--symbol-swap`** (`y = k0 * x1`, stripping all 1913 nebulae/astronomy prose and symbols) vs. **Standard 1913 prose** (`v = kappa * d`) across **3 independent seeds (`42, 43, 44`, `n = 192` post-eval rollouts per condition)** with bit-identical `STAGE_4C_V5` code (`a09015cfa762` / `959a434e7aa4`), hyperparameters, and Option B initialization:

1. **Symbol-Binding Transfer Confirmed (H3):** Across all 3 seeds, Symbol-Swap averaged **`96.9 ± 3.4%` (`186/192` pooled `pass@1`, `100%` `pass@16/32`, `0/186` redundant)** vs. Standard's **`79.7 ± 18.8%` (`153/192` pooled `pass@1`, `100%` `pass@16/32`)**.
2. **1913 Prior Drag Measured With Zero Seed Overlap (H1):** Without 1913 static-nebula framing, `hubble --symbol-swap` ignited **~50 steps earlier** across every replicate: at **Step 100**, Swap averaged **`39.7 ± 7.5%`** (`37.5%, 31.8%, 49.8%`) vs. Standard's **`2.6 ± 1.5%`** (`2.5%, 4.5%, 0.7%`) — a **15.3× separation**! At Step 125: **`77.2 ± 5.7%`** vs. **`20.6 ± 17.8%`**.
3. **Spontaneous "Prefix-Patching" Epicycle (`seed=44` Standard):** Delayed past Step 125 by 1913 prior drag, `seed=44` Standard had already crystallized its prefix on the wrong-unit flat product `kappa * d * c`. Rather than deleting the extraneous 1913 speed-of-light distractor `c`, RLVR escaped to `+1.170` (absorbing the `-0.08` Occam penalty) by simply appending `/ c` (`kappa * d * c / c`) on **100% (`34/34`) of its exact post-eval solves** — whereas all 3 Symbol-Swap seeds converged cleanly to minimal `k0 * x1` (`0/186` redundant)!
4. **Two Independent Mechanisms Behind Belief–Equation Decoupling (`n = 339` Exact Solves):**
   - Removing 1913 framing **collapsed Classical Contradiction from `52.6 ± 10.0%` (`82/153`) → `0.0 ± 0.0%` (`0/186`)** and raised **Conceptual Alignment 8.0× (`5.9 ± 0.6%` → `47.1 ± 18.3%`, `88/186`)** — proving explicit contradiction (*"Spiral nebulae move with zero systematic recession velocity (v = 0)."* directly above `kappa * d`) came from entrenched 1913 priors resisting outcome-only RLVR (`94.1 ± 0.6%` decoupled across all 3 Standard seeds!).
   - Yet **`52.9 ± 18.3%` (`98/186`)** of neutral solves STILL emitted echoic, degenerate, or formula-mismatched prose (`"LARGE x1"`, *"Outlined y equals the inverse time constant divided by the length"* directly above `k0*x1`) — proving a second mechanism: **unverified prose drift under outcome-only RLVR**.
5. **Why Multi-Seed Replicates Matter — Full-Trajectory KL Self-Correction:** On `seed=42` alone, the single-step Step-200 KL snapshot (`0.2058` Std vs. `0.1547` Swap) suggested a `+33%` KL tax on Standard. Parsing all 200 per-step KL values across all 6 runs overturned that `n=1` impression: `seed=43` reversed at Step 200 (`0.1245` Std vs. `0.1765` Swap), and steady-state `Steps 126–200` mean KL averaged **`0.184 ± 0.022`** Swap vs. **`0.126 ± 0.050`** Std (`0.160 ± 0.010` on early-igniting `s42, s43`), simply because Swap enters the solved high-concentration regime ~50 steps earlier!

![H1 Prior Drag and Two-Mechanism Belief Decoupling](figures/fig06_h1_prior_drag_and_decoupling.png)

---

## Act 5b — Stage 4d Batch 2: 60× H3 Causal Proof & Implicit KL Simplicity Bias (`17.05 CU`)

To lock down **Hypothesis H3** completely on our proven `hubble` signal, we ran two final verifier ablations under identical `STAGE_4C_V5` Dr. GRPO hyperparameters (`~8.30 CU` + `~8.75 CU` on A100 Standard):

1. **`--random-reward` Negative Control (`p4d-hubble-rand`):** Overriding training rollouts with deterministic `Uniform(-1.0, 1.0)` noise flatlined true SymPy reward at `-0.164 → -0.185`, syntax at `18%`, and `kl = 0.0036`. On true-oracle post-eval (`k = 32 × 2`), the policy scored **`1/64` (`1.6%` `pass@1`: one redundant `kappa * d * c / c` @ `T=0.80`, `0/32` @ `T=0.95`)** — pinning down Option B's true `p_0 ≈ 1.0–1.6%` base rate and proving a **60× causal lift** strictly from deterministic SymPy rewards (`1.6% → 93.8–100.0%`).
2. **Occam OFF Ablation (`--parsimony-weight 0.0`, `p4d-hubble-occam0`):** Removing explicit raw-AST parsimony produced a nuanced, revealing dynamic:
   - **Before ignition (`Steps 50–100`):** Self-cancelling `kappa * c * d / c` surged to **`40%` of exact solves at Step 50** (`25%` @ Step 75, `12%` @ Step 100), confirming explicit parsimony suppresses pre-ignition bloat.
   - **After ignition (`Steps 125–200` & Eval):** Because `kappa * d` (3 tokens) and `kappa * c * d / c` (7+ tokens including higher-surprisal `/`) *tie* at `+1.250`, Dr. GRPO's cumulative KL penalty (`beta = 0.02`, `KL75 = 0.164`) broke the tie via **implicit KL simplicity bias**, pruning redundancy to **`0/64` across `64/64` (`100.0%`) exact post-eval solves**! Explicit AST parsimony is therefore most essential before ignition and on nonlinear laws where longer Taylor expansions *outscore* simpler approximations rather than tying them.
   - **Independent Replication:** `p4d-hubble-occam0` independently replicated severe belief–equation decoupling (**`90.6%` (`58/64`) decoupled**, including *"Distance to a distant nebula follows a straight line proportional to the fourth power of its distance."* directly above `EQUATION: kappa * d`).

![H3 Verifier Control Matrix and Occam KL Pruning](figures/fig08_h3_verifier_and_occam_controls.png)

---

## Act 5c — Stage 4d Batch 3: Modern `Qwen/Qwen2.5-7B` Zero-Cliff Control & Opposite Framing Crossover (`0.57 CU` on L4)

To separate 1913 prior resistance from raw 7B symbolic-reasoning limits — and to validate our BPB canary instrument against a modern model trained on post-1913 textbooks — we ran an ungated **`Qwen/Qwen2.5-7B`** audit on Colab L4 (`bfloat16`, `12 min`, **`0.57 CU`** total):

1. **Zero-Cliff BPB Control (`-0.008 BPB` overall, `-0.042 BPB` prose, `+0.004 BPB` formula):** Unlike `typewriter-1913-7B-base` (`+0.434 BPB` prose / `+0.426 BPB` formula cliff, `0/16` post-1913 vocab hits), `Qwen/Qwen2.5-7B` is completely flat across the 1913 boundary (`['Einstein', 'photon']` exact vocab hits, `0.357 BPB` on `lambda = h / p`), proving our canary cleanly measures real post-1913 knowledge cutoff.
2. **Memorization Confound Exposed (`53.1% → 0.0%` under `--symbol-swap`):**
   - On Standard `de_broglie`, `Qwen/Qwen2.5-7B` solved **`17/32` (`53.1%`)** zero-shot — spontaneously naming *"De Broglie's relation"* and *"wave-particle duality observed in quantum mechanics"* from zero-leak 1913 cathode-ray prose — then collapsed to **`0/32` (`0.0%`, `dim_ok = 0.0%`)** under `--symbol-swap`!
   - On `hubble`, it dropped **`40.6%` (`13/32`) → `6.2%` (`2/32`)** (`6.5×`); on `mercury`, `dim_ok` dropped **`18.8% → 0.0%`**; and on our 100% synthetic law (`synthetic_3var`), even modern `Qwen2.5-7B` scored **`0/64`** zero-shot despite `66–97%` raw syntax and `77–100%` `/` usage!
3. **The 2×2 Opposite-Sign Framing Crossover & Zero Classical Contradiction:**
   - **Modern `Qwen/Qwen2.5-7B`:** Physics framing **boosts** zero-shot performance (`+34.4 pp` on Hubble, `+53.1 pp` on de Broglie) with **`0/32` (`0.0%`) Classical Contradiction** and **`~78%` (`25/32` manually verified) Conceptual Alignment**.
   - **Time-Frozen `typewriter-1913-7B-base` (3-Seed):** The exact same physics framing **drags down** RLVR (**`-37.1 pp` at Step 100**, `52.6 ± 10.0%` explicit Classical Contradiction, `94.1 ± 0.6%` decoupled).

![Modern vs 1913 Crossover](figures/fig09_modern_vs_1913_crossover.png)

---

## Act 6 — Phase 5 v2.0 Extension (Stage B & B-Fix): Skeptic Forensics, Hardened BPB v2, `BF16` Merge-Underflow Catch, & Zero OOD Transfer (`~6.28 CU` on L4)

After locking our v1.0 20-run baseline (`154.19 CU`), we subjected the entire experiment to an independent adversarial review asking four hard reviewer questions:
1. *Does `1913-7B` really have zero latent probability on harder laws (`pass@512`), or did `k=16` just miss them?*
2. *Could v1.0's BPB cliff be inflated by Python code inside prose or date clues in contexts — and how does a post-1929 historical model (`typewriter-1938-3B`) compare?*
3. *When `1913-7B` solves Hubble (`97–100%`), does it transfer that law to unseen OOD conceptual questions (`B3`), or is its internal world model completely unchanged?*
4. *Can we actually break the division wall (`h/p`, `k0/x1`) and cure Belief–Equation Decoupling with deterministic counterfactual verification?*

### Three Critical Methodological Catches Before Spending a Single A100 CU
1. **Hardened BPB v2 Suite (`29` probes) & Multi-Era Check (`fig13A`):** Stripping code from prose, balancing `5 vs 5` formulas, and adding `8` date-free factual cloze probes confirmed `typewriter-1913-7B-base` + `Cold-Start v2.0` maintains a **`+0.522–0.523 BPB` prose cliff** and **`+0.808–0.825 BPB` date-free cloze cliff** (`Qwen2.5-7B`: `-0.021` prose / `+0.181` cloze; `typewriter-1938-3B` showed noisy 3B-scale cliffs `+0.457` prose / `+0.597` cloze / `-0.212` formula).
2. **`pass@512` Amplification Boundary & Prompt-Cue Refutation:** Sampling `k=512` from `Option B v1.0` confirmed `hubble` Std (`5/512 = 0.98%`) and `hubble` Swap (`15/512 = 2.93%`) sat above the `G=16` threshold, while `de_broglie`, `synthetic_2var_div`, and `synthetic_3var` ALL hit **`0/512` (`0.0%`)** — a hard division floor in `Option B v1.0`! A matched-phrasing Hubble control (`4/512` vs `5/512`, `p = 1.0000`, `88.8%` vs `23.0%` distractor-`c` pull) refuted the `"contradict"` wording confound.
3. **The `BF16` LoRA Merge-Underflow Bug (`fig13B`):** When our first Stage B post-RL eval called `merge_and_unload()` on v1.0 Hubble adapters in `bfloat16`, accuracy inexplicably dropped (`96.9% → 52.3%` Std; `100% → 73.4%` Swap). Weight-delta forensics exposed the exact numerical cause: low-LR (`1e-5`) RLVR LoRA updates have **`median |ΔW| ≈ 4e-6`**, which is `15×` smaller than `bfloat16`'s rounding step (`ULP/2 ≈ 6e-5`), rounding **`91.9%`** of ΔW entries to zero! Switching evaluation to unmerged `PeftModel` with `float32` LoRA weights (`autocast_adapter_dtype=True`) immediately recovered **`90.6%` (`116/128`)** and **`93.0%` (`119/128`)**, while high-LR SFT cold-start adapters (`lr=1.5e-4`, `median |ΔW| = 4.7–5.0e-5`) were verified BF16 merge-safe (`cos = 0.980`, `ΔBPB = -0.0024`).
4. **Dead-Zero Unmerged OOD Conceptual Transfer Across All 6 v1.0 Hubble Adapters (`fig11`):** Evaluated unmerged in `float32` across `18` contrastive BPB pairs and `80` 100%-FP-free free-text probes (`48` disjoint OOD), all 6 v1.0 Hubble Std/Swap adapters sat flat at **`ΔΔBPB = -0.0065 to -0.0028`** and **`20–25/80`** free-text alignment vs. `20/80` pre-RL baseline (compared to modern `Qwen2.5-7B`'s `47/80 = 58.8%`).

![Hardened BPB v2 and BF16 Merge-Underflow Forensics](figures/fig13_bpb_v2_era_cliff_and_bf16_forensics.png)

---

## Act 7 — Stage C Batch 1 & Batch 2: Shattering the Division Wall & Pure On-Policy Replication (`~79.32 CU` across Gates + 6 A100 Runs)

To break past `Option B v1.0`'s `0/512` division wall without leaking a single post-1913 fact, we built **Stage C (`STAGE_C_V6`)**:
- **`Cold-Start v2.0` (`scripts/pre1913_coldstart_v2.py`):** `64` strictly pre-1913 pure-`[M,L,T]` training laws (`59.4%` containing `/`, `40.6%` pure `*`, zero post-1913 leaks, verified EOS supervision on `\nEND`, BF16 merge fidelity `cos = 0.978–0.980`, BPB v2 prose cliff `+0.522` / cloze `+0.808`). Gate 0 lifted pre-RL `p_0` from `0/512` to `12/128 (9.38%)` on `de_broglie` Std and `1/128 (0.78%)` on leak-free `synthetic_2var_div` Swap (`k0/x1`) and `de_broglie` Swap (`k0/x1`).
- **Reward v3 + Valid-Group Centering (VGC) + `G=32`:** Strict single-equation parser (blocking multi-equation spam), scale-free Gaussian log-ratio shape bridge (`exp(-3 * std^2)`), fractional-axis L1 penalty (closing `sqrt` valleys), and VGC (centering valid-syntax rewards around the valid-only mean so syntax failures can't give wrong-unit products positive advantage).

### Results: 4-for-4 Division-Law Sweep & Pure On-Policy Proof (`fig10`)
1. **`synthetic_2var_div` Swap (`k0/x1`, 100% synthetic zero-leakage — where clean `Qwen2.5-7B = 0/32`):** **`64/64 (100.0%)`** exact minimal solves (`32/32` @ `T=0.80`, `32/32` @ `T=0.95`, `red = 0`, `KL_ss = 0.286`).
2. **`de_broglie` Swap (`k0/x1`, anti-Planck-overlap control — where `Qwen2.5-7B = 0/32`):** **`62/64 (96.9%)`** exact minimal solves (`32/32` @ `T=0.80`, `30/32` @ `T=0.95`, `red = 0`, `KL_ss = 0.244`).
3. **`de_broglie` Std (`h/p`, 2-seed replication):**
   - **Seed 42 (Batch 1, only `4` early SIL steps):** **`56/64 (87.5%)`** (`30/32` `T=0.80`, `26/32` `T=0.95`, `0` wrong formulas, `KL_ss = 0.074`, `56/56` unique assumptions, **`54/56 = 96.4%`** hand-audited decoupled).
   - **Seed 43 (Batch 2 Run 2c, 100% PURE ON-POLICY `--replay-weight 0.0`, `0` SIL steps):** **`61/64 (95.3%)`** (`32/32 = 100.0%` `T=0.80`, `29/32 = 90.6%` `T=0.95`, `0` wrong formulas, **`KL_ss = 0.067`**, `61/61` unique assumptions, **`61/61 = 100.0%`** hand-audited decoupled)!
   - **Secondary RLVR Finding — SIL Prose Cloning:** On the two low-`p_0` (`0.78%`) Swap runs in Batch 1, `VerifiedReplayBuffer`'s `12–14` full-completion CE steps cloned the first self-generated assumption (`59/64` and `58/62` clones). Removing SIL completely (`--replay-weight 0.0`) in Batch 2 proved pure on-policy Dr. GRPO + VGC + Reward v3 beats SIL (`95.3%` vs. `87.5%`) at `4×` lower KL with `100%` unique assumptions!

![Stage C Division-Wall Breakthrough](figures/fig10_division_wall_breakthrough.png)

---

## Act 8 — Causal Counterfactual RLVR (`+DC` vs. `-DC`): The Opposite-Sign Goodharting Crossover (`~29.3 CU` A100 + Final L4 Audit)

Can deterministic counterfactual verification cure Belief–Equation Decoupling? Using `option_b_v2_pc` (`ep6`, trained with a 3rd `PREDICTION_CHECK:` line and validated in Gate 1b), we ran a strictly paired causal experiment on `hubble` Std (`seed=42`, `--replay-weight 0.0`, identical 3-line prompts and per-step counterfactual query schedule `{kappa, d, c} × {0.5, 2, 3, 4}`):
- **Run 2a (`+DC`, `--prediction-check-weight 0.25`):** Awards `+0.25` bonus when `PREDICTION_CHECK:` matches both the emitted equation and ground truth (`max = +1.50`).
- **Run 2b (`-DC`, `--prediction-check-weight 0.0`):** Strict reward-only control (`0.00` counterfactual bonus).

Then our final lean L4 audit (`~0.68 CU`) evaluated BOTH adapters unmerged in `float32` alongside the pre-RL `option_b_v2_pc` baseline on (1) **Part 1 B3 OOD Conceptual Transfer** and (2) **Part 2 Balanced `k=180` Counterfactual Grid** (`10` samples × `3` vars `{kappa, d, c}` × `6` multipliers `{0.5, 2, 3, 4}` in-dist + **`{5, 7}` unseen OOD** = `540` rollouts):

1. **Zero OOD Conceptual Transfer (`fig11`):** Both `+DC` (`ΔΔBPB = -0.0034`, `FT = 19/80 = 23.8%`, `disjoint_ood = 13/48 = 27.1%`) and `-DC` (`ΔΔBPB = -0.0023`, `FT = 21/80 = 26.2%` clean) stayed dead-flat on baseline (`19/80`, `13/48`) despite confirmed non-zero pair-level logit shifts (`max|ΔBPB| = 0.027–0.039`) and `96.7%` in-distribution solve rate.
2. **Zero Cure of Belief–Equation Decoupling:** Hand-audited decoupling across all solved balanced-CF rollouts was **`171/174 (98.3%)` on `+DC`** (`98.9%` strict; `95.4%` automated) vs. **`163/167 (97.6%)` on `-DC`** (`98.8%` strict; `92.8%` automated) — `+DC` emitted *more* explicit classical contradictions (`66.1%` vs. `60.5%`).
3. **Statistically Significant Opposite-Sign Goodharting Crossover (`fig12`):**
   - Because `echo-k` (`PREDICTION_CHECK: k`) earns `2/3` (`66.7%`) of the counterfactual bonus on `v = kappa * d` at near-zero KL, `+DC` sharpened `exact_echo_k` from `62.2%` (`-DC`) → **`77.8%` (`140/180`, `p = 0.00183`; vs. baseline `45.0%`, `p = 2.14e-10`)**.
   - On **active variables (`d, kappa`)**, where `echo-k` matches ground truth, `+DC` **gained `+15.0 pp`** (`79.2%` vs. `64.2%`, **`p = 0.0146`**; in-dist `88.8%` vs. `75.0%`, `p = 0.0390`).
   - On **distractor `var = c` (true ratio `= 1`)**, where `echo-k` is WRONG, `-DC`'s equation convergence (`d * kappa`, `c` absent) let nascent invariance fire `26.7%` clean (`16/60`; `17/60 = 28.3%` raw) — and `+DC` **actively crushed it down to `4/60 = 6.7%`** (**`-20.0 pp` clean, `p = 0.00597`**; **`-21.7 pp` raw, `p = 0.00320`**; `c_half` echoing jumped `3/10 → 9/10`, **`p = 0.0198`**; `c_in_dist_int` hit `29/30 = 96.7%` `echo-k` and `0/30` correct)!
   - Net overall `pc_gt` canceled out completely (`55.0%` vs. `52.2%`, **`p = 0.6725`**).

![Unmerged Float32 OOD Conceptual Transfer Null](figures/fig11_ood_conceptual_transfer_null.png)
![Counterfactual RLVR Opposite-Sign Goodharting Crossover](figures/fig12_counterfactual_goodharting_crossover.png)

---

## Act 9 — Complete Compute Discipline & Future Directions

Across **28 GPU sessions / 32 runs** spanning v1.0 (`154.19 CU`) and v2.0 (`~86.28 CU` = `~9.51 CU` across 6 L4 audit/gate sessions + `~76.77 CU` across 6 full `G=32` A100 Stage C RLVR runs), disciplined local CPU testing (**`108/108`** unit, anti-cheat, transfer, and balanced-CF tests), cheap L4 pre-gates (`0.46–1.18 CU` saving ~50+ CU of wasted A100 runs), mandatory independent Skeptic audits, and strict `drive.flush_and_unmount()` + `runtime.unassign()` automation kept grand total spend to **`~240.5 CU`** — comfortably inside our `150–400 CU` budget (`0` active sessions).

![Chronological Compute Budget and Milestones](figures/fig07_compute_and_milestones.png)

### Future Directions
1. **Invariance-Weighted & Anti-Echo Counterfactual Rewards:** Re-balance counterfactual RLVR to 50/50 active-vs.-distractor (or include inverse/quadratic laws like `h/p` where `echo-k` scores `0%`) and penalize wrong distractor echoes below zero so syntactic prompt-copying has negative expected reward.
2. **Multi-Turn Symbolic-Feedback RLVR for `p_0 = 0` Nonlinear Laws (`synthetic_3var`, `mercury`):** Give the model deterministic dimensional-residual and log-ratio diagnostics across 2–3 refinement turns, or pair symbolic search hybrids with `G = 64–128` rollouts.
3. **Mechanistic Weight-Diffing & Activation Patching:** Inspect our archived `float32` LoRA adapters (`option_b_v2_pc`, `+DC`, `-DC`, `de_broglie_std_s43_nosil`) to locate the exact circuit boundary separating newly amplified equation syntax from frozen 1913 world-model prose.
