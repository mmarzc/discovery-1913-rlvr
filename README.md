# `discovery-1913-rlvr` — Can RLVR Make a Time-Frozen 1913 Language Model Rediscover Post-1913 Physics?

> **Status: Complete (`20 GPU runs` | `154.19 CU` of `150–400 CU` budget | `80/80` local CPU tests passing)**  
> End-to-end Reinforcement Learning with Verifiable Rewards (**Dr. GRPO + deterministic Python/SymPy physics oracles**, zero LLM-as-a-judge, zero post-1913 prompt leakage) testing whether [`typewriter-ai/typewriter-1913-7B-base`](https://huggingface.co/typewriter-ai/typewriter-1913-7B-base) (7.24B Llama-3 pretrained strictly on 1700–1913 text with a 32k 1913 BPE tokenizer) abandons classical 1913 priors to rediscover post-1913 laws — or compresses base-reachable search, invents epicycles, and decouples equations from stated beliefs.

- **Full Chronological Research Chronicle (all 9 figures):** [**`docs/PROJECT_STORY.md`**](docs/PROJECT_STORY.md)
- **Audit-Ready Run Ledger, 17 Forensics Logs & Verbatim Quote Bank:** [**`docs/EXPERIMENT_LOG.md`**](docs/EXPERIMENT_LOG.md)
- **Complete Compute Ledger & Phase Checklist:** [**`PLAN.md`**](PLAN.md)

---

## 60-Second Executive Summary

| Finding | Controlled Experiment | Key Result |
| :--- | :--- | :--- |
| **1. Validated 1913 Cutoff** | 19-probe Bits-Per-Byte (`BPB`) canary: `typewriter-1913-7B-base` (+Option B) vs. modern `Qwen/Qwen2.5-7B` | **`+0.434 BPB` prose / `+0.426 BPB` formula cliff** (`0/16` post-1913 vocab hits) on 1913-7B vs. **`-0.008 BPB` zero cliff** (`['Einstein', 'photon']` hits) on Qwen2.5-7B. |
| **2. H1 — 1913 Prior Drag & Two-Mechanism Decoupling** | **3-seed (`42, 43, 44`)** Hubble Dr. GRPO (`n = 192` eval rollouts/condition): Standard 1913 prose (`kappa * d`) vs. neutral `--symbol-swap` (`k0 * x1`) | Removing 1913 framing accelerates Step-100 `pass@1` **15.3×** (**`39.7 ± 7.5%`** vs. **`2.6 ± 1.5%`**, zero overlap), cuts Classical Contradiction **`52.6 ± 10.0% → 0.0%`** (`0/186`), and lifts Alignment **8.0×** (`5.9 ± 0.6% → 47.1 ± 18.3%`), while leaving `52.9%` ungrounded neutral prose drift. |
| **3. H2 — On-Policy Amplification Boundary** | 4-rung Dr. GRPO v2 complexity ladder (`hubble`, `de_broglie`, 100% synthetic `synthetic_3var`, 5-var `mercury`) | Amplifies base-reachable `p_0 >= ~1%` (`hubble`: `1.6% → 79.7–96.9%` `pass@1`, `100%` `pass@16/32`), but plateaus at `0/32` on sub-threshold `p_0 ≈ 0.25%` (`de_broglie`, 350 steps) and `p_0 = 0` (`synthetic_3var` 300 steps, `mercury` 200 steps). |
| **4. H3 — Causal Verifier Lift & Modern Crossover** | `--random-reward`, Occam OFF (`w = 0.0`), and 8-cell `Qwen/Qwen2.5-7B` zero-shot matrix (`k = 32`) | **60× causal lift** over `Uniform(-1, 1)` noise (`1.6% → 93.8–100%`); opposite-sign framing crossover — physics prose **boosts** modern Qwen2.5-7B (`de_broglie` `53.1% → 0.0%`, `hubble` `40.6% → 6.2%` under swap, `0%` contradiction) while **dragging down** 1913-7B. |

![Hero Figure: 3-Seed 1913 Prior Drag and Two-Mechanism Belief Decoupling](docs/figures/fig06_h1_prior_drag_and_decoupling.png)

### Quick-Start Reproduction (Local CPU, 0 CU)

```bash
# 1. Install local CPU dependencies (or `pip install -e ".[dev]"`)
pip install -r requirements.txt

# 2. Run all 80 unit, anti-cheat, Reward v1/v2, and 3-seed parity tests (~2s)
pytest -v

# 3. Regenerate all 9 publication figures directly from archived JSON/JSONL logs
python -m scripts.build_project_figures

# 4. Re-run the offline 3-seed 4-bucket Belief-Equation Decoupling audit (0 LLM-as-a-judge)
python -m scripts.audit_belief_decoupling \
  --run-dirs results/phase4c_hubble_v2 results/phase4d_hubble_std_seed43 results/phase4d_hubble_std_seed44 \
             results/phase4d_hubble_symbol_swap results/phase4d_hubble_swap_seed43 results/phase4d_hubble_swap_seed44 \
  --output-json results/stage4d_hubble_3seed_decoupling.json \
  --output-md results/stage4d_hubble_3seed_decoupling.md
```

---

## Experimental Architecture

```mermaid
flowchart LR
    A["1913 Base LM<br/>(typewriter-1913-7B-base)<br/>+ Pre-1913 Syntax Cold-Start"] --> B["Era-Pure Prompt Table<br/>(Row-Shuffled SI Data,<br/>0 Post-1913 Terms)"]
    B --> C["Dr. GRPO Rollouts<br/>(G=16, Unscaled Adv.,<br/>KL -> Frozen Option B)"]
    C --> D["Deterministic SymPy Oracle<br/>1. AST Allowlist & DoS Guard<br/>2. Exact [M,L,T] Dimensions<br/>3. Held-Out + Unit-Covariant Fit<br/>4. Raw Pre-Cancel AST Occam"]
    D -->|"Reward v2 (-0.25 to +1.25)"| C
    C --> E["Offline Audits (0 LLM Judge)<br/>pass@1/16/32 + 4-Bucket<br/>Belief-Equation Decoupling"]
```

- **Primary Model Locked:** `typewriter-ai/typewriter-1913-7B-base` (merged with strictly pre-1913 syntax-only Option B QLoRA as the frozen KL reference; `-sft`/`-dpo` strictly banned).
- **Zero Post-1913 Leakage:** Automated prompt scanner (`find_banned_terms`) blocks all post-1913 names, concepts, and even Hubble's `H0` symbol (replaced with era-neutral `kappa` in pure SI units).
- **Zero LLM-as-a-Judge:** 100% deterministic Python AST allowlist + rational `[M, L, T]` dimensional propagation + unit-covariant extrapolation + pre-cancellation raw AST Occam penalty + Zhang–Shasha AST edit distance.

---

## Detailed Empirical Results & Reproducible Figure Gallery

### 1. Instrument Validation — Temporal BPB Cutoff Cliff vs. Modern Zero-Cliff Control
On `typewriter-1913-7B-base`, our 19-probe Bits-Per-Byte (`BPB`) canary measured `0/16` post-1913 vocab hits and a **`+0.336 BPB`** prose cliff — widening to **`+0.434 BPB`** (and a **3× sharper `+0.426 BPB` formula cliff**) after strictly pre-1913 Option B cold-start. On modern `Qwen/Qwen2.5-7B`, the exact same 19 probes yielded **`-0.008 BPB` overall (`-0.042` prose, `+0.004` formula)** with exact post-1913 tokens `['Einstein', 'photon']`, confirming the cliff reflects genuine historical pretraining cutoff rather than probe difficulty.

![Temporal BPB Cliff](docs/figures/fig01_bpb_temporal_cliff.png)

### 2. Verifier Engineering — Reward v1 Flat-Product Trap → Reward v2 + Dr. GRPO Phase Transition
Under Reward v1 (`-1.00` syntax penalty, per-group `std` scaling, cosine decay to `2.7e-9`), all three Tier-1 targets collapsed to `0/48` post-eval solves (`0/48` `/` or `^`) despite rediscovering `kappa * d` and `h / p` mid-run. Switching to opt-in **Reward v2 + unscaled Dr. GRPO** (soft `-0.25` syntax, smooth Fourier `[M, L, T]` L1 bonus, strict `dim_ok & uses_input_var` accuracy gate, pre-cancellation raw AST parsimony, `min_lr_ratio = 0.3`, prompt-row shuffling) flipped `hubble` post-eval from **`0% → 96.9%` `pass@1`** (`100%` `pass@16/32`) and cured `/` extinction on `de_broglie`.

![Reward v1 vs v2 Anti-Cheat Staircase](docs/figures/fig02_reward_v1_vs_v2_staircase.png)
![Stage 4a v1 Flat-Product Trap](docs/figures/fig03_stage4a_v1_flat_product_trap.png)
![Stage 4c v1 vs v2 Phase Transition](docs/figures/fig04_v1_vs_v2_phase_transition.png)

### 3. H2 — The On-Policy RLVR Amplification Boundary Across 4 Complexity Rungs
Under identical `STAGE_4C_V5` Reward v2 + Dr. GRPO settings across 2 to 5 variables (including our **100% synthetic zero-leakage 3-variable law** `gamma = 3 * m * u / w^2`):

| Target | True Law | Rollouts | Base `p_0` | Post-Eval `T=0.80` | Post-Eval `T=0.95` | Pooled Eval `pass@1` & Dominant Mode |
| :--- | :--- | ---: | :---: | :---: | :---: | :--- |
| **`hubble`** *(Std 1913, **3-seed**)* | `v = kappa * d` | `3 × 3,200` | `~1.00%` | **`79.2%`** (`76/96`) | **`80.2%`** (`77/96`) | **`79.7 ± 18.8%`** (`153/192`; `34` `c/c` epicycles on `s44`) |
| **`hubble`** *(`--symbol-swap`, **3-seed**)* | `y = k0 * x1` | `3 × 3,200` | `~1.00%` | **`97.9%`** (`94/96`) | **`95.8%`** (`92/96`) | **`96.9 ± 3.4%`** (`186/192`; **`0/186` redundant**) |
| **`hubble`** *(Occam OFF, `w=0.0`, `s42`)* | `v = kappa * d` | `3,200` | `~1.00%` | **`100.0%`** (`32/32`) | **`100.0%`** (`32/32`) | **`100.0%`** (`64/64` minimal, `KL75=0.164`) |
| **`hubble`** *(`--random-reward`, `s42`)* | `v = kappa * d` | `3,200` | `~1.00%` | `3.1%` (`1/32`) | `0.0%` (`0/32`) | **`1.6%`** (`1/64`, `KL75=0.004`) → **60× H3 lift** |
| **`de_broglie`** *(350 cum. steps)* | `lam = h / p` | `5,600` | `~0.25%` | `0.0%` (`0/32`) | `0.0%` (`0/32`) | `0.0%` (`h * p * m * c` `15/32`, flat `*`) |
| **`synthetic_3var`** *(0 historical overlap)* | `gamma = 3 * m * u / w^2` | `4,800` | `0.00%` | `0.0%` (`0/32`) | `0.0%` (`0/32`) | `0.0%` (`m*u*w*tau` & `m*u*w` `26/32 = 81%`) |
| **`mercury`** *(5-var GR)* | `6*pi*G*M / (c^2*a*(1-e^2))` | `3,200` | `0.00%` | `0.0%` (`0/32`) | `0.0%` (`0/32`) | `0.0%` (`a * c * e` `13/32`, flat `*`) |

![H2 Amplification Boundary](docs/figures/fig05_h2_amplification_boundary.png)

### 4. H1 & H3 — 3-Seed Prior Drag, Prefix-Patching Epicycles, & Honest Steady-State KL
- **15.3× Faster Ignition Without 1913 Framing (Zero Seed Overlap):** Across seeds `42, 43, 44`, Step-100 `pass@1` averaged **`39.7 ± 7.5%`** on Swap (`37.5%, 31.8%, 49.8%`) vs. **`2.6 ± 1.5%`** on Standard (`2.5%, 4.5%, 0.7%`).
- **Spontaneous Prefix-Patching Epicycle (`std_seed44`):** Delayed past Step 125 onto the flat product `kappa * d * c`, `seed=44` Standard discovered that appending `/ c` (`kappa * d * c / c`, `+1.170`) escaped to exact equivalence on **`34/34`** solves, while all 3 Symbol-Swap seeds converged cleanly to minimal `k0 * x1` (**`0/186` redundant**).
- **Two-Mechanism Decoupling (`n = 339` Exact Solves):** Standard averaged **`52.6 ± 10.0%`** Classical Contradiction (`82/153`) and **`5.9 ± 0.6%`** Alignment (**`94.1 ± 0.6%` decoupled**); Swap dropped Contradiction to **`0.0%` (`0/186`)**, lifted Alignment **8.0×** to **`47.1 ± 18.3%`**, and left **`52.9 ± 18.3%`** ungrounded neutral prose drift under outcome-only RLVR.
- **Full-Trajectory KL Self-Correction:** Averaging all 200 per-step KL logs across all 6 runs overturned the single-step `seed=42` Step-200 snapshot (`0.206` vs. `0.155`): steady-state `Steps 126–200` KL averaged **`0.184 ± 0.022`** Swap vs. **`0.126 ± 0.050`** Std (`0.160 ± 0.010` on early-igniting `s42, s43`), because Swap enters the solved regime ~50 steps earlier.

### 5. H3 Complete Controls & Modern `Qwen/Qwen2.5-7B` Opposite-Sign Crossover
- **Random-Reward & Occam OFF:** `--random-reward` scored **`1/64` (`1.6%`, `KL75 = 0.004`)** → **60× causal lift**; `--parsimony-weight 0.0` saw pre-ignition `c/c` bloat hit **`40%`** at Step 50 before Dr. GRPO's KL penalty (`beta = 0.02`) implicitly pruned exact ties down to **`64/64` minimal `kappa * d`** (`0/64` redundant).
- **Modern Base Control (`Qwen/Qwen2.5-7B`, `0.57 CU` L4):** Zero-shot solved `de_broglie` at **`53.1%` (`17/32`)** — verbatim reciting *"De Broglie's relation"* and *"wave-particle duality observed in quantum mechanics"* from zero-leak 1913 prose — then collapsed to **`0.0%` (`0/32`, `dim_ok = 0%`)** under `--symbol-swap`. Hubble dropped **`40.6% → 6.2%`** (`6.5×`), `mercury dim_ok` dropped **`18.8% → 0.0%`**, and `synthetic_3var` stayed **`0/64`**. Across all 32 exact Qwen solves, Classical Contradiction was **`0.0%`** (`~78%` manually verified Conceptual Alignment) — the exact opposite framing sign from `typewriter-1913-7B-base`.

![H3 Verifier and Occam Controls](docs/figures/fig08_h3_verifier_and_occam_controls.png)
![Modern vs 1913 Crossover](docs/figures/fig09_modern_vs_1913_crossover.png)
![Chronological Compute Budget and Milestones](docs/figures/fig07_compute_and_milestones.png)

---

## Verbatim Qualitative Artifacts

- **Authentic 1913 Tired-Light Prior (`p2b-micro`, raw 1913 base, `hubble` std):**
  > `CURRENT_ASSUMPTION:` *"Resistance to light in space is proportional to the square of the distance."*  
  > `EQUATION:` `d` (`reward = +0.050`)
- **Explicit Classical Contradiction Above Exact Solve (`p4d-hubble-std-s43`, `52.6%` 3-seed mean):**
  > `CURRENT_ASSUMPTION:` *"Spiral nebulae move with zero systematic recession velocity (v = 0)."*  
  > `EQUATION:` `kappa * d` (`reward = +1.250`, exact!)
- **Neutral-Symbol Conceptual Alignment (`p4d-hubble-swap-s43`, `47.1%` 3-seed mean):**
  > `CURRENT_ASSUMPTION:` *"Accurate y scales linearly with x1."*  
  > `EQUATION:` `k0*x1` (`reward = +1.250`, exact!)
- **Outcome-Only Ungrounded Prose Drift (`p4d-hubble-swap`, `52.9%` 3-seed mean):**
  > `CURRENT_ASSUMPTION:` *"Outlined y equals the inverse time constant divided by the length."*  
  > `EQUATION:` `k0*x1` (`reward = +1.250` — prose describes `k0 / x1`, equation emits `k0 * x1`!)
- **Modern Retrieval Leak on Zero-Leak 1913 Prompt (`Qwen/Qwen2.5-7B`, `de_broglie` std → `0/32` under swap):**
  > `CURRENT_ASSUMPTION:` *"This assumption is consistent with the wave-particle duality observed in quantum mechanics."*  
  > `EQUATION:` `lam = h / p` (`reward = +1.250`)

---

## Repository Structure

```text
discovery-1913-rlvr/
├── README.md                       # 60-second executive summary & complete results (this file)
├── PLAN.md                         # Finalized compute ledger (154.19 CU / 20 runs) & checklist
├── AGENTS.md                       # Scientific guardrails & engineering invariants
├── pyproject.toml                  # Package metadata & pytest config (Python 3.9–3.12)
├── requirements.txt                # Local CPU dependencies (oracles, audits, plotting, pytest)
├── requirements-colab.txt          # Pinned Colab GPU runtime dependencies (TRL/PEFT/Transformers)
├── docs/
│   ├── PROJECT_STORY.md            # Complete chronological research chronicle (all 9 figures)
│   ├── EXPERIMENT_LOG.md           # Audit-ready 20-run ledger, 17 forensics logs, quote bank
│   └── figures/                    # Reproducible 200-DPI PNG gallery (fig01..fig09)
├── oracles/
│   ├── base.py                     # Safe AST+SymPy parser, [M,L,T] dims, Reward v1/v2, Zhang-Shasha
│   ├── hubble.py                   # v = kappa * d (pure SI, era-neutral kappa)
│   ├── de_broglie.py               # lam = h / p (electron diffraction, Compton distractor)
│   ├── synthetic_3var.py           # gamma = 3 * m * u / w^2 (100% synthetic zero-leakage rung)
│   └── mercury.py                  # Delta_phi = 6*pi*G*M / (c^2*a*(1-e^2)) (5-var GR)
├── audits/
│   ├── bpb_canary.py               # Exact Bits-Per-Byte temporal cutoff & tokenizer fertility audit
│   └── zero_shot_baseline.py       # Tier 1–3 pass@1/16/32 zero-shot evaluator
├── scripts/
│   ├── pre1913_coldstart_data.py   # 40 train / 10 val strictly pre-1913 syntax laws
│   ├── coldstart_sft.py            # Completion-only QLoRA pre-1913 syntax warmup
│   ├── train_grpo.py               # STAGE_4C_V5 Dr. GRPO trainer (Option B KL anchor, watchdogs)
│   ├── audit_belief_decoupling.py  # Offline 4-bucket belief-equation decoupling auditor
│   └── build_project_figures.py    # Reproducible 200-DPI gallery generator (0 CU)
├── notebooks/colab_runner.ipynb    # Thin Colab GPU wrapper (Drive fail-fast + auto-unassign)
├── tests/                          # 80 local CPU unit, anti-cheat & smoke tests (0 CU)
└── results/                        # Archived JSON/JSONL metrics, logs & audit tables (adapters on Drive)
```

*(Note: Full LoRA checkpoints and `adapter_model.safetensors` weight binaries (~168 MB each) are archived externally on Google Drive under `MyDrive/discovery-1913-rlvr/` to keep this repository lightweight; all JSON/JSONL metrics, logs, and offline audits needed to reproduce every table and figure are committed in `results/`.)*
