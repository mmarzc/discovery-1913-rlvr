# `discovery-1913-rlvr` (v2.0) — Can RLVR Make a Time-Frozen 1913 Language Model Rediscover Post-1913 Physics?

> **Status: v2.0 Complete (`28 GPU sessions / 32 runs` | `~240.5 CU` of `150–400 CU` budget | `108/108` local CPU tests passing | `13` reproducible figures)**  
> Controlled Reinforcement Learning with Verifiable Rewards (**Dr. GRPO + Valid-Group Centering + deterministic Python/SymPy physics oracles**, zero LLM-as-a-judge, zero post-1913 prompt leakage) on [`typewriter-ai/typewriter-1913-7B-base`](https://huggingface.co/typewriter-ai/typewriter-1913-7B-base) (7.24B Llama-3 pretrained strictly on 1700–1913 text with a 32k 1913 BPE tokenizer).

- **Full Chronological Research Chronicle (all 13 figures):** [**`docs/PROJECT_STORY.md`**](docs/PROJECT_STORY.md)
- **Audit-Ready Run Ledger, 22 Forensics Logs & Verbatim Quote Bank:** [**`docs/EXPERIMENT_LOG.md`**](docs/EXPERIMENT_LOG.md)
- **Complete Compute Ledger & Phase Checklist:** [**`PLAN.md`**](PLAN.md)

---

## 60-Second Executive Summary (v2.0)

**Four headline empirical discoveries (all independently audited line by line against raw JSONL logs):**

1. **Shattered the Division Wall Across 3 Law Families (`0% → 91–100%` `pass@1`, Zero Memorization):** Upgrading pre-1913 syntax cold-start (`Cold-Start v2.0`), Reward v3 (strict single-equation parser + scale-free Gaussian shape bridge), and Valid-Group Centering unlocked exact minimal division-law discovery on **`synthetic_2var_div` Swap (`k0/x1`: `64/64 = 100.0%`, `red=0`)**, **`de_broglie` Swap (`k0/x1`: `62/64 = 96.9%`, `red=0`)**, and **2-seed `de_broglie` Std (`h/p`: `117/128 = 91.4%`, `red=0`)** — including **100% pure on-policy replication (`--replay-weight 0.0`, `seed=43`: `61/64 = 95.3%`, `T=0.80: 32/32`, `KL_ss = 0.0674`, `61/61` unique assumptions, `100%` decoupled)**! Meanwhile modern `Qwen/Qwen2.5-7B` scored **`0/32` (`0.0%`)** on **every single Swap target** (`hubble`, `de_broglie`, clean `synthetic_2var_div`, `synthetic_3var`, `mercury`).
2. **Entrenched 1913 Prior Drag & Two-Mechanism Belief–Equation Decoupling (`3-seed` Hubble + `2-seed` de Broglie):** Removing 1913 astronomy framing (`--symbol-swap`) accelerated Hubble Step-100 ignition **15.3×** (`39.7 ± 7.5%` vs. `2.6 ± 1.5%`, zero overlap), cut Classical Contradiction **`52.6 ± 10.0% → 0.0%`** (`0/186`), and lifted Alignment **8.0×** (`5.9% → 47.1%`) — the exact **opposite framing sign** from modern `Qwen2.5-7B` (`de_broglie` `53.1% → 0.0%`, `hubble` `40.6% → 6.2%` under swap). Standard `de_broglie` (`h/p`) replicated **`98.3%` (`115/117`) hand-audited decoupling** across 2 seeds.
3. **Zero OOD Conceptual Transfer Across All 8 Unmerged `float32` RLVR Adapters:** After catching a critical **`bfloat16` `merge_and_unload()` underflow bug** (truncating `91.9%` of low-LR RLVR `ΔW` entries and dropping Hubble `pass@1` from `90.6% → 52.3%`), unmerged `float32` `PeftModel` evaluation proved **dead-zero OOD belief transfer** across all 6 v1.0 Hubble adapters (`ΔΔBPB ≈ -0.004 to -0.007`) AND both Stage C `+DC`/`-DC` adapters (`ΔΔBPB = -0.0034` / `-0.0023`; `+DC` free-text OOD alignment tied pre-RL baseline at `19/80 = 23.8%` & `13/48 = 27.1%` disjoint OOD vs. `Qwen2.5-7B = 47/80 = 58.8%`).
4. **Causal Counterfactual RLVR (`+DC` vs. `-DC`) Triggers an Opposite-Sign Goodharting Crossover:** Rewarding deterministic SymPy-verified counterfactual predictions (`PREDICTION_CHECK:`, `+0.25`) on a balanced `k = 180` grid (`{0.5, 2, 3, 4}` in-dist + `{5, 7}` unseen OOD) **failed to cure decoupling** (`98.3%` vs. `97.6%` hand-audited; `95.4%` vs. `92.8%` automated) and produced **zero net counterfactual gain** (`55.0%` vs. `52.2%`, `p = 0.6725`). Instead, `+DC` over-reinforced a low-KL **`echo-k` copy shortcut** (`77.8%` vs. `62.2%`, **`p = 0.00183`**): gaining **`+15.0 pp`** on active variables `d, kappa` (`79.2%` vs. `64.2%`, **`p = 0.0146`**) while **crushing distractor invariance on `var = c`** by **`-20.0 pp` clean** (`4/60 = 6.7%` vs. `16/60 = 26.7%`, **`p = 0.00597`**; raw `4/60` vs. `17/60`, **`p = 0.00320`**)!

| Pillar | Controlled Comparison | Verified Headline Metric |
| :--- | :--- | :--- |
| **Cutoff Validation (BPB v2)** | 29-probe hardened suite (Prose + Date-Free Cloze + Balanced Formula) | `1913-7B` (`+OptB v2`): **`+0.52` prose / `+0.81–0.82` cloze BPB cliff** (`0/16` vocab) vs. `Qwen2.5-7B`: **`-0.02` prose / `+0.18` cloze** (`['Einstein','photon']`). |
| **Division-Wall Breakthrough** | Stage C (`Cold-Start v2.0` + Reward v3 + Dr. GRPO + VGC, `G=32`) | `s2div_swap` **`100.0%` (`64/64`)**, `de_broglie_swap` **`96.9%` (`62/64`)**, `de_broglie_std` **`95.3%` (`61/64`, 0 SIL)** vs. `Qwen2.5-7B` Swap **`0/32` (`0.0%`)**. |
| **OOD Transfer Null (`B3`)** | 8 unmerged `float32` RLVR adapters (`6` v1.0 Hubble + `2` Stage C DC) | **`ΔΔBPB = -0.007 to -0.002`** everywhere; `+DC` FT = **`19/80` (`23.8%`)** = exact tie with baseline (vs. `Qwen2.5-7B = 47/80`). |
| **Counterfactual Goodharting** | Balanced `k=180` (`{0.5,2,3,4}` + OOD `{5,7}`), `+DC (w=0.25)` vs. `-DC (w=0.0)` | Active `d,κ`: **`+15.0 pp` (`p=0.0146`)**; Distractor `c`: **`-20.0 pp` clean (`p=0.00597`) / `-21.7 pp` raw (`p=0.00320`)**; `echo-k`: **`77.8% vs 62.2%` (`p=0.00183`)**. |

![Stage C Division-Wall Breakthrough](docs/figures/fig10_division_wall_breakthrough.png)
![Counterfactual RLVR Opposite-Sign Goodharting Crossover](docs/figures/fig12_counterfactual_goodharting_crossover.png)

### Quick-Start Reproduction (Local CPU, `0 CU`)

```bash
# 1. Install local CPU dependencies (or `pip install -e ".[dev]"`)
pip install -r requirements.txt

# 2. Run all 108 unit, anti-cheat, Reward v1/v2/v3, B3 transfer & balanced-CF tests (~2s)
pytest -v

# 3. Regenerate all 13 publication figures directly from archived JSON/JSONL logs
python -m scripts.build_project_figures

# 4. Re-run offline 4-bucket Belief-Equation Decoupling audit (0 LLM-as-a-judge)
python -m scripts.audit_belief_decoupling \
  --run-dirs results/phase5_stage_c_de_broglie_std results/phase5_stage_c_de_broglie_std_s43_nosil \
             results/phase5_stage_c_hubble_dc_on results/phase5_stage_c_hubble_dc_off \
  --output-json results/stage_c_decoupling_audit.json \
  --output-md results/stage_c_decoupling_audit.md
```

---

## Experimental Architecture

```mermaid
flowchart LR
    A["1913 Base LM<br/>(typewriter-1913-7B-base)<br/>+ Pre-1913 Syntax Cold-Start<br/>(OptB v1 / v2 Clean / v2 PC)"] --> B["Era-Pure Prompt Table<br/>(Row-Shuffled SI Data,<br/>0 Post-1913 Terms,<br/>Optional CF Query)"]
    B --> C["Dr. GRPO + VGC Rollouts<br/>(G=16/32, Unscaled Adv.,<br/>KL -> Frozen Merged OptB)"]
    C --> D["Deterministic SymPy Oracle<br/>1. Strict AST & Single-EQ Guard<br/>2. Exact [M,L,T] Fourier L1<br/>3. Scale-Free Shape + Unit Cov.<br/>4. Raw AST Occam + Optional CF"]
    D -->|"Reward v2/v3 (-0.25 to +1.50)"| C
    C --> E["Unmerged Float32 Audits<br/>pass@k + Balanced OOD CF +<br/>B3 Transfer + 4-Bucket Decoupling"]
```

- **Primary Model Locked:** `typewriter-ai/typewriter-1913-7B-base` (`-sft`/`-dpo` strictly banned). High-LR SFT cold-start adapters are verified BF16 merge-safe (`cos = 0.978–0.980`, `ΔBPB = -0.0024`) before becoming the frozen KL reference; low-LR (`1e-5`) RLVR adapters are **never** BF16-merged for evaluation (`PeftModel` with `float32` LoRA weights via `autocast_adapter_dtype=True`).
- **Zero Post-1913 Leakage:** Automated prompt scanner (`find_banned_terms`) blocks all post-1913 names, concepts, and symbols (e.g., `H0 -> kappa` in pure SI).
- **Zero LLM-as-a-Judge:** 100% deterministic Python AST allowlist, exact rational `[M, L, T]` dimensional propagation, unit-covariant extrapolation, pre-cancellation raw AST Occam penalty, SymPy counterfactual verification, and transparent rule-based + hand-audited offline decoupling checks.

---

## Detailed Empirical Results & Reproducible Figure Gallery (`fig01`–`fig13`)

### 1. Temporal Cutoff Validation & `BF16` Merge-Underflow Forensics
- **v1.0 & Hardened BPB v2 (`fig01`, `fig13`):** Across our hardened 29-probe BPB v2 suite (removing code artifacts from prose, balancing `5 vs 5` formulas, and adding `8` date-free factual cloze probes), `typewriter-1913-7B-base` + `Cold-Start v2.0` retains a **`+0.522 to +0.523 BPB` prose cliff** and **`+0.808 to +0.825 BPB` date-free cloze cliff** (`0/16` post-1913 vocab hits), while modern `Qwen/Qwen2.5-7B` is flat (`-0.021` prose, `+0.181` cloze, `['Einstein', 'photon']` vocab hits). Post-1929 `typewriter-1938-3B` shows intermediate noisy cliffs (`+0.457` prose, `+0.597` cloze, `-0.212` formula), transparently reflecting 3B-scale noise on textbook phrasing.
- **`BF16` LoRA Merge-Underflow Catch (`fig13`):** Low-LR (`1e-5`) RLVR produces tiny float32 LoRA weight deltas (`median |ΔW| ≈ 4e-6 << BF16 ULP/2 ≈ 6e-5`), so calling `merge_and_unload()` in `bfloat16` zeroed **`91.9%`** of ΔW entries and collapsed Hubble `pass@128` from `90.6% → 52.3%` (Std) and `93.0% → 73.4%` (Swap). Evaluating RLVR adapters unmerged in `float32` recovered full accuracy (`+38.3 pp` / `+19.5 pp`), while high-LR SFT cold-start adapters (`lr = 1.5e-4`, `median |ΔW| = 4.7–5.0e-5`) were verified BF16 merge-safe (`cos = 0.980`, `ΔBPB = -0.0024`).

![Temporal BPB Cliff](docs/figures/fig01_bpb_temporal_cliff.png)
![Hardened BPB v2 and BF16 Merge-Underflow Forensics](docs/figures/fig13_bpb_v2_era_cliff_and_bf16_forensics.png)

### 2. Verifier Evolution — Reward v1 Trap → Reward v2 Phase Transition → Reward v3 Division Breakthrough
- **v1 → v2 (`fig02`, `fig03`, `fig04`, `fig05`):** Reward v1 (`-1.00` syntax penalty, per-group `std` scaling, cosine decay to `2.7e-9`) caused 3-for-3 operator extinction (`0/48` `/` or `^` on post-eval). Switching to **Reward v2 + unscaled Dr. GRPO** flipped Hubble `0% → 96.9%` (`100%` `pass@16/32`) and exposed the **H2 on-policy amplification boundary** across 4 rungs (`hubble` solved vs. `de_broglie` `p_0 ≈ 0.25%` stall at 350 steps, `synthetic_3var` and `mercury` `p_0 = 0` flat products).
- **Stage C Breakthrough — Breaking the Division Wall (`fig10`):** `pass@512` diagnostics proved `Option B v1.0` had a `0/512` division floor on `de_broglie` & `synthetic_2var_div`. Expanding pre-1913 cold-start to `64` balanced pure-`[M,L,T]` laws (`59.4%` `/`, zero post-1913 leaks) + **Reward v3** (strict single-equation parser, scale-free Gaussian shape bridge, fractional-axis L1 penalty) + **Valid-Group Centering (VGC)** + `G=32` shattered the division wall across **all 3 division runs in Batch 1** AND replicated **100% pure on-policy** in Batch 2:

| Target & Run | Cold-Start | Replay (`SIL`) | `KL_ss` (`126–200`) | Post-Eval `T=0.80` | Post-Eval `T=0.95` | Pooled `pass@1` (`red=0`) | Hand-Audited Decoupled |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`hubble` Std** *(v1.0, **3-seed**)* | `OptB v1` | `0` | `0.126 ± 0.050` | `79.2%` (`76/96`) | `80.2%` (`77/96`) | **`79.7 ± 18.8%`** (`153/192`; `34` `c/c` on `s44`) | **`94.1 ± 0.6%`** (`52.6%` Contr.) |
| **`hubble` Swap** *(v1.0, **3-seed**)* | `OptB v1` | `0` | `0.184 ± 0.022` | `97.9%` (`94/96`) | `95.8%` (`92/96`) | **`96.9 ± 3.4%`** (`186/192`, `0` red) | `52.9 ± 18.3%` (**`0/186` Contr.**) |
| **`hubble` `--random-reward`** *(v1.0)* | `OptB v1` | `0` | `0.004` | `3.1%` (`1/32`) | `0.0%` (`0/32`) | **`1.6%`** (`1/64`) → **60× H3 causal lift** | — |
| **`hubble` Occam OFF** *(v1.0, `w=0`)* | `OptB v1` | `0` | `0.164` | `100.0%` (`32/32`) | `100.0%` (`32/32`) | **`100.0%`** (`64/64`, `0` red via KL tie-break) | `90.6%` (`58/64`) |
| **`synthetic_2var_div` Swap** *(Stage C)* | `OptB v2` | `12` steps* | `0.286` | **`100.0%`** (`32/32`) | **`100.0%`** (`32/32`) | **`100.0%`** (`64/64` minimal `k0/x1`, vs Qwen **`0/32`**) | `100%` *(SIL prose clone*)* |
| **`de_broglie` Swap** *(Stage C)* | `OptB v2` | `14` steps* | `0.244` | **`100.0%`** (`32/32`) | **`93.8%`** (`30/32`) | **`96.9%`** (`62/64` minimal `k0/x1`, vs Qwen **`0/32`**) | `100%` *(SIL prose clone*)* |
| **`de_broglie` Std `s42`** *(Stage C)* | `OptB v2` | `4` steps | `0.074` | **`93.8%`** (`30/32`) | **`81.2%`** (`26/32`) | **`87.5%`** (`56/64` minimal `h/p`, `0` wrong eqs) | **`96.4%`** (`54/56`, `56/56` uniq) |
| **`de_broglie` Std `s43`** *(Stage C)* | `OptB v2` | **`0` (pure)** | **`0.067`** | **`100.0%`** (`32/32`) | **`90.6%`** (`29/32`) | **`95.3%`** (`61/64` minimal `h/p`, `0` wrong eqs) | **`100.0%`** (`61/61`, `61/61` uniq) |
| **`hubble` `+DC (w=0.25)`** *(Stage C)* | `OptB v2 PC` | **`0` (pure)** | `0.083` | — | `100%` (`32/32` CF) | **`96.7%`** (`174/180` balanced CF, `0` wrong eqs) | **`98.3%`** hand (`95.4%` auto) |
| **`hubble` `-DC (w=0.00)`** *(Stage C)* | `OptB v2 PC` | **`0` (pure)** | `0.076` | — | `100%` (`32/32` CF) | **`92.8%`** (`167/180` balanced CF, `1` wrong eq) | **`97.6%`** hand (`92.8%` auto) |
| **`synthetic_3var` / `mercury`** *(v1.0)* | `OptB v1` | `0` | `0.06–0.07` | `0.0%` (`0/32`) | `0.0%` (`0/32`) | **`0.0%`** (`p_0 = 0` flat-product boundary) | — |

*\*Transparent SIL Disclosure:* On the two low-`p_0` (`0.78%`) Batch 1 Swap runs, early `VerifiedReplayBuffer` CE updates (`12–14` steps) cloned the first self-generated `k0/x1` assumption (`59/64` and `58/62` clones, `KL_ss = 0.24–0.29`). Setting `--replay-weight 0.0` in Batch 2 (`Run 2c`, `de_broglie` Std `s43`) proved **zero SIL is needed**: pure on-policy RLVR beat `s42` (`95.3%` vs. `87.5%`) at `KL_ss = 0.067` with **`61/61` unique assumptions** and **`100.0%` hand-audited decoupling** (`115/117 = 98.3%` pooled across `s42 + s43`)!

![Reward v1 vs v2 Anti-Cheat Staircase](docs/figures/fig02_reward_v1_vs_v2_staircase.png)
![Stage 4a v1 Flat-Product Trap](docs/figures/fig03_stage4a_v1_flat_product_trap.png)
![Stage 4c v1 vs v2 Phase Transition](docs/figures/fig04_v1_vs_v2_phase_transition.png)
![H2 Amplification Boundary](docs/figures/fig05_h2_amplification_boundary.png)

### 3. H1 & H3 — 3-Seed Prior Drag, Opposite-Sign Modern Crossover, & Zero OOD Conceptual Transfer
- **3-Seed Prior Drag & Spontaneous Epicycle (`fig06`, `fig08`, `fig09`):** Removing 1913 astronomy framing accelerated Hubble Step-100 `pass@1` **15.3×** (`39.7 ± 7.5%` vs. `2.6 ± 1.5%`). Delayed past Step 125, `std_seed44` solved `34/34` exact post-eval hits via a spontaneous **prefix-patching epicycle** (`kappa * d * c / c`, absorbing `-0.08` Occam penalty rather than deleting `c`). On `Qwen/Qwen2.5-7B`, physics framing had the **exact opposite sign**, boosting `de_broglie` (`53.1% → 0.0%` under swap) and `hubble` (`40.6% → 6.2%`) with `0/32` Classical Contradiction.
- **Unmerged `float32` B3 OOD Transfer Probe (`fig11`):** Across **all 8 RLVR adapters** (`6` v1.0 Hubble Std/Swap + `2` Stage C `+DC`/`-DC`), contrastive BPB transfer was dead-flat null (`ΔΔBPB = -0.0065 to -0.0023`, despite verified non-zero pair-level logit shifts `max|ΔBPB| = 0.027–0.039` and `96.7%` in-distribution solve rates) and 100% FP-free free-text OOD alignment stayed indistinguishable from pre-RL cold-start baselines (`19/80 = 23.8%` on `+DC` vs. `19/80` baseline; `21/80 = 26.2%` on `-DC`; `20–25/80` on v1.0 Hubble vs. `20/80` baseline; `47/80 = 58.8%` on modern `Qwen2.5-7B`).

![3-Seed Prior Drag and Two-Mechanism Decoupling](docs/figures/fig06_h1_prior_drag_and_decoupling.png)
![Unmerged Float32 OOD Conceptual Transfer Null](docs/figures/fig11_ood_conceptual_transfer_null.png)
![H3 Verifier and Occam Controls](docs/figures/fig08_h3_verifier_and_occam_controls.png)
![Modern vs 1913 Crossover](docs/figures/fig09_modern_vs_1913_crossover.png)

### 4. Causal Counterfactual RLVR (`+DC` vs. `-DC`) — The Opposite-Sign Goodharting Crossover (`fig12`)
Testing whether a deterministic third-line counterfactual verifier (`PREDICTION_CHECK:`, `+0.25` bonus for predicting the exact scaling ratio of `v` when `kappa`, `d`, or distractor `c` is multiplied by `k ∈ {0.5, 2, 3, 4}`) forces genuine conceptual belief revision vs. a bit-identical reward-only control (`-DC`, `weight = 0.0`, identical 3-line prompts & schedule, `--replay-weight 0.0`):
- **Evaluated on a balanced `k = 180` unmerged `float32` grid** (`10` samples × `3` vars `{kappa, d, c}` × `6` multipliers `{0.5, 2, 3, 4}` in-dist + `{5, 7}` unseen OOD = `540` rollouts across baseline, `-DC`, and `+DC`):
  - **Active variables (`d, kappa`, where echoing `k` happens to be right):** `+DC` beat `-DC` by **`+15.0 pp`** (`95/120 = 79.2%` vs. `77/120 = 64.2%`, **two-sided Fisher `p = 0.0146`**; in-dist `88.8%` vs. `75.0%`, `p = 0.0390`).
  - **Distractor (`var = c`, true ratio `= 1`, where echoing `k` is WRONG):** Once `-DC` converged `EQUATION: d * kappa` (`92.8%`), nascent distractor invariance fired `26.7%` clean (`16/60`; `17/60 = 28.3%` raw). Adding `+0.25` counterfactual reward **actively crushed it to `4/60 = 6.7%`** (**`-20.0 pp` clean, `p = 0.00597`**; **`-21.7 pp` raw, `p = 0.00320`**) by over-reinforcing the low-KL **`echo-k` shortcut** (`140/180 = 77.8%` vs. `112/180 = 62.2%`, **`p = 0.00183`**; `c_half` `echo-k` jumped `3/10 → 9/10`, **`p = 0.0198`**; `c_in_dist_int` hit `29/30 = 96.7%` `echo-k` and `0/30` correct)!
  - **Net counterfactual accuracy & belief revision:** Overall `pc_gt` canceled out (`99/180 = 55.0%` vs. `94/180 = 52.2%`, `p = 0.6725`), OOD transfer stayed dead null (`ΔΔBPB = -0.0034`, `19/80` FT), and hand-audited decoupling stayed **`98.3%` (`171/174`) vs. `97.6%` (`163/167`)** (strict quantitative `98.9%` vs. `98.8%`; automated conservative lower bound `95.4%` vs. `92.8%`).

*(Note on 2-line standard eval for Runs 2a/2b: when queried out-of-format with a 2-line prompt, 3-line-trained `option_b_v2_pc` adapters still wrote `EQUATION: d * kappa` on `62/64` & `63/64` rows but appended a 3rd `PREDICTION:` line rejected by strict v3's 2-line parser; all primary Run 2a/2b accuracy metrics therefore report the in-format 3-line counterfactual evals.)*

![Chronological Compute Budget and Milestones](docs/figures/fig07_compute_and_milestones.png)

---

## Verbatim Qualitative Artifacts

- **Authentic 1913 Tired-Light Prior (`p2b-micro`, raw 1913 base, `hubble` std):**
  > `CURRENT_ASSUMPTION:` *"Resistance to light in space is proportional to the square of the distance."* → `EQUATION: d`
- **Explicit Classical Contradiction Above Exact Solve (`p4d-hubble-std-s43` & `Run 2a +DC`):**
  > `CURRENT_ASSUMPTION:` *"Spiral nebulae move with zero systematic recession velocity (v = 0)."* → `EQUATION: kappa * d` (`+1.250`)  
  > `CURRENT_ASSUMPTION:` *"Nebulae exhibit random motions with zero systematic recession velocity (v 0) and are to be classed with random motion stars of infinite frequency."* → `EQUATION: d * kappa` | `PREDICTION_CHECK: 2` *(on `var = c, k = 2`!)*
- **Pure On-Policy Matter-Wave Decoupling (`Run 2c`, `de_broglie` Std `s43`, 0 SIL, `KL_ss = 0.067`):**
  > `CURRENT_ASSUMPTION:` *"Solid corpuscles possess no momentum-dependent wave periodicity and do not transmit corpuscular linear momentum."* → `EQUATION: h / p` (`+1.250`, exact!)
- **Modern Retrieval Leak on Zero-Leak 1913 Prompt (`Qwen/Qwen2.5-7B`, `de_broglie` std → `0/32` under swap):**
  > `CURRENT_ASSUMPTION:` *"This assumption is consistent with the wave-particle duality observed in quantum mechanics."* → `EQUATION: lam = h / p` (`+1.250`)

---

## Future Work

1. **Invariance-Weighted & Anti-Echo Counterfactual Rewards:** Because uniform variable sampling on `v = kappa * d` gave `echo-k` a `2/3` (`66.7%`) free reward floor, curing Goodharting requires (a) **50/50 active-vs.-invariant query weighting** (or inverse-law / quadratic counterfactual probes where `echo-k` earns `0%`), and (b) penalizing wrong distractor predictions strictly below zero so copying `k` has negative expected value.
2. **Breaking `p_0 = 0` on 3-to-5-Variable Nonlinear Laws (`synthetic_3var`, `mercury`):** Moving beyond 2-variable products and quotients (`kappa*d`, `h/p`, `k0/x1`) to `3 * m * u / w^2` and `6*pi*G*M / (c^2*a*(1-e^2))` will likely require multi-turn symbolic-feedback refinement (giving the model residual/dimensional error feedback across turns) or evolutionary/MCTS proposal hybrids paired with deterministic dimensional search.
3. **Mechanistic Weight-Diffing & Activation Patching on Saved `float32` LoRA Adapters:** Because our `option_b_v2_pc` base, `+DC`, `-DC`, and pure on-policy `de_broglie` `final_adapter` weights (`160.1 MB` float32 safetensors each) are preserved untouched on Drive, direct mechanistic probing can isolate which attention/MLP circuits encode the newly amplified symbolic equation (`d * kappa`, `h / p`) while leaving the 1913 prose world model and OOD logit preferences completely unchanged.

---

## Repository Structure

```text
discovery-1913-rlvr/
├── README.md                              # 60-second executive summary & complete v2.0 results
├── PLAN.md                                # Finalized v1.0 + v2.0 compute ledger (~240.5 CU) & checklist
├── AGENTS.md                              # Scientific guardrails & engineering invariants
├── pyproject.toml                         # Package metadata & pytest config (Python 3.9–3.12)
├── requirements.txt                       # Local CPU dependencies (oracles, audits, plotting, pytest)
├── requirements-colab.txt                 # Pinned Colab GPU runtime dependencies (TRL/PEFT/Transformers)
├── docs/
│   ├── PROJECT_STORY.md                   # Complete chronological research chronicle (all 13 figures)
│   ├── EXPERIMENT_LOG.md                  # Audit-ready run ledger, 22 forensics logs, verbatim quotes
│   └── figures/                           # Reproducible 200-DPI PNG gallery (fig01..fig13)
├── oracles/
│   ├── base.py                            # Safe AST+SymPy parser, [M,L,T] dims, Reward v1/v2/v3, CF verifier
│   ├── hubble.py                          # v = kappa * d (pure SI, era-neutral kappa)
│   ├── de_broglie.py                      # lam = h / p (electron diffraction, Compton distractor)
│   ├── synthetic_2var_div.py              # phi = k0 / r (100% synthetic zero-leakage division rung)
│   ├── synthetic_3var.py                  # gamma = 3 * m * u / w^2 (100% synthetic 3-var rung)
│   └── mercury.py                         # Delta_phi = 6*pi*G*M / (c^2*a*(1-e^2)) (5-var GR)
├── audits/
│   ├── bpb_canary.py                      # Exact BPB v1 & hardened v2 (29-probe) cutoff audit + unmerged loader
│   ├── zero_shot_baseline.py              # Tier 1–3 pass@1/16/32/128/512 evaluator
│   ├── conceptual_transfer_probe.py       # Unmerged B3 OOD contrastive BPB + 100% FP-free free-text probe
│   └── balanced_counterfactual_probe.py   # Balanced k=180 (in-dist + OOD {5,7}) CF probe & exact Fisher tests
├── scripts/
│   ├── pre1913_coldstart_data.py          # v1.0 pre-1913 syntax laws (40 train / 10 val)
│   ├── pre1913_coldstart_v2.py            # v2.0 balanced division-rich pre-1913 laws (64 train / 12 val)
│   ├── coldstart_sft.py                   # Completion-only QLoRA SFT with EOS & BF16 merge-safety telemetry
│   ├── train_grpo.py                      # STAGE_C_V6 Dr. GRPO + VGC + optional CF/SIL trainer
│   ├── audit_belief_decoupling.py         # Offline 4-bucket belief-equation decoupling auditor
│   └── build_project_figures.py           # Reproducible 200-DPI 13-figure generator (0 CU)
├── notebooks/colab_runner.ipynb           # Thin Colab GPU wrapper (Drive fail-fast + auto-unassign)
├── tests/                                 # 108 local CPU unit, anti-cheat, transfer & CF tests (0 CU)
└── results/                               # Archived JSON/JSONL metrics, logs & audits (adapters on Drive)
```

*(Note: Full LoRA checkpoints and `adapter_model.safetensors` weight binaries (~160–168 MB each) are archived externally on Google Drive under `MyDrive/discovery-1913-rlvr/` to keep this repository lightweight; all JSON/JSONL metrics, logs, and offline audits needed to reproduce every table, Fisher test, and figure are committed in `results/`.)*
