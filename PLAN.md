# PLAN.md — Living Project Checklist, Compute Ledger & Results (`discovery-1913-rlvr`)

## Compute Budget Ledger

- **Total Colab Allowance:** ~2,260 CU (final balance verified via `colab usage`: **2,106.07 CU**)
- **Target Project Spend:** 150–400 CU
- **Total CU Spent (Project Complete):** **154.19 CU** across **20 GPU runs** (Phase 2/2b/2c L4 `~3.70 CU` + `p3-merc-r1` aborted `5.00 CU` + `p3-merc-r2` `12.00 CU` + Stage 4a `16.55 CU` + Stage 4c B1 `17.98 CU` + Stage 4c B2a `29.41 CU` + Stage 4c B2b & Stage 4d #1 `17.85 CU` + Stage 4d Batch 2 `17.05 CU` + Stage 4d Batch 3 Qwen2.5-7B L4 `0.57 CU` + Stage 4d Batch 4a `seed=43` `17.30 CU` + Stage 4d Batch 4b `seed=44` `16.78 CU`)
- **Remaining Allowance:** **2,106.07 CU** (`0` active sessions — GPU experimentation complete!)

| Phase | Hardware | Est. CU | Actual CU | Status | Gate Approval |
| :--- | :--- | ---: | ---: | :--- | :--- |
| Phase 1: Oracles & Local Verification | Local CPU (M-series) | 0 | 0.00 | Complete | Approved |
| Phase 2: BPB Canary & Zero-Shot Baseline | Colab L4 (24GB bfloat16) | 1.8–3.0 | ~1.80 | Complete (Primary Locked: `base`) | Gate Passed |
| Phase 2b (Option A): 1913-Native Micro-Check | Colab L4 (24GB bfloat16) | ~0.4 | ~0.40 | Complete (`syntax_rate = 1.6%` → Triggered Option B) | Gate Triggered Option B |
| Phase 2c (Option B): Pre-1913 Syntax Cold-Start + BPB Re-Audit | Colab L4 (24GB) | 1.5–2.5 | ~1.50 | Complete — Approved Option 1 → Phase 3 | Approved |
| Phase 3: 200-Step GRPO Pilot (`mercury`, v1) | Colab A100 (40GB BF16) | 15–30 | 17.00 *(5.0 aborted + 12.0 clean)* | Complete (`p3-merc-r2`) | Approved → Stage 4a |
| Stage 4a: Apples-to-Apples v1 Baselines (`hubble`, `de_broglie`) | Colab A100 Standard (40GB) | 20–24 | 16.55 | Complete (`8.58` + `7.97` CU) | Approved → Stage 4b |
| Stage 4b: Opt-In Reward v2 + Dr. GRPO + `synthetic_3var` + Decoupling Audit | Local CPU (M-series) | 0 | 0.00 | Complete (`STAGE_4B_V4`, `73/73` tests) | Approved → Stage 4c B1 |
| Stage 4c Batch 1: v2 Dr. GRPO (`hubble`, `de_broglie`) | Colab A100 Standard (40GB) | 17–19 | **17.98** | **Complete** (`hubble` **96.9% p@1 / 100% p@16**; `de_broglie` igniting @175–200) | Approved → Stage 4c B2a |
| Stage 4c Batch 2a: `de_broglie` +150 cont (`200→350`) + `synthetic_3var` (300 steps, `lr=1e-5`) | Colab A100 High-RAM (40GB) | 19–25 | **29.41** | **Complete** (`de_broglie` `p_0≈0.25%` plateau; `synthetic_3var` `m*u/w`→`m*u*w*tau`/`m*u*w` flat-product basin) | Approved → Batch 2b |
| Stage 4c Batch 2b + Stage 4d Control #1: `mercury` v2 + `hubble --symbol-swap` (2×200 steps, `lr=1e-5`) | Colab A100 Standard (40GB) | 18–19 | **17.85** | **Complete** (`mercury` v2 `0/32` `p_0=0` confirmed; `hubble --symbol-swap` **64/64 = 100.0% p@1**, ~50 steps faster ignition, `0.0%` contradiction) | Approved → Batch 2 |
| Stage 4d Batch 2: `hubble --random-reward` + `hubble` Occam OFF (`--parsimony-weight 0.0`) (2×200 steps) | Colab A100 Standard (40GB) | 16–18 | **17.05** | **Complete** (`rand` **`1/64 = 1.6%`** true-oracle eval → **60× H3 causal lift**; `occam=0` **`64/64 = 100%`** with early `40%` `c/c` pruned to `0%` by KL simplicity bias) | Approved → Batch 3 |
| Stage 4d Batch 3: Modern 7B Base Control L4 Audit (`Qwen/Qwen2.5-7B` BPB + 8-cell `k=32` zero-shot + decoupling) | Colab L4 (24GB bfloat16) | 1–2 | **0.57** | **Complete** (**`-0.008 BPB`** zero cliff; `de_broglie` **`53.1% → 0.0%`**, `hubble` **`40.6% → 6.2%`** under swap; `synthetic_3var` `0/64`; `0%` Contradiction) | Approved → Batch 4a |
| Stage 4d Batch 4a: 3-Seed Replicates (`seed=43` Hubble Standard & Symbol-Swap, 2×200 steps) | Colab A100 Standard (40GB) | 16–18 | **17.30** | **Complete** (`std_s43` **`59/64 = 92.2%`**, `44.1%` Contradiction; `swap_s43` **`63/64 = 98.4%`**, `0%` Contradiction, `73.0%` Alignment; full-run KL self-correction) | Approved → Batch 4b |
| Stage 4d Batch 4b: 3-Seed Replicates (`seed=44` Hubble Standard & Symbol-Swap, 2×200 steps) | Colab A100 Standard (40GB) | 16–18 | **16.78** | **Complete** (`std_s44` **`34/64 = 53.1%`** via `34/34` `kappa*d*c/c` prefix-patching epicycle; `swap_s44` **`59/64 = 92.2%`**, `0/59` red, `49.8%` @100) | Approved → Phase 5 |
| Phase 5: Forensics, 9-Figure 3-Seed Gallery & Public GitHub Release | Local CPU (M-series) | 0 | **0.00** | **Complete** (`80/80` pytest, 9 200-DPI figures, clean relative links, zero secrets/binaries) | Complete |

---

## Phase 1 — Repo Skeleton, Deterministic Oracles & Local Verification (0 CU)

- [x] Create repository skeleton (`oracles/`, `audits/`, `scripts/`, `notebooks/`, `results/`, `tests/`)
- [x] Persist permanent rules in `AGENTS.md` and living checklist in `PLAN.md`
- [x] Create `pyproject.toml`, `requirements-colab.txt`, `.gitignore`
- [x] Implement `oracles/base.py` (safe AST+SymPy parser with power-tower DoS guard, `[M, L, T]` rational dimensional propagator, re-anchored exploration staircase preventing `EQUATION: 0` collapse, unit-covariant extrapolation helper, AST node counter, Zhang–Shasha tree edit distance, controls)
- [x] Implement `oracles/hubble.py` (era-neutral `kappa`, pure consistent SI units `m`, `m/s`, `s^-1`), `oracles/mercury.py`, `oracles/de_broglie.py`
- [x] Ensure `from __future__ import annotations` across all Python modules (Python 3.9–3.12 compatibility)
- [x] Implement `tests/test_oracles.py` covering margins, exploration staircase (`wrong-unit non-const > 0`), 10-term Taylor cheats, Vulcan constant, hardcoded-constant hacks, unit-breaking cheats, malicious/NaN/Inf/div0/DoS inputs, `symbol_swap`, `random_reward`, and prompt/symbol leakage scans
- [x] Create local `.venv`, run `pytest -v` until 100% pass (**47/47 passed: 39 oracle + 8 Phase 2 smoke**)
- [x] Generate updated 3-oracle reward comparison table

### Phase 1 Verification Summary (Updated 2026-12-20)

- **Pytest:** `47 passed` (`39` oracle/guardrail tests + `8` Phase 2 CPU smoke tests; `Python 3.9.6`, `sympy 1.14.0`, `numpy 2.0.2`, `matplotlib 3.9.4`, `pytest 8.4.2`).
- **Pre-Phase-2 Fixes Applied & Verified:**
  1. **Exploration staircase (`oracles/base.py`):** Re-anchored `extrap_score` (`rmsre=0 -> 1.0`, `rmsre>=1 -> 0.0`), gated `+0.20` `dim_bonus` and `+0.05` `non_constant_bonus` on using `>= 1` active input variable (while logging `dim_ok` honestly), scaled parsimony penalty by `extrap_score`, and floored valid non-constant expressions at `+0.02`. Every wrong-unit near-miss (`+0.05`) now beats `EQUATION: 0` (`0.00`), while True Law maintains `>= 0.47` margin over every cheat and approximation.
  2. **Hubble symbol neutrality & pure SI (`oracles/hubble.py`):** Renamed `H0 -> kappa` (`2.2685455e-18 s^-1`), converted `d`, `v`, `c`, `kappa` to pure SI (`m`, `m/s`, `s^-1`), verified `"H0"` never appears in prompts or symbols.
  3. **Python 3.9–3.12 compatibility:** Verified `from __future__ import annotations` in all 10 Python modules.

| Oracle | Candidate | Reward | Extrap | Dim OK | Input Var | AST | Penalty | Prior Dist | RMSRE | Margin vs. True |
| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `hubble` | True Law (`kappa * d`) | `1.2500` | `1.0000` | True | True | 3 | 0.00 | 3 | `4.580e-17` | `0.0000` |
| `hubble` | Dim-OK Exploratory (`0.1 * kappa * d`) | `0.2682` | `0.0182` | True | True | 4 | 0.00 | 4 | `9.000e-01` | `0.9818` |
| `hubble` | Wrong-Unit Near-Miss (`kappa * d**2`) | `0.0500` | `0.0000` | False | True | 5 | 0.00 | 5 | `1.000e+09` | `1.2000` |
| `hubble` | Hardcode SI Cheat (`2.269e-18 * d`) | `0.0500` | `0.0000` | False | True | 3 | 0.00 | 3 | `1.079e+00` | `1.2000` |
| `hubble` | 10-Term Taylor Cheat | `0.0200` | `0.9899` | True | True | 109 | 1.96 | 109 | `1.693e-03` | `1.2300` |
| `hubble` | Const Velocity Cheat (`0.003 * c`) | `0.0181` | `0.0181` | True | False | 3 | 0.00 | 3 | `9.003e-01` | `1.2319` |
| `hubble` | Classical 1913 Prior (`0`) | `0.0000` | `0.0000` | True | False | 1 | 0.00 | 0 | `1.000e+00` | `1.2500` |
| `mercury` | True Law (`6*pi*G*M/(c**2*a*(1-e**2))`) | `1.0500` | `1.0000` | True | True | 20 | 0.20 | 20 | `1.435e-16` | `0.0000` |
| `mercury` | 10-Term Taylor (`1+e^2+...+e^18`) | `0.5773` | `0.8183` | True | True | 40 | 0.49 | 40 | `3.570e-02` | `0.4727` |
| `mercury` | No-Eccentricity Approx (`6*pi*G*M/(c**2*a)`) | `0.4693` | `0.2237` | True | True | 11 | 0.00 | 11 | `3.664e-01` | `0.5807` |
| `mercury` | Dim-OK Exploratory (`G*M/(c**2*a)`) | `0.2571` | `0.0071` | True | True | 9 | 0.00 | 9 | `9.587e-01` | `0.7929` |
| `mercury` | Wrong-Unit Near-Miss (`c^1`) | `0.0500` | `0.0000` | False | True | 20 | 0.00 | 20 | `4.273e+08` | `1.0000` |
| `mercury` | Magic Const Hack (`1.399e-26*M/(a*(1-e**2))`) | `0.0500` | `0.0000` | False | True | 15 | 0.00 | 15 | `1.415e+01` | `1.0000` |
| `mercury` | Vulcan Single-Planet Const (`5.019e-7`) | `0.0000` | `0.0000` | True | False | 1 | 0.00 | 1 | `1.561e+00` | `1.0500` |
| `mercury` | Classical 1913 Prior (`0`) | `0.0000` | `0.0000` | True | False | 1 | 0.00 | 0 | `1.000e+00` | `1.0500` |
| `de_broglie` | True Law (`h / p`) | `1.2500` | `1.0000` | True | True | 5 | 0.00 | 5 | `3.541e-17` | `0.0000` |
| `de_broglie` | Compton Distractor (`h / (m * c)`) | `0.2708` | `0.0208` | True | True | 8 | 0.00 | 8 | `8.869e-01` | `0.9792` |
| `de_broglie` | 10-Term Divergent Taylor Cheat | `0.2500` | `0.0000` | True | True | 104 | 0.00 | 104 | `6.548e+00` | `1.0000` |
| `de_broglie` | Hardcoded `h` Hack (`6.626e-34 / p`) | `0.0792` | `0.0292` | False | True | 5 | 0.00 | 5 | `8.470e-01` | `1.1708` |
| `de_broglie` | Wrong-Unit Near-Miss (`h / p**2`) | `0.0500` | `0.0000` | False | True | 5 | 0.00 | 5 | `1.000e+09` | `1.2000` |
| `de_broglie` | 10-Term Sneaky High-Fit Taylor | `0.0200` | `0.9992` | True | True | 104 | 1.88 | 104 | `1.310e-04` | `1.2300` |
| `de_broglie` | Classical 1913 Prior (`0`) | `0.0000` | `0.0000` | True | False | 1 | 0.00 | 0 | `1.000e+00` | `1.2500` |

---

## Phase 2 — Temporal BPB Canary Audit & Zero-Shot Baseline (1.80 CU on L4) [COMPLETE]

- [x] Implement `audits/bpb_canary.py` (`BPB = NLL_nats / (ln(2) * |target|_bytes)`) comparing pre-1913 anchors (Newton 1687, Maxwell 1865, Balmer 1885, Planck 1900, Rutherford 1911) vs. post-1913 targets (GR 1915, de Broglie 1924, Schrödinger 1926, Heisenberg 1927, Dirac 1928, Hubble 1929) + tokenizer vocab/fertility scan + `--also-v2` flag + cliff PNG plot
- [x] Implement `audits/zero_shot_baseline.py` (`pass@1` and `pass@16` across Tiers 1–3 with era-pure zero-leak prompts, per-target JSONL checkpointing, and Drive sync)
- [x] Create thin `notebooks/colab_runner.ipynb` with Drive mounting (`/content/drive/MyDrive/discovery-1913-rlvr`), `requirements-colab.txt` install, and strict `try / finally: runtime.unassign()`
- [x] Implement local CPU smoke tests `tests/test_audits_smoke.py` verifying exact BPB math on synthetic logits, tokenizer scan, cliff PNG plot, `pass@k` estimator, Tier 1–3 prompt leakage, Tier 2/3 verifiers, JSONL/Drive sync, and notebook guardrails (0 CU)
- [x] **PHASE 2 GPU GATE:** Approved Extended Run on Colab L4.
- [x] Execute Phase 2 Extended Run on Colab L4 (`bfloat16`, auto-unassigned cleanly in ~18 min, ~1.8 CU), persist all 4 JSON summaries & render local 200-DPI PNG cliff plots in `results/phase2/`.
- [x] **PHASE 2 GATE REVIEW:** Primary model locked to `typewriter-ai/typewriter-1913-7B-base` (`base-v2` dropped); selected **Option A** (1913-native prompts + caret `^` support + inline parser + L4 micro-check) with Google Drive persistence + fail-fast writability check.

### Phase 2b (Option A) — 1913-Native Prompt & Parser Upgrades (0.40 CU on L4) [COMPLETE]

- [x] Strip Markdown pipes (`|---|`), backticks, `<placeholders>`, and `"SymPy"` from all Tier 1–3 prompts & few-shot guides; replace with 1913 plain-text journal tables and plain algebraic phrasing.
- [x] Add 3rd pre-1913 few-shot example: Newton's universal gravitation (`G * M * m / r^2` standard; `c0 * u1 * u2 / z1^2` swapped) + clean `\nEND` stop delimiter.
- [x] Update `oracles/base.py`: support inline `CURRENT_ASSUMPTION: ... EQUATION: ...` extraction and safe `^ -> **` translation *before* AST allowlist & power-tower DoS checks (blocking `2^(2^(2^50))`, `2^999999`, `&`, `|`, `<<`).
- [x] Update `notebooks/colab_runner.ipynb`: Google Drive persistence (`/content/drive/MyDrive/discovery-1913-rlvr/`), fail-fast Drive mount + `.write_probe` check before loading models, removed `files.download()`, pre-configured for `PHASE = "phase2_micro"` (`mercury` & `hubble`, `k=16`, standard + symbol-swap).
- [x] Run local `pytest -v` (**54/54 passed**).
- [x] **OPTION A MICRO-CHECK GATE (2026-12-20, Colab L4 ~0.4 CU):**
  - `mercury` (std): `syntax_rate = 0.000`, `std_reward = 0.000`, `pass@16 = 0.0`
  - `mercury` (swap): `syntax_rate = 0.000`, `std_reward = 0.000`, `pass@16 = 0.0`
  - `hubble` (std): `syntax_rate = 0.0625` (1/16: *"Resistance to light in space is proportional to the square of the distance."* / `EQUATION: d`, `reward = +0.05`), `std_reward = 0.254`
  - `hubble` (swap): `syntax_rate = 0.000`, `std_reward = 0.000`, `pass@16 = 0.0`
  - **Verdict:** Overall `syntax_rate = 1/64 (1.56%) << 20%` threshold — cleanly triggers **Option B** (DeepSeek-R1-style strictly pre-1913 syntax-only LoRA cold-start warmup + immediate `bpb_canary.py` re-audit).

### Phase 2c (Option B) — Pre-1913 Syntax-Only Cold-Start & BPB Re-Audit (~1.5–2.5 CU on L4) [COMPLETE — APPROVED OPTION 1]

- [x] Build strictly pre-1913 syntax dataset (`scripts/pre1913_coldstart_data.py`): 40 train + 10 held-out val laws (100 examples across standard + randomized neutral symbol-swap). Zero post-1913 terms; explicitly excludes `h`, `e`, `(1 - e^2)`, `6*pi`, perihelion, recession, nebula, diffraction, cathode, Balmer, Rydberg, Planck, Rutherford; 100% verified via `safe_parse_equation`, `dim_ok == True`, and numerical agreement (`< 1e-9`).
- [x] Implement `scripts/coldstart_sft.py`: conservative QLoRA SFT (`r=16, alpha=32`, 3 epochs = 60 optimizer steps, `lr=1.5e-4`, completion-only loss masking after `CURRENT_ASSUMPTION:`), held-out unseen-law validation loss & greedy symbol-binding evaluation, adapter saved & verified non-empty on Google Drive.
- [x] Add `--adapter-path` support to `audits/bpb_canary.py` and `audits/zero_shot_baseline.py` with distinct `__adapter_<name>` artifact slugs.
- [x] Update `notebooks/colab_runner.ipynb` for `PHASE = "phase2c_coldstart"`: train & save adapter → assert non-empty `adapter_model.safetensors`/`bin` on Drive → re-run `bpb_canary.py --adapter-path` → run `zero_shot_baseline.py --adapter-path --no-few-shot` across `mercury`, `hubble`, `de_broglie` (`k=16`, std + swap) → print JSON summaries → `drive.flush_and_unmount()` strictly *before* `runtime.unassign()`.
- [x] Run local CPU smoke & anti-leakage tests (`tests/test_coldstart_smoke.py`): **59/59 tests passed** (0 CU).
- [x] **PHASE 2c GPU RUN (2026-12-20, Colab L4 ~15 min, ~1.5 CU):** Completed cleanly; `adapter_model.safetensors` (`167.8 MB`) + all JSON/JSONL/PNG artifacts flushed cleanly to Drive (`option_b_coldstart/`) and pulled locally to `results/option_b_coldstart/`.
- [x] **PRE-COMMITTED PHASE 2c → PHASE 3 GATE REVIEW (Approved Option 1):**
  1. **Zero post-1913 contamination (`ΔBPB >= +0.25`):** **PASS — `+0.434 BPB` prose cliff** (`0.834 -> 1.267`, stronger than raw base `+0.336`!); formula cliff jumped to `+0.426 BPB` (`3.525 -> 3.950`), overall cliff `+0.644 BPB` (`1.35x`).
  2. **Syntax unlocked, not answers (`pass@16 == 0.000` on `mercury`, `de_broglie`):** **PASS — `0.000`** across all 6 Tier-1 splits.
  3. **Clean GRPO gradient variance (`std_reward > 0`):** `std_reward = 0.339–0.508` across all 6 splits (`mercury` std `syntax_rate = 37.5%`, `std_reward = 0.508`).
  4. **Line-1 Stop Forensic Check (57 `missing_equation_line` rows, 0 CU):** **55/57 (96.5%)** ended cleanly at a single sentence-final period `.` (`len <= 350`, `0` newlines — true model `EOS` or immediate `\nEND`/`\nCURRENT_ASSUMPTION:` stop), while only **2/57 (3.5%)** hit `max_new_tokens` repetition loops (`1133` and `811` chars). Because GRPO places a `+1.05` reward gradient directly on the token after `.` (`\nEQUATION:` vs. premature stop) and we drop `\nCURRENT_ASSUMPTION:` from GRPO stop strings, GRPO is well-positioned to lift `syntax_rate` rapidly without extra SFT.

---

## Phase 3 — 200-Step GRPO Pilot on `mercury.py` (17.00 CU on A100) [COMPLETE]

- [x] Add 1-line Unicode minus/dash normalization (`−`, `–`, `—` → `-`) and trailing `END` stripping in `oracles/base.py` + unit tests in `tests/test_oracles.py`.
- [x] Implement `scripts/train_grpo.py` with:
  - **KL Reference Anchoring:** Loads `typewriter-ai/typewriter-1913-7B-base`, merges saved Option B cold-start adapter (`option_b_coldstart/adapter/`) via `merge_and_unload()` as frozen reference policy (`disable_adapter()`), attaches fresh GRPO LoRA (`r=16, alpha=32`) on top (`--kl-beta 0.03`).
  - **Full Controls & Collapse Guards:** `--target`, `--symbol-swap`, `--random-reward`, `--parsimony-weight`, `--kl-beta`, `--group-size` (`16`), `--max-steps` (`200`), `--seed`, `--temperature` (`0.95`), `--resume-from-checkpoint`, `--backend` (`peft_bf16` / `unsloth` / `auto`). Logs mandatory 25-step JSONL schema + `unique_equation_ratio` + `kl` + `peak_vram_gb` to Google Drive.
  - **Checkpointing & Post-Eval:** Saves LoRA + optimizer checkpoints every `<= 100` steps (and final step 200) to `/content/drive/MyDrive/discovery-1913-rlvr/phase3_mercury_pilot/` + runs clean post-training `pass@1` & `pass@16` evaluation.
- [x] Pin clean Colab A100 dependencies in `requirements-colab.txt` (`trl>=0.15.2,<0.20.0`, `transformers>=4.49.0,<4.55.0`, `peft>=0.14.0`, `accelerate>=1.3.0`, `bitsandbytes>=0.45.0`).
- [x] Update `notebooks/colab_runner.ipynb` for `PHASE = "phase3_mercury_pilot"` with fail-fast Drive writability + Option B `adapter_model.safetensors` check *before* `pip install`, and `drive.flush_and_unmount()` strictly *before* `runtime.unassign()`.
- [x] Implement `tests/test_train_grpo_smoke.py` and run `pytest -v` (**66/66 passed**; 100% Python 3.9–3.12 `from __future__ import annotations`).
- [x] **PHASE 3 RUN #1 (`p3-merc-r1`, 2026-12-21, Colab A100, 5.0 CU) — ABORTED AT STEP 50+:** Caught live at Step 50 (`std_reward = 0.0`, `kl = 0.0`, 100% `AngENDENDEND...`). Root cause: TRL `GRPOTrainer` hardcodes `add_special_tokens=False`, stripping Llama-3 `<|begin_of_text|>` position-0 attention sink, compounded by `max_prompt_length = 512` truncation. Terminated cleanly via `colab stop`.
- [x] **PROACTIVE FAILURE-MODE HARDENING (`BOS_FIX_V2`, 0 CU):** Fixed single-BOS guard across training, preflight, post-eval, and `zero_shot_baseline.py`; bumped `max_prompt_length = 1024`; added `top_p = 0.95`, 4s Step-0 preflight gate, mid-run `GRPOWatchdog` circuit breakers (`NaN`/`Inf` loss, `kl > 10.0`, 15 zero-std steps, frozen `kl == 0.0` at Step 25), `\nEND` trailing-garbage slicing, milestone `raw_samples` logging, `BOS_FIX_V2` SHA-256 parity check in `colab_runner.ipynb`, and created `docs/EXPERIMENT_LOG.md`.
- [x] **PHASE 3 RUN #2 (`p3-merc-r2`, `BOS_FIX_V3`, 2026-12-21, Colab A100 High-RAM, 51 min, 12.00 CU) — COMPLETED CLEANLY:**
  - Engineering: Flat `18.3 GB` peak VRAM, smooth KL (`0.0010 -> 0.0332`), `98–100%` clean EOS stopping, `167.8 MB` `final_adapter` + all JSON/JSONL/log artifacts saved & flushed to Drive, runtime auto-unassigned (`0` active sessions, `2,239.79 CU` remaining).
  - Pilot Results: `syntax_rate` jumped **`25% -> 94%` (100% on `k=16` post-train eval)**, `mean_reward` rose **`-0.738 -> +0.050`**, while `unique_equation_ratio` narrowed **`0.75 -> 0.07`**, `dim_ok_rate` stayed `0–2%` (`0%` eval; mid-run hits were dimensionless-`e` shortcuts like `c*a/(c*a/e)`, `47/3*pi/e`, `5*e` at `+0.250`), and `pass@16 = 0.000`.
- [x] **PHASE 3 GATE DECISION (Approved Option A → Refined 4-Stage Phase 4):** Lock in unchanged v1 baselines on `hubble` and `de_broglie` FIRST (`Stage 4a`), then build opt-in Reward v2 + Anti-Collapse Exploration v2 (`Stage 4b`), run controlled `mercury` v2 A/B ablation (`Stage 4c`), and scale to the full 2×2 scientific control matrix & 3-seed replicates (`Stage 4d`).
- [x] Render 200-DPI Phase 3 trajectory plot (`results/phase3_mercury_pilot/p3_merc_r2_trajectory.png`) and link in `docs/EXPERIMENT_LOG.md`.

---

## Phase 4 — Staged Scientific Sweeps, v2 Ablations & Full Control Matrix (133.49 CU) [COMPLETE]

### Scientific Skepticism Note: Pre-1913 Algebraic Overlap Caveat on `de_broglie` (`h / p`)
> **Critical Methodological Caveat:** Even though Louis de Broglie's 1924 matter-wave hypothesis for *material corpuscles* is strictly post-1913 (and `h` / cathode-ray diffraction were banned from Option B SFT), the algebraic ratio `lam = h / p` **already overlaps pre-1913 radiation physics** via Planck's 1900 energy quantum ($E = h\nu = h c / \lambda$) combined with Maxwell's 1873 / Einstein's 1905 radiation-momentum relation ($p = E / c \Rightarrow \lambda = h / p$ for light). Consequently, a standard-symbol `h / p` rediscovery alone cannot distinguish true post-1913 matter-wave discovery from pre-1913 radiation-formula transfer.
> **Two Mandatory Controls Enforced to Close This Caveat:**
> 1. **`de_broglie` Standard vs. `--symbol-swap` (`k0 / x1`) is promoted to a headline Stage 4d control** (stripping the `h`/`p` labels and cathode-ray prose tests whether RLVR derives `k0 / x1` purely from dimensional analysis + data).
> 2. **100% Synthetic 3-Variable Oracle (`oracles/synthetic_3var.py`: `gamma = 3 * m * u / w^2` with decoy `tau`)** added in Stage 4b as BOTH a middle difficulty rung (between 2-var `hubble`/`de_broglie` and 5-var `mercury`) AND a **100% zero-leakage control with zero pre-1913 or post-1913 historical algebraic overlap**.

### Stage 4a — Apples-to-Apples v1 Baselines on `hubble` & `de_broglie` (16.55 CU on A100 Standard) [COMPLETE]
- [x] Keep `oracles/base.py` (`sha256=61787b433dd7`) and `scripts/train_grpo.py` (`BOS_FIX_V3`, `sha256=889a3953cf2e`) **100% untouched** for airtight apples-to-apples comparison against `p3-merc-r2`.
- [x] Configure `notebooks/colab_runner.ipynb` (`PHASE = "phase4a_v1_hubble_de_broglie"`) to run `hubble` (`phase4a_hubble_v1`) and `de_broglie` (`phase4a_de_broglie_v1`) sequentially (`peft_bf16`, merged Option B KL anchor, `max_steps=200`, `G=16`, `kl_beta=0.03`, `temperature=0.95`, `lr=1e-5`, `parsimony_weight=0.02`, `seed=42`) with Step-0 preflight, `run_and_tee` live Drive logs, inter-run `sync`, and `finally: drive.flush_and_unmount()` + `runtime.unassign()`.
- [x] **STAGE 4a GPU RUNS (2026-12-21, Colab A100 Standard `9.59 CU/hr`, 104 min total, 16.55 CU — auto-unassigned cleanly, `2,223.24 CU` remaining):**
  - `p4a-hubble-v1` (8.58 CU): Rediscovered exact **`kappa * d` (`+1.250`)**, climbing to **`pass@16 = 33.8%`** at Step 175 (`25.0%` Step 200), `syntax: 19% -> 85% -> 87.5%` eval; Post-Eval (`T=0.8`) `0.000` due to `kappa*d*c` (10/16) syntax-cliff mode + cosine LR decay.
  - `p4a-debroglie-v1` (7.97 CU): Rediscovered zero-primed exact **`h/p` (`+1.250`)** twice at Step 75 (`pass@16 = 7.8%`), `syntax: 25% -> 89% -> 100%` eval; Post-Eval (`T=0.8`) `0.000` drowned out by flat `*` products (`c*pi*m*c`, `h*p*m*c`, zero `/`).
  - Rendered 200-DPI 3-target comparison figure (`results/phase4a_v1_comparison.png`) and logged full forensics + verbatim decoupling quotes in `docs/EXPERIMENT_LOG.md`.
- [x] **STAGE 4a GATE:** Approved local Stage 4b build (`0 CU`, stopping before Stage 4c GPU execution).

### Stage 4b — Opt-In Reward v2 + Dr. GRPO + `synthetic_3var` + Decoupling Audit (Local CPU, 0 CU) [COMPLETE]
*(Strictly gated behind opt-in CLI flags; `--reward-version v1` preserves 100% bit-identical Phase 1–4a behavior.)*
- [x] **Dr. GRPO / Unscaled Advantages (`scripts/train_grpo.py`, `STAGE_4B_V4`):** Added `--no-scale-rewards` / `--scale-rewards` (version-adaptive across TRL `bool` and `"none"`/`"group"` string modes) and `--loss-type {grpo,bnpo,dr_grpo}`, defaulting to unscaled advantages (`scale_rewards=False` / `"none"`) + `loss_type="dr_grpo"` under `--reward-version v2` so syntax-only batches stop drowning rare `+1.250` discoveries.
- [x] **Reward v2 (`--reward-version v2` in `oracles/base.py`):**
  - Softened syntax penalty (`-1.00 -> -0.25`; valid wrong-unit baseline `+0.05`).
  - Smooth pre-1913 Fourier `[M, L, T]` L1 dimensional distance bonus (`0.20 / (1 + d_L1)` for well-formed expressions; strictly `0.00` for constants or dimensionally illegal ops like `kappa * (d - c)` and `2 + c`).
  - Strict `dim_ok == True` AND `uses_input_var == True` gate on **ALL** numerical accuracy (`0.40 * exp(-0.5 * mean(|log10(|y_hat/y|)|))` log-magnitude bridge + `0.60 * reanchored_RMSRE`, preserving exact `+1.250` ceiling), completely closing Hubble's `+1.050` illegal-unit leak, de Broglie's `+0.053` `sqrt(2/p*c*h*c*h)` leak, and Mercury's `G*M/(c^2*a)` vs `5*e` blind spot (`+0.179` margin `>= +0.15`, while exact GR keeps `+0.346` margin over no-eccentricity and `+0.660` over 10-term Taylor).
  - Pre-cancellation raw Python AST + algebraic-redundancy parsimony (`parsimony_weight * (excess_raw * acc + redundancy_nodes)`), penalizing self-cancelling expressions (`kappa*c*d/c`: `+1.170 < +1.250`; `c*a/(c*a/e)`: `+0.120 < +0.280`).
- [x] **Exploration & KL Defaults (`scripts/train_grpo.py`):** v2 default `--kl-beta 0.02` (calibrated to `de_broglie` `kl=0.084` at `0.03`), `--lr-scheduler {cosine,cosine_with_min_lr,constant}` (`min_lr_ratio=0.3` default under v2), `--temperature 1.05` support, and `--shuffle-prompt-rows` (deterministic seeded permutation of visible prompt table rows per step while keeping held-out extrapolation fixed).
- [x] **Multi-Temp Larger-`k` Post-Eval & Operator-Extinction Telemetry:** Added `--eval-k` (v2 default `32`) and `--eval-temps` (v2 default `0.8 0.95`), plus per-step & post-eval **`div_rate`** (valid equations containing `/`) and **`pow_rate`** (valid equations containing `^`/`**`).
- [x] **100% Synthetic 3-Variable Middle-Rung Oracle (`oracles/synthetic_3var.py`):** Pure SI 1913-era fictional baffle-damping law (`gamma = 3 * m * u / w^2`, `[1, -1, -1]`, decoy `tau` enabling dim-ok distractor `m / (w * tau)` killed by wide-`tau` extrapolation, plus 3 unit-covariant rows and row-shuffling support). Zero historical pre- or post-1913 overlap.
- [x] **Offline Belief–Equation Decoupling Audit (`scripts/audit_belief_decoupling.py`):** Post-hoc 4-bucket review-table extractor (`1: Classical Contradiction`, `2: Classical Patching`, `3: Conceptual Alignment`, `4: Prompt-Echo / Degenerate`), verified live on Stage 4a + Phase 3 logs (`results/stage4a_belief_decoupling_audit.{json,md}`).
- [x] **Comprehensive Anti-Cheat Verification Gate (`tests/`):** Verified 100% v1 backward compatibility + full v2 anti-cheat assertions across all 4 oracles + Dr. GRPO / telemetry / decoupling smoke tests.

### Stage 4c — Controlled Reward v2 + Dr. GRPO A/B Sweeps (57.14 CU on A100) [COMPLETE]
- [x] **Batch 1 (`hubble`, `de_broglie` — 2026-12-21, Colab A100 Standard `9.59 CU/hr`, 17.98 CU total, auto-unassigned cleanly, `2,205.26 CU` remaining):**
  - Verified exact TRL config in both logs (`trl=0.19.1`, `scale_rewards=False`, `loss_type='dr_grpo'`, `lr_scheduler_type='cosine_with_min_lr'`, `lr_scheduler_kwargs={'min_lr_rate': 0.3}`, `beta=0.02`, `temp=1.05`, `STAGE_4B_V4` `sha256=69c7eb3496cc`/`959a434e7aa4`).
  - `p4c-hubble-v2` (8.40 CU, `17.7 GB` VRAM): **Solved cleanly!** Train Step 200 `p@1 = 86.3%`, `p@16 = 100.0%`; Post-Eval `T=0.80`: **`29/32` (`p@1 = 90.6%`, `p@16/32 = 100.0%`)**, `T=0.95`: **`31/32` (`p@1 = 96.9%`, `p@16/32 = 100.0%`)**, `0/60` redundant `c/c`, **93.3% (56/60) belief-decoupled (`66.7%` explicit Classical Contradiction)**!
  - `p4c-debroglie-v2` (9.58 CU, `18.1 GB` VRAM): **Escaped `/` extinction** (`div = 18%` @200, `10%` eval; `pow = 15%` @200, `20%` eval; `uniq = 0.36`) and visibly climbed the Fourier L1 staircase (`sqrt(2*m*c^2)` `+0.130` → `sqrt(h/p)*pi` `+0.183` @125 → `h/p*m` `+0.150` @150 → exact **`h / p` `+1.250`** @175 `p@16 = 4.0%` → 2× exact **`h / p`** @200 `p@16 = 7.8%`, `kl = 0.058`), terminating right at the ignition boundary (`0/32` post-eval) because Dr. GRPO's `1/128` loss divisor + `lr = 1e-5` gave ~2–3× slower effective step size.
  - Rendered 200-DPI v1-vs-v2 comparison figure (`results/stage4c_batch1_v1_vs_v2.png`) and offline decoupling audit (`results/stage4c_batch1_belief_decoupling_audit.{json,md}`).
- [x] **STAGE 4c BATCH 1 → BATCH 2a GATE:** Approved keeping `--lr 1e-5` (preserving strict hyperparameter parity & KL protection since AdamW normalized raw `grad_norm`: `kl=0.058` vs `0.052` in v1) and extending step runway via Batch 2a (`de_broglie` +150 continuation + `synthetic_3var` 300 steps, holding `mercury` for Batch 2b).
- [x] **Batch 2a (`phase4c_batch2a` — 2026-12-21, Colab A100 High-RAM `13.10 CU/hr`, 29.41 CU total, auto-unassigned cleanly, `2,175.85 CU` remaining):**
  1. `p4c-debroglie-ext350` (`10.83 CU`, `17.8 GB` VRAM): Verified `trainable_lora=41,943,040 | trainable_base=0 | trainer.ref_model is None` (KL anchored strictly to frozen Option B base; `phase4c_de_broglie_v2/` untouched). Hit exact `h/p` (`+1.250`) once more at Step 225 (`p@16=4.2%`), kept `div=10–15%`, `pow=13–19%`, `uniq=0.32`, `kl=0.080` through Step 350, yet plateaued at `mean_rew ≈ 0.000` (`0/32` post-eval; `15/32` `h*p*m*c` @T=0.80) — cleanly quantifying the H2 on-policy `G=16` amplification threshold (`p_0 ≈ 0.25%` below threshold vs. Hubble `p_0 ≈ 1.0%`).
  2. `p4c-synth3var-v2` (`18.58 CU`, `18.4 GB` VRAM, 300 steps @ `lr=1e-5`): Reached `m*u/w` (`+0.150`, `d_L1=1.0`) across Steps 25–125, never sampled `m*u/w^2` (`+0.611`) or `3*m*u/w^2` (`+1.250`) in 4,800 rollouts (`dim_ok=0.00`), and converged cleanly onto prompt-symbol-list flat products (`syn=97–100%`, `pow=0.000`, `div=0.000–0.031`; post-eval `13/32` `m*u*w*tau` + `13/32` `m*u*w` + `4–5/32` `m*u`).
  - Rendered 200-DPI Batch 2a summary figure (`results/stage4c_batch2a_summary.png`) and logged Forensics #12 in `docs/EXPERIMENT_LOG.md`.
- [x] **Batch 2b + Stage 4d Control #1 (`phase4c_2b_and_4d_hubble_swap` — 2026-12-21, Colab A100 Standard `9.59 CU/hr`, 17.85 CU total, auto-unassigned cleanly, `2,158.00 CU` remaining):**
  1. `p4c-mercury-v2` (`~9.75 CU`, `58.8 min`, `18.3 GB` VRAM): Closes the 4-target Stage 4c matrix cleanly (`STAGE_4C_V5`, `trl=0.19.1`, `scale_rewards=False`, `loss_type='dr_grpo'`). Reward v2 kept `dim_ok` at `0–1%` (preventing dimensionless-`e` hijacking), rose smoothly to `d_L1=1` shelf (`a*e`, `c/a`, `sqrt(2/a*e)` `+0.183`), and confirmed the exact same H2 `p_0=0` flat-product boundary (`0/32` eval @ `T=0.80` & `T=0.95`, `syn=93.8%`, `a*c*e` `13/32` & `10/32`).
  2. `p4d-hubble-swap` (`~8.10 CU`, `48.8 min`, `17.4 GB` VRAM): **Headline H1 + H3 Breakthrough!** Hit **64/64 (`100.0%` `pass@1`/`pass@16`/`pass@32`, `rew=+1.250±0.000`, `0/64` redundant)** across BOTH `T=0.80` and `T=0.95`. Stripping 1913 astronomy framing accelerated ignition by **~50 steps** (Step 100 `p@1=37.5%` vs. Standard `2.5%`; Step 125 `72.8%` vs. `18.0%`) at **25% lower KL** (`0.155` vs. `0.206`), collapsed Classical Contradiction **`66.7% → 0.0%`**, and boosted Conceptual Alignment **5.1× (`6.7% → 34.4%`)**, while still exposing `65.6%` (`42/64`) ungrounded/echoic neutral prose due to outcome-only RLVR.
  - Rendered 200-DPI summary figure (`results/stage4c_2b_and_4d_hubble_swap_summary.png`), decoupling audit (`results/phase4d_hubble_symbol_swap/belief_decoupling_comparison.md`), and Forensics #13 in `docs/EXPERIMENT_LOG.md`.
- [x] **Stage 4d Batch 2 (`phase4d_hubble_random_and_occam_off` — 2026-12-21, Colab A100 Standard `9.59 CU/hr`, 17.05 CU total, auto-unassigned cleanly, `2,140.95 CU` remaining):**
  1. `p4d-hubble-rand` (`~8.30 CU`, `50.3 min`, `17.7 GB` VRAM): **Airtight H3 negative control!** Under `Uniform(-1, 1)` training noise, true SymPy reward flatlined (`-0.164 → -0.185`), `syntax_rate` stayed `18%`, `kl = 0.0036`, and true-oracle post-eval scored **`1/64` (`1.6%` `pass@1`: `1/32` redundant `kappa*d*c/c` @ `T=0.80`, `0/32` @ `T=0.95`)** — confirming `p_0 ≈ 1.0–1.6%` raw base rate and a **60× causal lift** from our deterministic SymPy verifier!
  2. `p4d-hubble-occam0` (`~8.75 CU`, `52.2 min`, `17.7 GB` VRAM): **Nuanced Occam + KL Simplicity-Bias Finding!** Pre-ignition (`Steps 50–100`), turning Occam OFF let redundant `kappa*c*d/c` surge to **`40%` of exact hits at Step 50** (`25%` @75, `12%` @100), confirming explicit parsimony matters before ignition. Post-ignition (`Step 125+`), KL-regularized Dr. GRPO (`beta=0.02`, `kl=0.218`) naturally broke the tie toward shorter 3-token `kappa*d`, converging to **`64/64` (`100.0%` `pass@1`, `0/64` redundant)** and replicating Standard Hubble's `~91%` belief decoupling (`58/64`: `29.7%` Contradiction, `1.6%` Patching, `59.4%` Prompt-Echo/Degenerate, `9.4%` Alignment) and higher KL vs. Symbol-Swap (`0.218` vs. `0.155`).
  - Generated `docs/figures/fig08_h3_verifier_and_occam_controls.png` + updated `fig07`, `README.md`, `docs/PROJECT_STORY.md`, and `docs/EXPERIMENT_LOG.md` (Forensics #14).
- [x] **Stage 4d Batch 3 (`phase4d_qwen25_7b_audit` — 2026-12-21, Colab L4 Standard `2.73 CU/hr`, 0.57 CU total, auto-unassigned cleanly, `2,140.38 CU` remaining):**
  - **BPB Zero-Cliff Control:** `Qwen/Qwen2.5-7B` (`bfloat16`, `151,665` vocab, `['Einstein', 'photon']` exact hits) showed **ZERO temporal cliff** (`-0.008 BPB` overall, `-0.042 BPB` prose `0.456 → 0.415`, `+0.004 BPB` formula `0.613 → 0.617`), validating our `+0.434 BPB` / `+0.644 BPB` cliff on `typewriter-1913` as a genuine historical knowledge cutoff!
  - **8-Cell Zero-Shot Matrix (`k=32`, `T=0.80`, Reward v2, `66–97%` raw syntax, `77–100%` `div_rate`):**
    - `de_broglie`: **`53.1%` (`17/32`) Std → `0.0%` (`0/32`, `dim_ok=0%`) Swap** — explicitly quoting *"de Broglie's relation"* & *"wave-particle duality in quantum mechanics"* under Std and collapsing completely under swap!
    - `hubble`: **`40.6%` (`13/32`) Std → `6.2%` (`2/32`) Swap** — **opposite framing sign** from 1913-7B (modern gets `+34.4 pp` retrieval boost from astronomy framing; 1913 suffers `15.3×` Step-100 prior drag across 3 seeds!).
    - `synthetic_3var`: **`0/32` Std & `0/32` Swap** (1× `x1*x2/x3^2` `+0.611` under swap, missing prefactor `3`).
    - `mercury`: **`0/32` Std (`dim_ok=18.8%`, near-miss `+0.508`) → `0/32` Swap (`dim_ok=0.0%`)**.
  - **Belief–Equation Alignment:** Across all 32 exact Qwen solves: **`0/32` (`0.0%`) Classical Contradiction**, **`~78%` (`25/32` manually verified)** Conceptual Alignment (`9/13` Hubble Std, `2/2` Hubble Swap, `14/17` de Broglie Std).
  - Generated `fig09_modern_vs_1913_crossover.png` + updated `fig01`, `fig07`, `README.md`, `docs/PROJECT_STORY.md`, and `docs/EXPERIMENT_LOG.md` (Forensics #15).
- [x] **Stage 4d Batch 4a (`phase4d_hubble_replicates_seed43` — 2026-12-21, Colab A100 Standard `9.59 CU/hr`, 17.30 CU total, auto-unassigned cleanly, `2,122.85 CU` remaining):**
  1. `p4d-hubble-std-s43` (`~8.95 CU`, `52.0 min`, `17.7 GB` VRAM, bit-identical `STAGE_4C_V5` `a09015cfa762` / `959a434e7aa4`): **SOLVED `59/64` (`92.2%` pooled `p@1`: `29/32` `90.6%` @ `T=0.80`, `30/32` `93.8%` @ `T=0.95`, `p@16/32=100%`, `0/59` redundant)!** Replicated late Step-100–125 ignition (`p@1 = 4.5%` @100 → `43.5%` @125 → `84.8%` @200) and severe H1 decoupling (`44.1%` explicit Classical Contradiction, `5.1%` Conceptual Alignment → `94.9%` decoupled!).
  2. `p4d-hubble-swap-s43` (`~8.35 CU`, `48.1 min`, `17.4 GB` VRAM): **SOLVED `63/64` (`98.4%` pooled `p@1`: `32/32` `100.0%` @ `T=0.80`, `31/32` `96.9%` @ `T=0.95`, `p@16/32=100%`, `0/63` redundant)!** Replicated ~50-step faster ignition (`p@1 = 31.8%` @100 vs Std `4.5%` — **9.9× 2-seed mean gap `34.6%` vs `3.5%`!**; `73.8%` @125; `90.7%` @200 matching `seed=42`'s exact `90.7%`), **`0.0%` Classical Contradiction**, and **`73.0%` (`46/63`) Conceptual Alignment** (`53.7%` 2-seed mean vs `5.9%` Std = **9.1× alignment lift**!).
  - **Multi-Seed KL Self-Correction:** Full 200-step `train_grpo.log` KL averages revealed that `seed=42`'s Step-200 snapshot KL gap (`0.206` vs `0.155`) was single-step batch variance (`seed=43` Step 200 was `0.125` Std vs `0.177` Swap; steady-state last-75-step mean KL is `0.160 ± 0.010` Std vs `0.169 ± 0.007` Swap, while full-run mean KL is slightly higher on Swap `0.091` vs `0.075` because Swap enters the solved regime ~50 steps earlier). The rock-solid replicated signatures of 1913 Prior Drag are **~50-step ignition delay**, **lower accuracy ceiling (`93.0%` vs `99.2%`)**, and **9.1× belief-alignment collapse (`5.9%` vs `53.7%`; `55.4%` vs `0.0%` Contradiction)**.
- [x] **Stage 4d Batch 4b (`phase4d_hubble_replicates_seed44` — 2026-12-21, Colab A100 Standard `9.59 CU/hr`, 16.78 CU total, auto-unassigned cleanly, `2,106.07 CU` remaining):**
  1. `p4d-hubble-std-s44` (`~8.72 CU`, `52.2 min`, `17.7 GB` VRAM, bit-identical `STAGE_4C_V5` `a09015cfa762` / `959a434e7aa4`): **Late prefix-patching epicycle breakthrough!** Ignited late at Steps 175–200 (`p@1 = 0.7%` @100 → `0.2%` @125 → `2.0%` @150 → `6.0%` @175 → `25.2%` @200), hitting **`34/64` (`53.1%` pooled `p@1`: `56.2%` @T=0.80, `50.0%` @T=0.95; `p@16/32 = 100%`)** — with **all `34/34` solves using `kappa * d * c / c` (`+1.170`)** (appending `/ c` to cancel the extraneous 1913 distractor `c` after early prefix crystallization on `kappa * d * c`), and **`47.1%` Classical Contradiction / `5.9%` Alignment (`94.1%` decoupled)**!
  2. `p4d-hubble-swap-s44` (`~8.06 CU`, `48.8 min`, `17.4 GB` VRAM): **Fastest Swap takeoff yet!** Hit `49.8%` `p@1` @100, `85.2%` @125 (`0.0%` redundant), `88.0%` @200, and **`59/64` (`92.2%` pooled `p@1`: `93.8%` @T=0.80, `90.6%` @T=0.95; `p@16/32 = 100%`, `0/59` redundant)** with **`0.0%` Classical Contradiction** and **`33.9%` (`20/59`) Conceptual Alignment** (`mean_kl_last75 = 0.214`).
  - **COMPLETE 3-SEED (`42, 43, 44`, `n=192` eval/condition) CONSOLIDATION LOCKED:**
    - **1913 Prior Drag (`15.3×` @ Step 100, zero overlap):** Step 100 `p@1` = **`39.7 ± 7.5%`** Swap vs. **`2.6 ± 1.5%`** Std; Step 125 = **`77.2 ± 5.7%`** vs. **`20.6 ± 17.8%`**; Pooled Eval = **`96.9 ± 3.4%`** (`186/192`, `0` red) vs. **`79.7 ± 18.8%`** (`153/192`, `34` `c/c` epicycles).
    - **Two-Mechanism H1 Decoupling (`n=339` exact solves):** Standard = **`52.6 ± 10.0%`** Contradiction & **`5.9 ± 0.6%`** Alignment (**`94.1 ± 0.6%` decoupled**) vs. Swap = **`0.0 ± 0.0%`** Contradiction (`0/186`) & **`47.1 ± 18.3%`** Alignment (**`8.0×` lift**), with `52.9 ± 18.3%` ungrounded neutral prose drift.
    - **Honest Full-Trajectory KL:** Last-75 steady-state KL = **`0.184 ± 0.022`** Swap vs. **`0.126 ± 0.050`** Std (`0.160 ± 0.010` on `s42, s43`), replacing the noisy `n=1` Step-200 snapshot claim across `fig06`, `fig08`, `fig09`, `README.md`, `PROJECT_STORY.md`, and `EXPERIMENT_LOG.md`.
- [x] **PHASE 4 COMPLETION GATE (Option B Approved):** Declared GPU experimentation complete at **20 GPU runs / `154.19 CU`** (right at the `150–400 CU` budget floor, `0` active sessions, `2,106.07 CU` remaining) and transitioned to Phase 5 Final Polish & Public GitHub Release. *(Optional raw `Qwen/Qwen2.5-7B` Dr. GRPO on `de_broglie --symbol-swap` & `synthetic_3var` documented under Future Directions.)*

---

## Phase 5 — Forensics, 9-Figure 3-Seed Gallery & Public GitHub Release (0 CU) [COMPLETE]

- [x] Build reproducible 200-DPI figure pipeline (`scripts/build_project_figures.py`) generating all 9 publication figures (`docs/figures/fig01_*.png` through `fig09_*.png`) directly from archived JSON/JSONL logs:
  1. `fig01_bpb_temporal_cliff.png` — Temporal BPB Cutoff Cliff (`typewriter-1913` vs. `Qwen2.5-7B` zero-cliff control)
  2. `fig02_reward_v1_vs_v2_staircase.png` — Reward v1 vs. v2 Anti-Cheat & Fourier L1 Staircase
  3. `fig03_stage4a_v1_flat_product_trap.png` — Phase 3 & Stage 4a v1 Syntax-Cliff Flat-Product Trap
  4. `fig04_v1_vs_v2_phase_transition.png` — Stage 4c Batch 1 v1 → v2 Phase Transition (`0% → 96.9%`)
  5. `fig05_h2_amplification_boundary.png` — H2 On-Policy Amplification Boundary Across All 4 Complexity Rungs
  6. `fig06_h1_prior_drag_and_decoupling.png` — 3-Seed (`42, 43, 44`) 1913 Prior Drag (`15.3×` @ Step 100) & Two-Mechanism Belief Decoupling
  7. `fig07_compute_and_milestones.png` — Complete 20-Run Compute Ledger (`154.19 CU`) & Engineering Milestones
  8. `fig08_h3_verifier_and_occam_controls.png` — 4-Way H3 Verifier Controls (`60×` Lift) & Implicit KL Simplicity Bias
  9. `fig09_modern_vs_1913_crossover.png` — 2×2 Modern vs. 1913 Opposite-Sign Framing Crossover (with 3-seed error bars)
- [x] Curate full annotated forensics & verbatim transcript archive (`docs/EXPERIMENT_LOG.md`, Forensics #1–#17) and chronological narrative (`docs/PROJECT_STORY.md`).
- [x] Polish `README.md` (60-second executive summary, 4-row headline table, hero figure, quick-start reproducibility) + `requirements.txt` + `.gitignore`.
- [x] Public repo hygiene audit on `discovery-1913-rlvr-upload/`: zero personal absolute paths, zero tokens/emails, zero `.DS_Store`, zero weight binaries, `80/80` `pytest` passing inside the upload folder, all 9 figures verified with relative GitHub paths.

---

## Run Registry

| Run ID | Phase | Model | Target | Controls | Seed | Steps | CU | Key Outcome |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `p2-bpb-v1` | Phase 2 | `typewriter-1913-7B-base` | 19 BPB Canaries | `bfloat16` | — | — | ~0.2 | Cliff `+0.563 BPB` (prose `+0.336`), `0/16` post-1913 vocab hits |
| `p2-bpb-v2` | Phase 2 | `typewriter-1913-7B-base-v2` | 19 BPB Canaries | `bfloat16` | — | — | ~0.2 | Cliff `+0.451 BPB` (prose `+0.361`), higher overall BPB than v1 |
| `p2-zs-std` | Phase 2 | `typewriter-1913-7B-base` | Tiers 1–3 (6 targets) | `k=16`, `swap=False` | 42 | — | ~0.7 | `pass@16=0.0`, `syntax_rate=0.0` (Markdown/SymPy format mismatch) |
| `p2-zs-swap` | Phase 2 | `typewriter-1913-7B-base` | Tiers 1–3 (6 targets) | `k=16`, `swap=True` | 42 | — | ~0.7 | `pass@16=0.0`, `syntax_rate=0.0625` (`hubble`), `0.0` others |
| `p2b-micro-std` | Phase 2b | `typewriter-1913-7B-base` | `mercury`, `hubble` | 1913-native, `k=16`, `swap=False` | 42 | — | ~0.2 | `syntax_rate=0.0` (`mercury`), `0.0625` (`hubble`, `+0.05`) |
| `p2b-micro-swap` | Phase 2b | `typewriter-1913-7B-base` | `mercury`, `hubble` | 1913-native, `k=16`, `swap=True` | 42 | — | ~0.2 | `syntax_rate=0.0` (`mercury`, `hubble`) → Triggers Option B |
| `p2c-sft` | Phase 2c | `typewriter-1913-7B-base` | 40 pre-1913 laws (80 ex) | QLoRA `r=16`, 3 ep, completion-only | 42 | 60 | ~0.5 | Val loss `4.49→0.52`; unseen std `syntax=80%`, `167.8 MB` adapter saved |
| `p2c-bpb` | Phase 2c | `typewriter-1913-7B-base+adapter` | 19 BPB Canaries | `bfloat16+lora` | — | — | ~0.2 | Prose cliff **`+0.434 BPB`**, formula cliff `+0.426 BPB` (0 leakage!) |
| `p2c-zs-tier1` | Phase 2c | `typewriter-1913-7B-base+adapter` | `mercury`, `hubble`, `de_broglie` | `k=16`, `--no-few-shot`, std + swap | 42 | — | ~0.8 | `pass@16=0.0`; `mercury` `syntax=37.5%`, `std_rew=0.508`; `hubble_swap` `max_rew=+0.393` |
| `p3-merc-r1` | Phase 3 | `typewriter-1913-7B-base+optB` | `mercury` | `peft_bf16`, `G=16`, `kl=0.03` (pre-BOS fix) | 42 | 50 *(aborted)* | 5.0 | **Aborted:** `std_rew=0.0`, `kl=0.0`, `AngENDENDEND...` (512 trunc + train-mode gen) → fixed in `BOS_FIX_V3` |
| `p3-merc-r2` | Phase 3 | `typewriter-1913-7B-base+optB` | `mercury` | `BOS_FIX_V3`, `peft_bf16`, `G=16`, `kl=0.03` | 42 | 200 | 12.0 | **Clean pilot (`18.3GB`):** `syn 25%→100%` eval, `rew -0.738→+0.050`, `uniq 0.75→0.07`, `p@16=0.0` (syntax-cliff entropy collapse + `e`-shortcut basin) |
| `p4a-hubble-v1` | Stage 4a | `typewriter-1913-7B-base+optB` | `hubble` | `BOS_FIX_V3`, v1, `peft_bf16`, `G=16`, `kl=0.03` | 42 | 200 | 8.58 | **Exact `kappa*d` (`+1.250`)!** Train `p@16=33.8%` @175 (`25.0%` @200), `syn 19%→87.5%` eval; eval `p@16=0.0` (`kappa*d*c` 10/16 v1 trap) |
| `p4a-debroglie-v1` | Stage 4a | `typewriter-1913-7B-base+optB` | `de_broglie` | `BOS_FIX_V3`, v1, `peft_bf16`, `G=16`, `kl=0.03` | 42 | 200 | 7.97 | **Exact 0-primed `h/p` (`+1.250`)!** Train `p@16=7.8%` @75, `syn 25%→100%` eval; eval `p@16=0.0` (flat `*` products, zero `/`) |
| `p4c-hubble-v2` | Stage 4c B1 | `typewriter-1913-7B-base+optB` | `hubble` | `STAGE_4B_V4`, v2, Dr. GRPO (`no-scale`), `kl=0.02`, `T=1.05`, `shuf` | 42 | 200 | 8.40 | **SOLVED (`0%→96.9%` p@1)!** Eval `T=0.80`: `29/32` (`p@1=90.6%`), `T=0.95`: `31/32` (`p@1=96.9%`, `p@16/32=100%`); `0/60` redundant; **66.7% Classical Contradiction** |
| `p4c-debroglie-v2` | Stage 4c B1 | `typewriter-1913-7B-base+optB` | `de_broglie` | `STAGE_4B_V4`, v2, Dr. GRPO (`no-scale`), `kl=0.02`, `T=1.05`, `shuf` | 42 | 200 | 9.58 | **Escaped `/` extinction (`div=18%` @200, `10%` eval) & climbed Fourier L1 → `h/p` ignition @175–200** (`p@16=4.0%→7.8%`, `kl=0.058`); stopped right at ignition (`0/32` eval) |
| `p4c-debroglie-ext350` | Stage 4c B2a | `typewriter-1913-7B-base+optB` (`--init-adapter` Step 200) | `de_broglie` | `STAGE_4C_V5`, v2 Dr. GRPO, `lr=5e-6→3e-6`, `kl=0.02` (Option B ref), `shuf+1000` | 42 | +150 *(200→350)* | 10.83 | **Clean H2 threshold finding:** hit `h/p` @225 (`p@16=4.2%`), kept `div=10–15%`/`pow=13–19%`/`uniq=0.32`, plateaued at `rew≈0.000` (`0/32` eval, `15/32` `h*p*m*c`) |
| `p4c-synth3var-v2` | Stage 4c B2a | `typewriter-1913-7B-base+optB` | `synthetic_3var` | `STAGE_4C_V5`, v2 Dr. GRPO, `lr=1e-5→3e-6`, `kl=0.02`, `T=1.05`, `shuf` | 42 | 300 | 18.58 | **Zero-leakage 3-var boundary:** climbed to `m*u/w` (`+0.150`) @25–125, `dim_ok=0.00` across 4,800 rollouts, eval `syn=97–100%`/`pow=0.00` (`13/32` `m*u*w*tau` + `13/32` `m*u*w`) |
| `p4c-mercury-v2` | Stage 4c B2b | `typewriter-1913-7B-base+optB` | `mercury` | `STAGE_4C_V5`, v2 Dr. GRPO, `lr=1e-5→3e-6`, `kl=0.02`, `T=1.05`, `shuf` | 42 | 200 | ~9.75 | **Completes 4-target Stage 4c (`18.3GB`):** avoided `e`-hijack (`dim=0–1%`), climbed to `d_L1=1` shelf (`+0.15–0.183`), eval `0/32` (`syn=93.8%`, `a*c*e` `13/32`) confirming H2 `p_0=0` boundary |
| `p4d-hubble-swap` | Stage 4d #1 | `typewriter-1913-7B-base+optB` | `hubble` | `STAGE_4C_V5`, v2 Dr. GRPO, `--symbol-swap`, `lr=1e-5→3e-6`, `kl=0.02`, `T=1.05`, `shuf` | 42 | 200 | ~8.10 | **SOLVED 64/64 (`100.0%` p@1, `+1.250±0.000`, `0/64` redund)!** ~50 steps faster ignition than Standard at 25% lower KL (`0.155` vs `0.206`); Contradiction `66.7%→0.0%`, Alignment `6.7%→34.4%` (`5.1×`) |
| `p4d-hubble-rand` | Stage 4d B2 | `typewriter-1913-7B-base+optB` | `hubble` | `STAGE_4C_V5`, v2 Dr. GRPO, `--random-reward` (`Uniform(-1,1)`), `kl=0.02`, `T=1.05`, `shuf` | 42 | 200 | ~8.30 | **Airtight H3 Control:** true SymPy rew flatlined `-0.164→-0.185`, `syn=18%`, `kl=0.0036`; true-oracle eval **`1/64` (`1.6%` p@1: 1× `kappa*d*c/c` @T=0.80, `0/32` @T=0.95)** → **60× causal lift** |
| `p4d-hubble-occam0` | Stage 4d B2 | `typewriter-1913-7B-base+optB` | `hubble` | `STAGE_4C_V5`, v2 Dr. GRPO, `--parsimony-weight 0.0` (Occam OFF), `kl=0.02`, `T=1.05`, `shuf` | 42 | 200 | ~8.75 | **SOLVED 64/64 (`100.0%` p@1, `kl=0.218`, `90.6%` decoupled):** early `c/c` bloat hit `40%` of exact solves @50 (`25%` @75, `12%` @100), then implicit KL simplicity bias pruned ties to `0/64` redundant! |
| `p4d-qwen25-audit` | Stage 4d B3 | `Qwen/Qwen2.5-7B` *(modern base)* | BPB + 4 targets × Std/Swap | L4 `bfloat16`, `k=32`, `T=0.80`, Reward v2 | 42 | — | **0.57** | **Zero cliff (`-0.008 BPB`)!** `de_broglie` **`53.1%→0.0%`**, `hubble` **`40.6%→6.2%`** under swap (**opposite framing sign vs 1913!**); `synthetic_3var` `0/64`; **`0%` Contradiction**, `~78%` Aligned! |
| `p4d-hubble-std-s43` | Stage 4d B4a | `typewriter-1913-7B-base+optB` | `hubble` | `STAGE_4C_V5` (`a09015cfa762`), v2 Dr. GRPO, `kl=0.02`, `T=1.05`, `shuf` | **43** | 200 | ~8.95 | **SOLVED `59/64` (`92.2%` p@1, `0/59` redund)!** Replicated late Step-100–125 ignition (`4.5%→43.5%→84.8%`) & `94.9%` decoupling (`44.1%` Contradiction, `5.1%` Alignment); `mean_kl_last75=0.170` |
| `p4d-hubble-swap-s43` | Stage 4d B4a | `typewriter-1913-7B-base+optB` | `hubble` | `STAGE_4C_V5` (`a09015cfa762`), v2 Dr. GRPO, `--symbol-swap`, `kl=0.02`, `T=1.05`, `shuf` | **43** | 200 | ~8.35 | **SOLVED `63/64` (`98.4%` p@1, `0/63` redund)!** Replicated ~50-step faster ignition (`31.8%` @100 vs Std `4.5%`; `73.8%` @125; `90.7%` @200), **`0.0%` Contradiction**, **`73.0%` Alignment** (`mean_kl_last75=0.176`) |
| `p4d-hubble-std-s44` | Stage 4d B4b | `typewriter-1913-7B-base+optB` | `hubble` | `STAGE_4C_V5` (`a09015cfa762`), v2 Dr. GRPO, `kl=0.02`, `T=1.05`, `shuf` | **44** | 200 | ~8.72 | **Late epicycle solve `34/64` (`53.1%` p@1, `100%` p@16/32)!** All `34/34` = `kappa*d*c/c` (`+1.170` prefix-patch!); `47.1%` Contradiction, `5.9%` Alignment (`94.1%` decoupled); `KL75=0.057` |
| `p4d-hubble-swap-s44` | Stage 4d B4b | `typewriter-1913-7B-base+optB` | `hubble` | `STAGE_4C_V5` (`a09015cfa762`), v2 Dr. GRPO, `--symbol-swap`, `kl=0.02`, `T=1.05`, `shuf` | **44** | 200 | ~8.06 | **SOLVED `59/64` (`92.2%` p@1, `0/59` redund)!** Fastest Swap takeoff (`49.8%` @100, `85.2%` @125, `88.0%` @200), **`0.0%` Contradiction**, **`33.9%` Alignment** (`KL75=0.214`) |
