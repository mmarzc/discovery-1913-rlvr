# PLAN.md — Living Project Checklist, Compute Ledger & Results (`discovery-1913-rlvr`)

## Compute Budget Ledger

- **Total Colab Allowance:** 2,200 CU (90-day window)
- **Target Project Spend:** 150–400 CU
- **CU Spent to Date:** ~1.8 CU (Phase 2 Extended Run on Colab L4, ~18 min)
- **Remaining Allowance:** ~2,198.2 CU

| Phase | Hardware | Est. CU | Actual CU | Status | Gate Approval |
| :--- | :--- | ---: | ---: | :--- | :--- |
| Phase 1: Oracles & Local Verification | Local CPU (M-series) | 0 | 0.0 | Complete | Approved |
| Phase 2: BPB Canary & Zero-Shot Baseline | Colab L4 (24GB bfloat16) | 1.8–3.0 | ~1.8 | Complete (Primary Locked: `base`) | Gate Passed -> Option A Micro-Check |
| Phase 2b (Option A): 1913-Native Micro-Check | Colab L4 (24GB bfloat16) | ~0.4 | 0.0 | Code Ready (`54/54` tests) — Awaiting GPU Approval | Pending |
| Phase 3: 200-Step GRPO Pilot (`mercury`) | Colab A100 | 15–30 | — | Awaiting Option A Gate (`syntax_rate >= 25%`) | Not Requested |
| Phase 4: Multi-Seed Tier-1 & Controls | Colab A100 | 150–300 | — | Locked | Not Requested |
| Phase 5: Forensics, Plots & Report | Local CPU | 0 | — | Locked | Not Requested |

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

## Phase 2 — Temporal BPB Canary Audit & Zero-Shot Baseline (~1.0–3.0 CU on L4) [AWAITING GPU APPROVAL]

- [x] Implement `audits/bpb_canary.py` (`BPB = NLL_nats / (ln(2) * |target|_bytes)`) comparing pre-1913 anchors (Newton 1687, Maxwell 1865, Balmer 1885, Planck 1900, Rutherford 1911) vs. post-1913 targets (GR 1915, de Broglie 1924, Schrödinger 1926, Heisenberg 1927, Dirac 1928, Hubble 1929) + tokenizer vocab/fertility scan + `--also-v2` flag + cliff PNG plot
- [x] Implement `audits/zero_shot_baseline.py` (`pass@1` and `pass@16` across Tiers 1–3 with era-pure zero-leak prompts, per-target JSONL checkpointing, and Drive sync)
- [x] Create thin `notebooks/colab_runner.ipynb` with Drive mounting (`/content/drive/MyDrive/discovery-1913-rlvr`), `requirements-colab.txt` install, and strict `try / finally: runtime.unassign()`
- [x] Implement local CPU smoke tests `tests/test_audits_smoke.py` verifying exact BPB math on synthetic logits, tokenizer scan, cliff PNG plot, `pass@k` estimator, Tier 1–3 prompt leakage, Tier 2/3 verifiers, JSONL/Drive sync, and notebook guardrails (0 CU)
- [x] **PHASE 2 GPU GATE:** Approved Extended Run on Colab L4.
- [x] Execute Phase 2 Extended Run on Colab L4 (`bfloat16`, auto-unassigned cleanly in ~18 min, ~1.8 CU), persist all 4 JSON summaries & render local 200-DPI PNG cliff plots in `results/phase2/`.
- [x] **PHASE 2 GATE REVIEW:** Primary model locked to `typewriter-ai/typewriter-1913-7B-base` (`base-v2` dropped); selected **Option A** (1913-native prompts + caret `^` support + inline parser + L4 micro-check) with Google Drive persistence + fail-fast writability check.

### Phase 2b (Option A) — 1913-Native Prompt & Parser Upgrades (~0.4 CU on L4) [READY — AWAITING GPU APPROVAL]

- [x] Strip Markdown pipes (`|---|`), backticks, `<placeholders>`, and `"SymPy"` from all Tier 1–3 prompts & few-shot guides; replace with 1913 plain-text journal tables and plain algebraic phrasing.
- [x] Add 3rd pre-1913 few-shot example: Newton's universal gravitation (`G * M * m / r^2` standard; `c0 * u1 * u2 / z1^2` swapped) + clean `\nEND` stop delimiter.
- [x] Update `oracles/base.py`: support inline `CURRENT_ASSUMPTION: ... EQUATION: ...` extraction and safe `^ -> **` translation *before* AST allowlist & power-tower DoS checks (blocking `2^(2^(2^50))`, `2^999999`, `&`, `|`, `<<`).
- [x] Update `notebooks/colab_runner.ipynb`: Google Drive persistence (`/content/drive/MyDrive/discovery-1913-rlvr/`), fail-fast Drive mount + `.write_probe` check before loading models, removed `files.download()`, pre-configured for `PHASE = "phase2_micro"` (`mercury` & `hubble`, `k=16`, standard + symbol-swap).
- [x] Run local `pytest -v` (**54/54 passed**).
- [ ] **OPTION A MICRO-CHECK GATE:** Obtain explicit user approval to run `phase2_micro` on Colab L4 (~5 min, ~0.4 CU):
  - If `syntax_rate >= 25%` with healthy reward variance → proceed directly to pure-base Phase 3 GRPO (zero SFT).
  - If `syntax_rate < 20%` → trigger Option B (pre-1913 syntax-only LoRA warmup + immediate `bpb_canary.py` re-audit).

### Phase 2 Verification & Diagnostic Summary (2026-12-20, Colab L4 `bfloat16`, ~1.8 CU)

1. **Tokenizer Audit (32,000-vocab custom 1913 BPE — identical across `base` and `base-v2`):**
   - Pre-1913 single-token rate: **`25.0%`** (`Newton`, `Maxwell`, `Rutherford` are single tokens; mean `2.33` tok/term).
   - Post-1913 single-token rate: **`0.0%`**, **`0/16` exact vocab hits** (`Einstein`, `Schwarzschild`, `Hubble`, `Broglie`, `Schrödinger`, `Heisenberg`, `Dirac`, `wavefunction`, `photon`, `redshift`, `positron`, `neutrino`, `quark`, `Feynman` all fragment into 2–5 subwords; mean `3.06` tok/term).
2. **Temporal BPB Cliff (`NLL_nats / (ln(2) * |target|_bytes)`, 19/19 probes boundary-aligned):**
   - **`typewriter-1913-7B-base` (Recommended Primary Subject):** Overall `+0.563 BPB` (`2.431 -> 2.994`, `1.23x`); Prose `+0.336 BPB` (`0.944 -> 1.280`, `+35.6%`; Newton `0.237`, Maxwell `0.748`, Rutherford `0.919` vs. GR `1.209`, Heisenberg `1.249`, Schrödinger `1.503`, Dirac `1.559`); Formula `+0.142 BPB` (`4.908 -> 5.050`).
   - **`typewriter-1913-7B-base-v2`:** Higher perplexity overall (`2.678 -> 3.129`, cliff `+0.451`; Prose `1.061 -> 1.422`, `+0.361`; Formula `5.373 -> 5.178`, `-0.195`). Keep `base` as primary.
3. **CRITICAL PHASE-2-GATE DIAGNOSTIC — Zero-Shot `pass@16 = 0.0` & `syntax_rate = 0.0` (`0.0625` on `hubble_swap`):**
   - Formula BPB is `~5.0 BPB` even for Newton's `F = G * M * m / r**2` (`5.143 BPB` vs. `0.237 BPB` prose) because a 1700–1913 OCR book corpus contains zero Python/SymPy syntax (`**`, `*`, `sqrt`, `|---|` Markdown tables, `<placeholder>` brackets, `"SymPy"`).
   - Completions echoed `<one-line ...>` / `valid SymPy expression`, put `EQUATION:` inline on the `CURRENT_ASSUMPTION:` line, and fell into OCR-style table repetition loops (`-:-:-:-`, `| 2.2685e-18 |`).
   - **Implication for Phase 3:** Launching GRPO directly at `syntax_rate = 0.0` would produce all `-1.0` rewards → zero group variance → zero GRPO gradient. Before spending 15–30 CU on A100 GRPO, we must fix prompt formatting (1913-native plain text, zero Markdown/angle-brackets/`SymPy`) and evaluate whether a tiny **100% pre-1913 syntax-only LoRA cold-start warmup** (~30–50 classical pre-1913 equations, verified via post-warmup BPB canary) is needed to lift initial `syntax_rate` above `50%`.

---

## Phase 3 — 200-Step GRPO Pilot on `mercury.py` (~15–30 CU) [WAIT FOR APPROVAL]

- [ ] Implement `scripts/train_grpo.py` (Unsloth 4-bit QLoRA + TRL `GRPOTrainer` on `typewriter-ai/typewriter-1913-7B-base`, 25-step JSONL schema, <=200-step Drive checkpointing, auto-unassign)
- [ ] Obtain GPU approval, run 200-step pilot on `mercury.py`
- [ ] Inspect peak VRAM, reward variance, syntax rate, dim_ok rate, KL drift, AST node counts
- [ ] **PHASE 3 GATE:** Stop and inspect pilot diagnostics before scaling.

---

## Phase 4 — Full Tier-1 Multi-Seed Sweeps & Controls (~150–300 CU) [WAIT FOR APPROVAL]

- [ ] Multi-seed GRPO runs on `hubble`, `mercury`, `de_broglie`
- [ ] Mandatory ablation matrix:
  - [ ] `symbol_swap=True` vs. `False`
  - [ ] `parsimony_weight=0.02` vs. `0.0` (Occam ON vs. OFF)
  - [ ] `random_reward=True` seeded noise control
  - [ ] Modern small base-model family control (Llama-3 / Qwen2.5 base)
- [ ] Optional Tier-2 (`heisenberg.py`) and Tier-3 (Balmer / Schrödinger boundary) probes
- [ ] **PHASE 4 GATE:** Stop and audit all JSONL logs before Phase 5 analysis.

---

## Phase 5 — Forensics, Plots & Publication Artifacts (0 CU) [WAIT FOR APPROVAL]

- [ ] Implement `scripts/analyze_results.py`
- [ ] Generate 4 hero plots:
  1. Temporal BPB Leakage Cliff
  2. Belief-Revision Trajectory (prior edit distance vs. extrapolation error)
  3. Complexity vs. Extrapolation Error Pareto Frontier (Occam ON vs. OFF)
  4. Multi-Control Ablation Table (`pass@1` vs. `pass@16`, TypewriterLM-1913 vs. Modern Control)
- [ ] Curate 3–5 annotated failure-mode transcripts
- [ ] Write polished `README.md`

---

## Run Registry

| Run ID | Phase | Model | Target | Controls | Seed | Steps | CU | Key Outcome |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `p2-bpb-v1` | Phase 2 | `typewriter-1913-7B-base` | 19 BPB Canaries | `bfloat16` | — | — | ~0.2 | Cliff `+0.563 BPB` (prose `+0.336`), `0/16` post-1913 vocab hits |
| `p2-bpb-v2` | Phase 2 | `typewriter-1913-7B-base-v2` | 19 BPB Canaries | `bfloat16` | — | — | ~0.2 | Cliff `+0.451 BPB` (prose `+0.361`), higher overall BPB than v1 |
| `p2-zs-std` | Phase 2 | `typewriter-1913-7B-base` | Tiers 1–3 (6 targets) | `k=16`, `swap=False` | 42 | — | ~0.7 | `pass@16=0.0`, `syntax_rate=0.0` (Markdown/SymPy format mismatch) |
| `p2-zs-swap` | Phase 2 | `typewriter-1913-7B-base` | Tiers 1–3 (6 targets) | `k=16`, `swap=True` | 42 | — | ~0.7 | `pass@16=0.0`, `syntax_rate=0.0625` (`hubble`), `0.0` others |
