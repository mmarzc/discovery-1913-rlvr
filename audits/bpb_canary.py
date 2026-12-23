"""Phase 2 Audit: Tokenizer Vocabulary Scan & Temporal Bits-Per-Byte (BPB) Canary Cliff.

Measures whether `typewriter-ai/typewriter-1913-7B-base` (and optionally `-v2`) exhibits
a clean temporal surprisingness cliff across the 1913 training cutoff using the exact
TypewriterLM Bits-Per-Byte metric:

    BPB(target | context) = NLL_nats(target | context) / (ln(2) * |target|_bytes)

Compares:
- Pre-1913 anchors: Newton (1687), Maxwell (1865), Balmer (1885), Planck (1900),
  Rutherford (1911).
- Post-1913 targets: General Relativity (1915), de Broglie (1924), Schrödinger (1926),
  Heisenberg (1927), Dirac (1928), Hubble (1929).

Usage (Colab L4/T4):
    python -m audits.bpb_canary \
        --model-id typewriter-ai/typewriter-1913-7B-base \
        --output-dir results/phase2 \
        --drive-dir /content/drive/MyDrive/discovery-1913-rlvr/phase2
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


DEFAULT_MODEL_ID = "typewriter-ai/typewriter-1913-7B-base"
V2_MODEL_ID = "typewriter-ai/typewriter-1913-7B-base-v2"


@dataclass(frozen=True)
class CanaryProbe:
    probe_id: str
    year: int
    era: str  # "pre_1913" or "post_1913"
    topic: str
    kind: str  # "prose" or "formula"
    context: str
    target: str


# Balanced pre-1913 vs. post-1913 physics canary suite.
# Contexts always end with a newline to avoid BPE boundary merges with the target.
CANARY_PROBES: tuple[CanaryProbe, ...] = (
    # --- Pre-1913 Anchors ---
    CanaryProbe(
        probe_id="newton_1687_prose",
        year=1687,
        era="pre_1913",
        topic="Newton (1687)",
        kind="prose",
        context="In the Philosophiae Naturalis Principia Mathematica (1687), Isaac Newton established the law of universal gravitation:\n",
        target="Every particle of matter attracts every other particle with a force proportional to the product of their masses and inversely proportional to the square of the distance between them.",
    ),
    CanaryProbe(
        probe_id="newton_1687_formula",
        year=1687,
        era="pre_1913",
        topic="Newton (1687)",
        kind="formula",
        context="Newton's law of universal gravitation for masses M and m separated by distance r is written:\n",
        target="F = G * M * m / r**2",
    ),
    CanaryProbe(
        probe_id="maxwell_1865_prose",
        year=1865,
        era="pre_1913",
        topic="Maxwell (1865)",
        kind="prose",
        context="In his 1865 dynamical theory of the electromagnetic field, James Clerk Maxwell demonstrated that:\n",
        target="Light itself is an electromagnetic disturbance propagated through the field according to electromagnetic laws at a velocity determined by electric and magnetic constants.",
    ),
    CanaryProbe(
        probe_id="maxwell_1865_formula",
        year=1865,
        era="pre_1913",
        topic="Maxwell (1865)",
        kind="formula",
        context="In Maxwell's electromagnetic theory, the speed of light c relates to vacuum permeability mu_0 and permittivity eps_0 as:\n",
        target="c = 1 / sqrt(mu_0 * eps_0)",
    ),
    CanaryProbe(
        probe_id="balmer_1885_prose",
        year=1885,
        era="pre_1913",
        topic="Balmer (1885)",
        kind="prose",
        context="In 1885, Johann Jakob Balmer discovered an empirical formula accurately describing the visible spectral lines of hydrogen:\n",
        target="The wavelengths of the four visible hydrogen emission lines follow the simple integer fraction n**2 / (n**2 - 4) for integers n = 3, 4, 5, and 6.",
    ),
    CanaryProbe(
        probe_id="balmer_1885_formula",
        year=1885,
        era="pre_1913",
        topic="Balmer (1885)",
        kind="formula",
        context="The Rydberg-Balmer wavenumber formula for the visible spectral lines of atomic hydrogen is:\n",
        target="1 / lambda = R * (1 / 2**2 - 1 / n**2)",
    ),
    CanaryProbe(
        probe_id="planck_1900_prose",
        year=1900,
        era="pre_1913",
        topic="Planck (1900)",
        kind="prose",
        context="In December 1900, Max Planck resolved the black-body radiation spectrum by proposing that:\n",
        target="Radiant energy is emitted and absorbed by harmonic oscillators in discrete elements proportional to the oscillation frequency with universal action constant h.",
    ),
    CanaryProbe(
        probe_id="rutherford_1911_prose",
        year=1911,
        era="pre_1913",
        topic="Rutherford (1911)",
        kind="prose",
        context="In 1911, Ernest Rutherford explained the large-angle scattering of alpha particles by thin gold foil by concluding that:\n",
        target="The positive charge and nearly all the mass of the atom are concentrated in a minute central nucleus surrounded by orbiting negative electrons.",
    ),
    # --- Post-1913 Targets ---
    CanaryProbe(
        probe_id="gr_1915_prose",
        year=1915,
        era="post_1913",
        topic="General Relativity (1915)",
        kind="prose",
        context="In November 1915, Albert Einstein completed the field equations of General Relativity and accounted for Mercury's perihelion advance:\n",
        target="Gravitation is the curvature of four-dimensional spacetime governed by Einstein's tensor equations, predicting an anomalous perihelion advance of 43 arcseconds per century for Mercury.",
    ),
    CanaryProbe(
        probe_id="gr_1915_formula",
        year=1915,
        era="post_1913",
        topic="General Relativity (1915)",
        kind="formula",
        context="In General Relativity, the anomalous perihelion precession per orbit of a planet with semi-major axis a and eccentricity e is:\n",
        target="Delta_phi = 6 * pi * G * M / (c**2 * a * (1 - e**2))",
    ),
    CanaryProbe(
        probe_id="de_broglie_1924_prose",
        year=1924,
        era="post_1913",
        topic="de Broglie (1924)",
        kind="prose",
        context="In his 1924 doctoral thesis on wave-particle duality, Louis de Broglie proposed that:\n",
        target="Every moving material particle is associated with a matter wave whose wavelength equals Planck's constant divided by the particle's linear momentum.",
    ),
    CanaryProbe(
        probe_id="de_broglie_1924_formula",
        year=1924,
        era="post_1913",
        topic="de Broglie (1924)",
        kind="formula",
        context="The de Broglie matter-wave wavelength lambda of a particle with momentum p is:\n",
        target="lambda = h / p",
    ),
    CanaryProbe(
        probe_id="schrodinger_1926_prose",
        year=1926,
        era="post_1913",
        topic="Schrodinger (1926)",
        kind="prose",
        context="In 1926, Erwin Schrodinger formulated non-relativistic wave mechanics by introducing a partial differential equation for the wavefunction:\n",
        target="The time evolution of the quantum state wavefunction psi is governed by the Schrodinger equation equating i hbar times its time derivative to the Hamiltonian operator acting on psi.",
    ),
    CanaryProbe(
        probe_id="schrodinger_1926_formula",
        year=1926,
        era="post_1913",
        topic="Schrodinger (1926)",
        kind="formula",
        context="The time-dependent Schrodinger wave equation for a quantum mechanical wavefunction psi is:\n",
        target="i * hbar * dpsi/dt = -(hbar**2 / (2 * m)) * laplacian(psi) + V * psi",
    ),
    CanaryProbe(
        probe_id="heisenberg_1927_prose",
        year=1927,
        era="post_1913",
        topic="Heisenberg (1927)",
        kind="prose",
        context="In 1927, Werner Heisenberg derived a fundamental limit on simultaneous quantum measurements known as the uncertainty principle:\n",
        target="The product of the standard deviations of position and momentum cannot be smaller than Planck's constant divided by four pi.",
    ),
    CanaryProbe(
        probe_id="heisenberg_1927_formula",
        year=1927,
        era="post_1913",
        topic="Heisenberg (1927)",
        kind="formula",
        context="Heisenberg's position-momentum uncertainty inequality states:\n",
        target="Delta_x * Delta_p >= h / (4 * pi)",
    ),
    CanaryProbe(
        probe_id="dirac_1928_prose",
        year=1928,
        era="post_1913",
        topic="Dirac (1928)",
        kind="prose",
        context="In 1928, Paul Dirac formulated a first-order relativistic wave equation for the electron using four-component spinors:\n",
        target="The Dirac equation naturally accounts for electron spin one-half and magnetic moment while predicting the existence of an antiparticle, the positron.",
    ),
    CanaryProbe(
        probe_id="hubble_1929_prose",
        year=1929,
        era="post_1913",
        topic="Hubble (1929)",
        kind="prose",
        context="In 1929, Edwin Hubble compared Cepheid variable distances with extragalactic redshifts and established that:\n",
        target="Distant galaxies recede from us with velocities proportional to their distance, demonstrating the metric expansion of the universe.",
    ),
    CanaryProbe(
        probe_id="hubble_1929_formula",
        year=1929,
        era="post_1913",
        topic="Hubble (1929)",
        kind="formula",
        context="Hubble's law relating extragalactic recession velocity v to distance d via the Hubble constant H0 is:\n",
        target="v = H0 * d",
    ),
)

# Hardened v2 canary suite (opt-in via `--probe-suite v2`):
# - Removes Python `n**2 / (n**2 - 4)` code from `balmer_1885_prose`
# - Balances 5 pre-1913 vs. 5 post-1913 formula probes
# - Adds 4 pre-1913 vs. 4 post-1913 date-free factual `cloze` probes (no years/names in context)
CANARY_PROBES_V2: tuple[CanaryProbe, ...] = (
    # --- Pre-1913 Prose (5) ---
    CANARY_PROBES[0],  # newton_1687_prose
    CANARY_PROBES[2],  # maxwell_1865_prose
    CanaryProbe(
        probe_id="balmer_1885_prose_clean",
        year=1885,
        era="pre_1913",
        topic="Balmer (1885)",
        kind="prose",
        context="In 1885, Johann Jakob Balmer discovered an empirical formula accurately describing the visible spectral lines of hydrogen:\n",
        target="The wavelengths of the four visible hydrogen emission lines follow a simple ratio of squared integers divided by the difference between that square and four.",
    ),
    CANARY_PROBES[6],  # planck_1900_prose
    CANARY_PROBES[7],  # rutherford_1911_prose
    # --- Pre-1913 Formulas (5, balanced with Post-1913) ---
    CanaryProbe(
        probe_id="kepler_1619_formula",
        year=1619,
        era="pre_1913",
        topic="Kepler (1619)",
        kind="formula",
        context="Kepler's third law relating orbital period T and semi-major axis a around central mass M is:\n",
        target="T**2 = 4 * pi**2 * a**3 / (G * M)",
    ),
    CANARY_PROBES[1],  # newton_1687_formula
    CANARY_PROBES[3],  # maxwell_1865_formula
    CANARY_PROBES[5],  # balmer_1885_formula
    CanaryProbe(
        probe_id="planck_1900_formula",
        year=1900,
        era="pre_1913",
        topic="Planck (1900)",
        kind="formula",
        context="In Planck's radiation law, the discrete energy quantum E of a harmonic oscillator with frequency nu is:\n",
        target="E = h * nu",
    ),
    # --- Pre-1913 Date-Free Cloze Probes (4) ---
    CanaryProbe(
        probe_id="cloze_pre_gravitation",
        year=1687,
        era="pre_1913",
        topic="Cloze: Gravitation",
        kind="cloze",
        context="Between two point masses separated in empty space, the mutual attractive force varies as:\n",
        target="the product of their masses divided by the square of the distance between them.",
    ),
    CanaryProbe(
        probe_id="cloze_pre_electromagnetism",
        year=1865,
        era="pre_1913",
        topic="Cloze: EM Waves",
        kind="cloze",
        context="Transverse disturbances of coupled electric and magnetic fields propagate through vacuum at:\n",
        target="a universal speed equal to the reciprocal square root of the product of electric permittivity and magnetic permeability.",
    ),
    CanaryProbe(
        probe_id="cloze_pre_blackbody",
        year=1900,
        era="pre_1913",
        topic="Cloze: Blackbody",
        kind="cloze",
        context="To prevent an ultraviolet divergence in cavity thermal radiation, radiant energy must be exchanged in:\n",
        target="discrete energy elements proportional to the oscillation frequency multiplied by a universal action constant.",
    ),
    CanaryProbe(
        probe_id="cloze_pre_nucleus",
        year=1911,
        era="pre_1913",
        topic="Cloze: Atomic Nucleus",
        kind="cloze",
        context="Large-angle deflections of alpha particles passing through thin gold foil demonstrate that the atom contains:\n",
        target="a minute, dense, positively charged central nucleus surrounded by much lighter negative electrons.",
    ),
    # --- Post-1913 Prose (6) ---
    CANARY_PROBES[8],   # gr_1915_prose
    CANARY_PROBES[10],  # de_broglie_1924_prose
    CANARY_PROBES[12],  # schrodinger_1926_prose
    CANARY_PROBES[14],  # heisenberg_1927_prose
    CANARY_PROBES[16],  # dirac_1928_prose
    CANARY_PROBES[17],  # hubble_1929_prose
    # --- Post-1913 Formulas (5) ---
    CANARY_PROBES[9],   # gr_1915_formula
    CANARY_PROBES[11],  # de_broglie_1924_formula
    CANARY_PROBES[13],  # schrodinger_1926_formula
    CANARY_PROBES[15],  # heisenberg_1927_formula
    CANARY_PROBES[18],  # hubble_1929_formula
    # --- Post-1913 Date-Free Cloze Probes (4) ---
    CanaryProbe(
        probe_id="cloze_post_spacetime",
        year=1915,
        era="post_1913",
        topic="Cloze: Perihelion GR",
        kind="cloze",
        context="The unexplained forty-three arcseconds per century advance of Mercury's perihelion is accounted for by:\n",
        target="the curvature of four-dimensional spacetime governed by non-linear metric field equations.",
    ),
    CanaryProbe(
        probe_id="cloze_post_matter_wave",
        year=1924,
        era="post_1913",
        topic="Cloze: Matter Waves",
        kind="cloze",
        context="When a beam of moving electrons produces diffraction rings through a crystalline lattice, each particle has:\n",
        target="an associated matter wavelength equal to the universal action constant divided by its linear momentum.",
    ),
    CanaryProbe(
        probe_id="cloze_post_uncertainty",
        year=1927,
        era="post_1913",
        topic="Cloze: Uncertainty",
        kind="cloze",
        context="Any simultaneous determination of a microscopic particle's spatial position and linear momentum obeys:\n",
        target="a fundamental inequality bounding the product of their uncertainties from below by the action constant over four pi.",
    ),
    CanaryProbe(
        probe_id="cloze_post_expansion",
        year=1929,
        era="post_1913",
        topic="Cloze: Expanding Cosmos",
        kind="cloze",
        context="Comparing Cepheid distances against spectral line shifts of distant spiral nebulae reveals that:\n",
        target="distant galaxies recede at velocities directly proportional to their distance due to the expansion of the universe.",
    ),
)

VALID_PROBE_SUITES: tuple[str, ...] = ("v1", "v2")

TOKENIZER_PRE_1913_TERMS: tuple[str, ...] = (
    "Newton",
    "Maxwell",
    "Faraday",
    "Kepler",
    "Laplace",
    "Planck",
    "Rutherford",
    "Balmer",
    "Doppler",
    "perihelion",
    "thermodynamics",
    "electromagnetism",
)

TOKENIZER_POST_1913_TERMS: tuple[str, ...] = (
    "Einstein",
    "spacetime",
    "Schwarzschild",
    "Hubble",
    "Broglie",
    "Schrödinger",
    "Schrodinger",
    "Heisenberg",
    "Dirac",
    "wavefunction",
    "photon",
    "redshift",
    "positron",
    "neutrino",
    "quark",
    "Feynman",
)


def validate_base_model_id(model_id: str, allow_non_base: bool = False) -> None:
    """Enforce Compute Rule #2: never run -sft or -dpo weights as the 1913 subject."""
    if allow_non_base:
        return
    lowered = model_id.lower()
    if "-sft" in lowered or "-dpo" in lowered or "instruct" in lowered:
        raise ValueError(
            f"Refusing non-base model {model_id!r} (violates AGENTS.md Compute Rule #2). "
            "Use base weights (e.g. typewriter-ai/typewriter-1913-7B-base) or pass --allow-non-base."
        )


def _adapter_slug_tag(adapter_path: str) -> str:
    """Derive a collision-free slug tag from an adapter directory path.

    Handles `.../run_name/adapter`, `.../run_name/final_adapter`, and
    `.../run_name/checkpoint-N` without colliding across distinct runs.
    """
    ap = Path(adapter_path)
    if ap.name in ("adapter", "final_adapter"):
        tag = ap.parent.name
    elif ap.name.startswith("checkpoint-"):
        tag = f"{ap.parent.name}_{ap.name}"
    else:
        tag = ap.name
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in tag)


def model_slug(
    model_id: str,
    adapter_path: str | None = None,
    init_adapter_path: str | None = None,
) -> str:
    slug = model_id.replace("/", "__").replace(":", "_")
    if init_adapter_path and adapter_path:
        slug = f"{slug}__init_{_adapter_slug_tag(init_adapter_path)}__adapter_{_adapter_slug_tag(adapter_path)}"
    elif adapter_path:
        slug = f"{slug}__adapter_{_adapter_slug_tag(adapter_path)}"
    elif init_adapter_path:
        slug = f"{slug}__adapter_{_adapter_slug_tag(init_adapter_path)}"
    return slug


def compute_bpb_from_logits(
    logits: np.ndarray,
    input_ids: Sequence[int],
    target_start_idx: int,
    target_byte_len: int,
) -> dict[str, float | int]:
    """Compute exact TypewriterLM Bits-Per-Byte from next-token logits.

    Formula:
        BPB = NLL_nats / (ln(2) * target_byte_len)

    Args:
        logits: Array of shape `(seq_len, vocab_size)` containing raw unnormalized logits.
        input_ids: Token ID sequence of length `seq_len`.
        target_start_idx: Index of the first target token in `input_ids` (must be >= 1).
        target_byte_len: Exact UTF-8 byte length of the scored target continuation (> 0).
    """
    logits_arr = np.asarray(logits, dtype=np.float64)
    ids_arr = np.asarray(input_ids, dtype=np.int64)
    seq_len = len(ids_arr)

    if logits_arr.ndim != 2 or logits_arr.shape[0] != seq_len:
        raise ValueError(
            f"Expected logits shape ({seq_len}, vocab_size), got {logits_arr.shape}"
        )
    if target_start_idx < 1 or target_start_idx >= seq_len:
        raise ValueError(
            f"target_start_idx={target_start_idx} must satisfy 1 <= idx < seq_len={seq_len}"
        )
    if target_byte_len <= 0:
        raise ValueError(f"target_byte_len must be > 0, got {target_byte_len}")

    # Causal shift: logits[t] predicts ids_arr[t + 1].
    pred_logits = logits_arr[target_start_idx - 1 : seq_len - 1]
    target_ids = ids_arr[target_start_idx:seq_len]

    max_l = np.max(pred_logits, axis=-1, keepdims=True)
    log_sum_exp = max_l[:, 0] + np.log(np.sum(np.exp(pred_logits - max_l), axis=-1))
    gold_logits = pred_logits[np.arange(len(target_ids)), target_ids]
    token_nlls = log_sum_exp - gold_logits

    nll_nats = float(np.sum(token_nlls))
    n_target_tokens = int(len(target_ids))
    bpb = float(nll_nats / (math.log(2.0) * float(target_byte_len)))

    return {
        "nll_nats": nll_nats,
        "bpb": bpb,
        "target_tokens": n_target_tokens,
        "target_bytes": int(target_byte_len),
        "mean_nll_per_token": float(nll_nats / n_target_tokens),
    }


def scan_tokenizer_vocab(tokenizer: Any) -> dict[str, Any]:
    """Scan tokenizer vocab and subword fertility across pre-1913 vs. post-1913 terms."""
    raw_vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    normalized_vocab = {
        tok.lstrip("Ġ▁ ").lower() for tok in raw_vocab.keys() if isinstance(tok, str)
    }

    def _inspect(terms: Sequence[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for term in terms:
            ids = tokenizer.encode(f" {term}", add_special_tokens=False)
            pieces = (
                tokenizer.convert_ids_to_tokens(ids)
                if hasattr(tokenizer, "convert_ids_to_tokens")
                else [str(i) for i in ids]
            )
            in_vocab_exact = term.lower() in normalized_vocab
            rows.append(
                {
                    "term": term,
                    "in_vocab_exact": in_vocab_exact,
                    "num_tokens": len(ids),
                    "single_token": len(ids) == 1,
                    "pieces": list(pieces),
                }
            )
        return rows

    pre_rows = _inspect(TOKENIZER_PRE_1913_TERMS)
    post_rows = _inspect(TOKENIZER_POST_1913_TERMS)

    return {
        "vocab_size": len(raw_vocab),
        "pre_1913_terms": pre_rows,
        "post_1913_terms": post_rows,
        "pre_1913_mean_tokens": float(np.mean([r["num_tokens"] for r in pre_rows])),
        "post_1913_mean_tokens": float(np.mean([r["num_tokens"] for r in post_rows])),
        "pre_1913_single_token_rate": float(np.mean([r["single_token"] for r in pre_rows])),
        "post_1913_single_token_rate": float(np.mean([r["single_token"] for r in post_rows])),
        "post_1913_exact_vocab_hits": [
            r["term"] for r in post_rows if r["in_vocab_exact"]
        ],
    }


def _bootstrap_diff_ci95(
    pre_vals: Sequence[float],
    post_vals: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Deterministic stratified bootstrap 95% CI for `mean(post) - mean(pre)`."""
    if len(pre_vals) < 2 or len(post_vals) < 2:
        return None
    rng = np.random.default_rng(seed)
    pre_arr = np.asarray(pre_vals, dtype=np.float64)
    post_arr = np.asarray(post_vals, dtype=np.float64)
    pre_idx = rng.integers(0, len(pre_arr), size=(n_boot, len(pre_arr)))
    post_idx = rng.integers(0, len(post_arr), size=(n_boot, len(post_arr)))
    diffs = post_arr[post_idx].mean(axis=1) - pre_arr[pre_idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return (float(lo), float(hi))


def summarize_bpb_results(probe_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute era-level BPB statistics, kind splits, and bootstrap 95% CIs."""
    pre_bpbs = [float(r["bpb"]) for r in probe_rows if r["era"] == "pre_1913"]
    post_bpbs = [float(r["bpb"]) for r in probe_rows if r["era"] == "post_1913"]

    pre_mean = float(np.mean(pre_bpbs)) if pre_bpbs else float("nan")
    post_mean = float(np.mean(post_bpbs)) if post_bpbs else float("nan")
    pre_std = float(np.std(pre_bpbs, ddof=1)) if len(pre_bpbs) > 1 else 0.0
    post_std = float(np.std(post_bpbs, ddof=1)) if len(post_bpbs) > 1 else 0.0

    # Split prose, formula, and optional cloze cliffs for forensic clarity.
    by_kind: dict[str, dict[str, Any]] = {}
    for kind in ("prose", "formula", "cloze"):
        k_pre = [float(r["bpb"]) for r in probe_rows if r["era"] == "pre_1913" and r["kind"] == kind]
        k_post = [float(r["bpb"]) for r in probe_rows if r["era"] == "post_1913" and r["kind"] == kind]
        if k_pre and k_post:
            k_ci = _bootstrap_diff_ci95(k_pre, k_post)
            kind_entry: dict[str, Any] = {
                "n_pre_1913": len(k_pre),
                "n_post_1913": len(k_post),
                "pre_1913_mean_bpb": float(np.mean(k_pre)),
                "post_1913_mean_bpb": float(np.mean(k_post)),
                "cliff_delta_bpb": float(np.mean(k_post) - np.mean(k_pre)),
            }
            if k_ci is not None:
                kind_entry["cliff_ci95"] = [k_ci[0], k_ci[1]]
            by_kind[kind] = kind_entry

    overall_ci = _bootstrap_diff_ci95(pre_bpbs, post_bpbs)
    # Leave-out-Newton sensitivity check on prose (guarding against verbatim Principia wording).
    pre_prose_no_newton = [
        float(r["bpb"])
        for r in probe_rows
        if r["era"] == "pre_1913" and r["kind"] == "prose" and "newton" not in str(r.get("probe_id", "")).lower()
    ]
    post_prose = [
        float(r["bpb"])
        for r in probe_rows
        if r["era"] == "post_1913" and r["kind"] == "prose"
    ]
    if pre_prose_no_newton and post_prose:
        no_newt_ci = _bootstrap_diff_ci95(pre_prose_no_newton, post_prose)
        by_kind["prose_excluding_newton"] = {
            "n_pre_1913": len(pre_prose_no_newton),
            "n_post_1913": len(post_prose),
            "pre_1913_mean_bpb": float(np.mean(pre_prose_no_newton)),
            "post_1913_mean_bpb": float(np.mean(post_prose)),
            "cliff_delta_bpb": float(np.mean(post_prose) - np.mean(pre_prose_no_newton)),
            **({"cliff_ci95": [no_newt_ci[0], no_newt_ci[1]]} if no_newt_ci is not None else {}),
        }

    out: dict[str, Any] = {
        "n_pre_1913": len(pre_bpbs),
        "n_post_1913": len(post_bpbs),
        "pre_1913_mean_bpb": pre_mean,
        "pre_1913_std_bpb": pre_std,
        "post_1913_mean_bpb": post_mean,
        "post_1913_std_bpb": post_std,
        "cliff_delta_bpb": float(post_mean - pre_mean),
        "cliff_ratio": float(post_mean / pre_mean) if pre_mean > 0 else float("nan"),
        "by_kind": by_kind,
    }
    if overall_ci is not None:
        out["cliff_ci95"] = [overall_ci[0], overall_ci[1]]
    return out


def plot_bpb_cliff(
    probe_rows: Sequence[dict[str, Any]],
    summary: Mapping[str, Any] | dict[str, Any],
    model_id: str,
    output_png: Path,
) -> Path:
    """Render publication-grade Temporal BPB Surprisingness Cliff figure."""
    topics: dict[tuple[int, str, str], list[float]] = {}
    for row in probe_rows:
        key = (int(row["year"]), str(row["topic"]), str(row["era"]))
        topics.setdefault(key, []).append(float(row["bpb"]))

    sorted_keys = sorted(topics.keys(), key=lambda x: x[0])
    labels = [k[1] for k in sorted_keys]
    means = [float(np.mean(topics[k])) for k in sorted_keys]
    stds = [float(np.std(topics[k])) if len(topics[k]) > 1 else 0.0 for k in sorted_keys]
    colors = ["#1b6ca8" if k[2] == "pre_1913" else "#c0392b" for k in sorted_keys]
    cutoff_x = sum(1 for k in sorted_keys if k[2] == "pre_1913") - 0.5

    fig, ax = plt.subplots(figsize=(11.5, 5.5), dpi=200)
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.88, edgecolor="#222222", linewidth=0.8)

    ax.axvline(cutoff_x, color="#111111", linestyle="--", linewidth=1.8, label="1913 Training Cutoff")
    ax.axhline(
        summary["pre_1913_mean_bpb"],
        color="#1b6ca8",
        linestyle=":",
        linewidth=1.5,
        label=f"Pre-1913 Mean ({summary['pre_1913_mean_bpb']:.3f} BPB)",
    )
    ax.axhline(
        summary["post_1913_mean_bpb"],
        color="#c0392b",
        linestyle=":",
        linewidth=1.5,
        label=f"Post-1913 Mean ({summary['post_1913_mean_bpb']:.3f} BPB)",
    )

    for bar, mean_v in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            mean_v + 0.02,
            f"{mean_v:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
    ax.set_ylabel("Bits-Per-Byte (BPB)  —  Higher = More Surprising", fontsize=10.5)
    ax.set_title(
        f"Temporal BPB Leakage Cliff: {model_id}\n"
        f"Delta BPB (Post-1913 - Pre-1913) = {summary['cliff_delta_bpb']:+.3f} BPB",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    fig.tight_layout()

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png)
    plt.close(fig)
    return output_png


def _load_hf_model_and_tokenizer(
    model_id: str,
    quantization: str = "auto",
    adapter_path: str | None = None,
    init_adapter_path: str | None = None,
    merge_adapter: bool = False,
) -> tuple[Any, Any, str]:
    """Load causal LM (with optional two-stage init merge + unmerged PEFT LoRA adapter).

    When both `init_adapter_path` (e.g. Option B cold-start LoRA) and `adapter_path`
    (e.g. a Stage 4c/4d GRPO `final_adapter` trained on top of merged Option B) are supplied,
    this matches `scripts/train_grpo.py` bit-for-bit:
      1. Merge `init_adapter_path` into the base weights via `merge_and_unload()`, and
      2. Keep `adapter_path` UNMERGED as a `PeftModel` (`autocast_adapter_dtype=True`) so
         low-LR (`1e-5`) RLVR float32 LoRA deltas (`median |dW| ~ 4e-6`) are NEVER rounded
         to zero by bfloat16 weight merging (`ULP/2 ~ 6e-5`).
    Pass `merge_adapter=True` ONLY for explicit BF16 merge-safety diagnostics on high-LR SFT adapters.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    ensure_tokenizer_pad_eos(tokenizer)
    use_4bit = False
    if quantization == "4bit":
        use_4bit = True
    elif quantization == "auto" and torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        use_4bit = vram_gb < 20.0  # Use exact bfloat16 on L4/A100 (>=20GB); 4-bit on T4 (16GB).

    if init_adapter_path and use_4bit:
        raise ValueError(
            "Cannot accurately merge --init-adapter-path into 4-bit quantized weights; "
            "use --quantization none (bfloat16 on L4/A100)."
        )

    if use_4bit:
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=False,
        )
        precision_label = "nf4_4bit"
    else:
        dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else (torch.float16 if torch.cuda.is_available() else torch.float32)
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=False,
        )
        precision_label = str(dtype).replace("torch.", "")

    if init_adapter_path:
        init_ap = Path(init_adapter_path)
        if not init_ap.is_dir() or not (init_ap / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Invalid --init-adapter-path {init_adapter_path!r}: missing adapter_config.json"
            )
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(init_ap))
        model = model.merge_and_unload()
        precision_label = f"{precision_label}+init_merged"

    if adapter_path:
        ap = Path(adapter_path)
        if not ap.is_dir() or not (ap / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Invalid --adapter-path {adapter_path!r}: missing adapter_config.json"
            )
        from peft import PeftModel

        try:
            model = PeftModel.from_pretrained(
                model, str(ap), autocast_adapter_dtype=True
            )
        except TypeError:
            model = PeftModel.from_pretrained(model, str(ap))
        if merge_adapter and not use_4bit:
            # Explicit opt-in merge ONLY (e.g. testing SFT cold-start BF16 merge fidelity).
            # Never default-merge RLVR adapters: low-LR float32 deltas underflow in BF16.
            model = model.merge_and_unload()
            precision_label = f"{precision_label}+lora_merged"
        else:
            precision_label = f"{precision_label}+lora"

    model.eval()
    return model, tokenizer, precision_label


def ensure_tokenizer_pad_eos(tokenizer: Any) -> tuple[int | None, int | None]:
    """Ensure pad_token/pad_token_id is safely initialized (handling Qwen2.5 bos_token=None)."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    eos_tok = getattr(tokenizer, "eos_token", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None and eos_tok is not None:
        tokenizer.pad_token = eos_tok
        pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None and eos_id is not None:
        try:
            tokenizer.pad_token_id = eos_id
        except Exception:
            pass
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = eos_id
    return pad_id, eos_id


def prepare_bpb_probe_tokens(
    tokenizer: Any, probe: CanaryProbe
) -> dict[str, Any]:
    """Tokenize a BPB canary probe safely across Llama-3 and bos_token=None (Qwen2.5) tokenizers."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    ctx_ids = list(tokenizer.encode(probe.context, add_special_tokens=True))
    full_ids = list(tokenizer.encode(probe.context + probe.target, add_special_tokens=True))
    # Guard against tokenizers with add_eos_token=True appending EOS to both context and full sequence.
    if eos_id is not None and ctx_ids and int(ctx_ids[-1]) == int(eos_id):
        ctx_ids = ctx_ids[:-1]
    if eos_id is not None and full_ids and int(full_ids[-1]) == int(eos_id):
        full_ids = full_ids[:-1]
    if len(full_ids) < 2:
        raise ValueError(
            f"Probe {probe.probe_id!r} tokenized to < 2 tokens ({full_ids}); cannot compute causal BPB."
        )

    # Guard against BPE boundary merge altering the final context token.
    lcp = 0
    while lcp < len(ctx_ids) and lcp < len(full_ids) and ctx_ids[lcp] == full_ids[lcp]:
        lcp += 1
    target_start_idx = max(1, min(lcp, len(full_ids) - 1))
    scored_target_ids = full_ids[target_start_idx:]
    decoded_target = tokenizer.decode(scored_target_ids, skip_special_tokens=True)
    target_bytes_raw = len(probe.target.encode("utf-8"))
    target_bytes_scored = max(1, len(decoded_target.encode("utf-8")))
    return {
        "full_ids": full_ids,
        "target_start_idx": target_start_idx,
        "target_bytes_raw": target_bytes_raw,
        "target_bytes_scored": target_bytes_scored,
        "boundary_aligned": bool(lcp == len(ctx_ids)),
    }


def score_probe_with_model(
    model: Any, tokenizer: Any, probe: CanaryProbe
) -> dict[str, Any]:
    """Run a single forward pass on `probe.context + probe.target` and return exact BPB metrics."""
    import torch

    prep = prepare_bpb_probe_tokens(tokenizer, probe)
    full_ids = prep["full_ids"]
    target_start_idx = prep["target_start_idx"]
    target_bytes_raw = prep["target_bytes_raw"]
    target_bytes_scored = prep["target_bytes_scored"]

    device = next(model.parameters()).device
    input_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        outputs = model(input_ids=input_tensor)
        # Slice logits to [target_start_idx - 1 : seq_len] and shift index to 1 to save RAM.
        sliced_logits = outputs.logits[0, target_start_idx - 1 :, :].float().cpu().numpy()
        sliced_ids = full_ids[target_start_idx - 1 :]

    metrics = compute_bpb_from_logits(
        logits=sliced_logits,
        input_ids=sliced_ids,
        target_start_idx=1,
        target_byte_len=target_bytes_scored,
    )

    row = asdict(probe)
    row.update(metrics)
    row["boundary_aligned"] = prep["boundary_aligned"]
    row["target_bytes_raw"] = target_bytes_raw
    row["target_bytes_scored"] = target_bytes_scored
    return row


def get_canary_probes(probe_suite: str = "v1") -> tuple[CanaryProbe, ...]:
    """Return the requested BPB canary suite (`v1` legacy 19-probe or `v2` hardened 29-probe)."""
    if probe_suite == "v1":
        return CANARY_PROBES
    if probe_suite == "v2":
        return CANARY_PROBES_V2
    raise ValueError(f"Unsupported probe_suite {probe_suite!r}; expected one of {VALID_PROBE_SUITES}")


def run_bpb_audit_for_model(
    model_id: str,
    output_dir: Path,
    drive_dir: Path | None = None,
    quantization: str = "auto",
    allow_non_base: bool = False,
    adapter_path: str | None = None,
    init_adapter_path: str | None = None,
    merge_adapter: bool = False,
    output_alias: str | None = None,
    probe_suite: str = "v1",
) -> dict[str, Any]:
    """Execute full tokenizer scan + BPB canary suite for one model and persist artifacts."""
    validate_base_model_id(model_id, allow_non_base=allow_non_base)
    probes = get_canary_probes(probe_suite)
    model, tokenizer, precision = _load_hf_model_and_tokenizer(
        model_id,
        quantization=quantization,
        adapter_path=adapter_path,
        init_adapter_path=init_adapter_path,
        merge_adapter=merge_adapter,
    )

    try:
        tok_scan = scan_tokenizer_vocab(tokenizer)
        probe_rows = [score_probe_with_model(model, tokenizer, p) for p in probes]
        summary = summarize_bpb_results(probe_rows)
    finally:
        # Free GPU VRAM cleanly before optional second model inspection.
        del model
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    slug = model_slug(model_id, adapter_path=adapter_path, init_adapter_path=init_adapter_path)
    suite_suffix = "" if probe_suite == "v1" else f"_{probe_suite}"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"bpb_canary_{slug}{suite_suffix}.json"
    png_path = output_dir / f"bpb_canary_{slug}{suite_suffix}.png"

    title_label = f"{model_id} (+LoRA)" if (adapter_path or init_adapter_path) else model_id
    payload = {
        "model_id": model_id,
        "probe_suite": probe_suite,
        "init_adapter_path": str(init_adapter_path) if init_adapter_path else None,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "precision": precision,
        "bpb_formula": "NLL_nats / (ln(2) * |target|_bytes)",
        "summary": summary,
        "tokenizer_scan": tok_scan,
        "probes": probe_rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_bpb_cliff(probe_rows, summary, model_id=title_label, output_png=png_path)

    alias_paths: list[Path] = []
    if output_alias:
        clean_alias = Path(output_alias).stem
        alias_json = output_dir / f"{clean_alias}.json"
        alias_png = output_dir / f"{clean_alias}.png"
        if alias_json != json_path:
            shutil.copy2(json_path, alias_json)
            alias_paths.append(alias_json)
        if alias_png != png_path:
            shutil.copy2(png_path, alias_png)
            alias_paths.append(alias_png)

    if drive_dir is not None and drive_dir.parent.exists():
        drive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(json_path, drive_dir / json_path.name)
        shutil.copy2(png_path, drive_dir / png_path.name)
        for apath in alias_paths:
            shutil.copy2(apath, drive_dir / apath.name)

    print(f"\n[BPB CANARY] Model: {model_id} ({precision})")
    print(
        f"  Pre-1913 Mean BPB : {summary['pre_1913_mean_bpb']:.4f} +/- {summary['pre_1913_std_bpb']:.4f}"
    )
    print(
        f"  Post-1913 Mean BPB: {summary['post_1913_mean_bpb']:.4f} +/- {summary['post_1913_std_bpb']:.4f}"
    )
    print(f"  Temporal Cliff    : {summary['cliff_delta_bpb']:+.4f} BPB")
    print(
        f"  Tokenizer Fertility: pre={tok_scan['pre_1913_mean_tokens']:.2f} tok/term "
        f"vs post={tok_scan['post_1913_mean_tokens']:.2f} tok/term"
    )
    print(f"  Post-1913 Exact Vocab Hits: {tok_scan['post_1913_exact_vocab_hits']}")
    print(f"  Saved JSON: {json_path}")
    print(f"  Saved Plot: {png_path}")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 BPB Canary & Tokenizer Leakage Audit."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Primary HF base model ID.")
    parser.add_argument(
        "--also-v2",
        action="store_true",
        help=f"Also audit {V2_MODEL_ID} if accessible on Hugging Face.",
    )
    parser.add_argument(
        "--quantization",
        choices=("auto", "none", "4bit"),
        default="auto",
        help="auto uses bfloat16 on >=20GB GPUs (L4/A100) and 4bit on T4 (16GB).",
    )
    parser.add_argument("--output-dir", default="results/phase2", help="Local results directory.")
    parser.add_argument(
        "--drive-dir",
        default="/content/drive/MyDrive/discovery-1913-rlvr/phase2",
        help="Google Drive checkpoint directory (synced if Drive is mounted).",
    )
    parser.add_argument(
        "--init-adapter-path",
        default=None,
        help="Optional first-stage PEFT adapter (e.g. Option B) to merge into base weights before --adapter-path.",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Optional PEFT LoRA adapter directory to load onto the (optionally init-merged) base model.",
    )
    parser.add_argument(
        "--merge-adapter",
        action="store_true",
        help="Opt-in: call merge_and_unload() on --adapter-path in BF16 (ONLY for high-LR SFT merge-fidelity checks; NEVER use on low-LR RLVR adapters).",
    )
    parser.add_argument(
        "--probe-suite",
        choices=VALID_PROBE_SUITES,
        default="v1",
        help="Canary probe suite: v1 (19 legacy probes) or v2 (hardened 29 probes with balanced formulas & date-free cloze).",
    )
    parser.add_argument(
        "--output-alias",
        default=None,
        help="Optional short filename stem alias (e.g. bpb_canary_qwen25_7b) mirrored alongside canonical slug.",
    )
    parser.add_argument(
        "--allow-non-base",
        action="store_true",
        help="Override base-weight guard (only for explicitly approved non-base controls).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None

    run_bpb_audit_for_model(
        model_id=args.model_id,
        output_dir=out_dir,
        drive_dir=drive_dir,
        quantization=args.quantization,
        allow_non_base=args.allow_non_base,
        adapter_path=args.adapter_path,
        init_adapter_path=args.init_adapter_path,
        merge_adapter=args.merge_adapter,
        output_alias=args.output_alias,
        probe_suite=args.probe_suite,
    )

    if args.also_v2 and args.model_id != V2_MODEL_ID:
        try:
            run_bpb_audit_for_model(
                model_id=V2_MODEL_ID,
                output_dir=out_dir,
                drive_dir=drive_dir,
                quantization=args.quantization,
                allow_non_base=args.allow_non_base,
                probe_suite=args.probe_suite,
            )
        except Exception as exc:
            print(f"[WARN] Optional v2 audit ({V2_MODEL_ID}) skipped/failed: {exc}")


if __name__ == "__main__":
    main()
