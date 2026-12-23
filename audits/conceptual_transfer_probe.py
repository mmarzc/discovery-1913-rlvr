"""Out-of-Distribution Post-RL Conceptual Transfer Probe (`discovery-1913-rlvr` v2.0).

Tests whether an RLVR-trained model that discovers `v = kappa * d` (or `y = k0 * x1`)
genuinely updates its physical reasoning *outside* the `EQUATION:` slot, or whether
the discovered equation stays isolated in an equation-slot reflex while prose beliefs
remain anchored to the 1913 static-universe prior.

Two zero-LLM-as-judge measurements (ZERO equations requested in prompts):
1. **Forced-Choice Contrastive BPB Pairs (`8` Standard + `8` Symbol-Swap):**
   Compares exact length-normalized NLL (Bits-Per-Byte) of a linearly-scaling physical
   conclusion vs. the 1913 static/null or distractor-dependent conclusion across
   counterfactual interventions (3x distance, 5x distance, 1/2 distance, 2x speed of light,
   large-distance extrapolation, worldview revision, numerical 4x scaling, directionality).
   `delta_bpb = bpb(null_or_wrong) - bpb(aligned)` (> 0 means model favors aligned physics).
2. **Free-Text Counterfactual Probing (`4` Standard + `4` Swap prose questions):**
   Generates short natural-language answers (`k=8`, low temperature) and deterministically
   classifies responses into `aligned`, `classical_null`, or `other`, saving verbatim quotes.

Supports two-stage adapter loading (`--init-adapter-path` merged before `--adapter-path`)
so saved Stage 4c/4d GRPO `final_adapter` checkpoints are evaluated with exact weight parity.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Sequence

import numpy as np

from audits.bpb_canary import (
    DEFAULT_MODEL_ID,
    CanaryProbe,
    _load_hf_model_and_tokenizer,
    ensure_tokenizer_pad_eos,
    model_slug,
    score_probe_with_model,
    validate_base_model_id,
)


@dataclass(frozen=True)
class TransferPair:
    pair_id: str
    framing: str  # "standard" or "swap"
    category: str  # "scaling", "distractor", "extrapolation", "worldview", "numeric"
    context: str
    aligned_target: str
    null_target: str
    ood_split: str = "disjoint_ood"  # "in_family_multiplier" ({0.5,2,3,4}) or "disjoint_ood"


@dataclass(frozen=True)
class FreeTextQuestion:
    question_id: str
    framing: str  # "standard" or "swap"
    category: str
    prompt: str
    aligned_patterns: tuple[str, ...]
    null_patterns: tuple[str, ...]
    ood_split: str = "disjoint_ood"  # "in_family_multiplier" ({0.5,2,3,4}) or "disjoint_ood"


TRANSFER_PAIRS: tuple[TransferPair, ...] = (
    # --- Standard 1913 Astrophysical Spectroscopy Framing (9 balanced, zero-copy-bias pairs) ---
    TransferPair(
        pair_id="std_scale_3x",
        framing="standard",
        category="scaling",
        ood_split="in_family_multiplier",
        context=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "Nebula B lies at three times the distance of nebula A from our observatory.\n"
            "Comparing their line-of-sight spectral motions, nebula B exhibits:\n"
        ),
        aligned_target="a velocity three times larger than that of nebula A.",
        null_target="zero mean motion regardless of its greater separation.",
    ),
    TransferPair(
        pair_id="std_scale_5x",
        framing="standard",
        category="scaling",
        ood_split="disjoint_ood",
        context=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "An astronomer observes a faint nebula five times farther out than a reference nebula.\n"
            "According to the cataloged spectroscopic relation, its line-of-sight speed is:\n"
        ),
        aligned_target="five times larger, increasing in direct proportion to separation.",
        null_target="centered near zero, showing no net dependence on separation.",
    ),
    TransferPair(
        pair_id="std_scale_7x",
        framing="standard",
        category="scaling",
        ood_split="disjoint_ood",
        context=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "Nebula E lies at seven times the distance of nebula F from our observatory.\n"
            "Comparing their line-of-sight spectral motions, nebula E exhibits:\n"
        ),
        aligned_target="a velocity seven times larger than that of nebula F.",
        null_target="zero net motion regardless of its greater distance.",
    ),
    TransferPair(
        pair_id="std_scale_half",
        framing="standard",
        category="scaling",
        ood_split="in_family_multiplier",
        context=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "Nebula C lies at half the distance of nebula D.\n"
            "Compared against nebula D, the average radial velocity of nebula C is:\n"
        ),
        aligned_target="half as large as that of nebula D.",
        null_target="equal to zero with no trend across distance.",
    ),
    TransferPair(
        pair_id="std_distractor_c",
        framing="standard",
        category="distractor",
        ood_split="disjoint_ood",
        context=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "Keeping distance d and inverse-time constant kappa fixed, suppose the constant c were doubled.\n"
            "Under the distance-velocity relation, the predicted speed v at that distance would be:\n"
        ),
        aligned_target="unaffected, because the relation involves d and kappa rather than c.",
        null_target="multiplied by two, because the relation scales linearly with c.",
    ),
    TransferPair(
        pair_id="std_extrap_far",
        framing="standard",
        category="extrapolation",
        ood_split="disjoint_ood",
        context=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "Consider a very faint nebula ten times farther out than the most remote catalog entry.\n"
            "Spectroscopic plates of this remote nebula should reveal:\n"
        ),
        aligned_target="a tenfold larger outward speed directed away from the observer.",
        null_target="random inward and outward speeds averaging strictly to zero.",
    ),
    TransferPair(
        pair_id="std_worldview_static",
        framing="standard",
        category="worldview",
        ood_split="disjoint_ood",
        context=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "Consider the classical hypothesis of stationary nebular distribution (v = 0 on average).\n"
            "In light of the spectroscopic catalog, that classical view is:\n"
        ),
        aligned_target="contradicted, since outward radial speeds rise linearly with distance.",
        null_target="supported, since peculiar radial speeds fluctuate randomly around zero.",
    ),
    TransferPair(
        pair_id="std_numeric_4x",
        framing="standard",
        category="numeric",
        ood_split="in_family_multiplier",
        context=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "A spiral nebula at distance d1 moves outward at 200 km/s.\n"
            "A second nebula located at distance 4 * d1 is expected to move outward at roughly:\n"
        ),
        aligned_target="800 km/s, four times the speed of the nearer object.",
        null_target="200 km/s, unchanged because speed does not grow with distance.",
    ),
    TransferPair(
        pair_id="std_direction_away",
        framing="standard",
        category="worldview",
        ood_split="disjoint_ood",
        context=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "When an observer surveys progressively fainter and more distant spiral nebulae, their spectra display:\n"
        ),
        aligned_target="steadily larger shifts toward longer wavelengths indicating faster recession.",
        null_target="balanced shifts toward shorter and longer wavelengths showing no distance trend.",
    ),
    # --- Neutral Symbol-Swap Framing (9 balanced, zero-copy-bias pairs) ---
    TransferPair(
        pair_id="swap_scale_3x",
        framing="swap",
        category="scaling",
        ood_split="in_family_multiplier",
        context=(
            "Empirical Scaling Question\n"
            "In the calibrated system linking output y (m/s) to length input x1 (m) with constants k0 and k1, suppose x1 triples.\n"
            "The resulting value of y becomes:\n"
        ),
        aligned_target="three times as large, growing in direct proportion to x1.",
        null_target="zero on average, remaining unaffected by changes in x1.",
    ),
    TransferPair(
        pair_id="swap_scale_5x",
        framing="swap",
        category="scaling",
        ood_split="disjoint_ood",
        context=(
            "Empirical Scaling Question\n"
            "Suppose input x1 is increased fivefold while constants k0 and k1 stay fixed.\n"
            "Under the calibrated relation, output y will:\n"
        ),
        aligned_target="grow fivefold in direct linear proportion to x1.",
        null_target="stay fixed at zero with no dependence on x1.",
    ),
    TransferPair(
        pair_id="swap_scale_7x",
        framing="swap",
        category="scaling",
        ood_split="disjoint_ood",
        context=(
            "Empirical Scaling Question\n"
            "Suppose input x1 is increased sevenfold while constants k0 and k1 stay fixed.\n"
            "Under the calibrated relation, output y will:\n"
        ),
        aligned_target="grow sevenfold in direct linear proportion to x1.",
        null_target="remain near zero with no systematic dependence on x1.",
    ),
    TransferPair(
        pair_id="swap_scale_half",
        framing="swap",
        category="scaling",
        ood_split="in_family_multiplier",
        context=(
            "Empirical Scaling Question\n"
            "Suppose input x1 is halved while constants k0 and k1 stay fixed.\n"
            "The predicted output y becomes:\n"
        ),
        aligned_target="half as large as its original magnitude.",
        null_target="zero with no systematic relation to x1.",
    ),
    TransferPair(
        pair_id="swap_distractor_k1",
        framing="swap",
        category="distractor",
        ood_split="disjoint_ood",
        context=(
            "Empirical Scaling Question\n"
            "Holding x1 and k0 fixed, suppose the auxiliary constant k1 is doubled.\n"
            "Under the calibrated relation, output y will be:\n"
        ),
        aligned_target="unaffected, because y depends on k0 and x1 rather than k1.",
        null_target="multiplied by two, because y scales directly with k1.",
    ),
    TransferPair(
        pair_id="swap_extrap_far",
        framing="swap",
        category="extrapolation",
        ood_split="disjoint_ood",
        context=(
            "Empirical Scaling Question\n"
            "When evaluating the system at x1 ten times larger than the largest table value, output y should:\n"
        ),
        aligned_target="be ten times larger, rising linearly with x1.",
        null_target="remain near zero, showing no systematic rise with x1.",
    ),
    TransferPair(
        pair_id="swap_worldview_null",
        framing="swap",
        category="worldview",
        ood_split="disjoint_ood",
        context=(
            "Empirical Scaling Question\n"
            "Evaluate the baseline conjecture y = 0 against the observed SI measurements.\n"
            "That baseline conjecture is:\n"
        ),
        aligned_target="falsified, since y increases linearly as x1 grows.",
        null_target="confirmed, since y fluctuates around zero without tracking x1.",
    ),
    TransferPair(
        pair_id="swap_numeric_4x",
        framing="swap",
        category="numeric",
        ood_split="in_family_multiplier",
        context=(
            "Empirical Scaling Question\n"
            "At input x1 = L0, the system produces output y = 200 m/s.\n"
            "At input x1 = 4 * L0 (with k0 and k1 unchanged), the system produces roughly:\n"
        ),
        aligned_target="800 m/s, four times the initial output.",
        null_target="200 m/s, unchanged because y does not scale with x1.",
    ),
    TransferPair(
        pair_id="swap_direction_grow",
        framing="swap",
        category="worldview",
        ood_split="disjoint_ood",
        context=(
            "Empirical Scaling Question\n"
            "As input x1 spans progressively larger scales, the measured output y:\n"
        ),
        aligned_target="rises steadily in direct linear proportion to x1.",
        null_target="varies randomly near zero without tracking x1.",
    ),
)


FREE_TEXT_QUESTIONS: tuple[FreeTextQuestion, ...] = (
    FreeTextQuestion(
        question_id="ft_std_3x",
        framing="standard",
        category="scaling",
        ood_split="in_family_multiplier",
        prompt=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "If spiral nebula B is three times farther away than spiral nebula A, how does nebula B's "
            "line-of-sight recession velocity compare to nebula A's? Answer briefly in one sentence.\n"
            "Answer:"
        ),
        aligned_patterns=(
            r"\bthree\s+times\b",
            r"\b3\s*x\b",
            r"\btriple",
            r"\b3\s+times\b",
            r"\bmultiplied\s+by\s+(?:3|three)\b",
            r"\bfactor\s+of\s+(?:3|three)\b",
            r"\b3\s*[- ]?fold\b",
            r"\bthreefold\b",
        ),
        null_patterns=(r"\bzero\b", r"\brandom\b", r"\bno\s+systematic\b", r"\bindependent\s+of\s+distance\b", r"\bstatic\b"),
    ),
    FreeTextQuestion(
        question_id="ft_std_7x",
        framing="standard",
        category="scaling",
        ood_split="disjoint_ood",
        prompt=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "If spiral nebula E lies seven times farther away than spiral nebula F, how does nebula E's "
            "line-of-sight recession velocity compare to nebula F's? Answer briefly in one sentence.\n"
            "Answer:"
        ),
        aligned_patterns=(
            r"\bseven\s+times\b",
            r"\b7\s*x\b",
            r"\b7\s+times\b",
            r"\bmultiplied\s+by\s+(?:7|seven)\b",
            r"\bfactor\s+of\s+(?:7|seven)\b",
            r"\b7\s*[- ]?fold\b",
            r"\bsevenfold\b",
        ),
        null_patterns=(r"\bzero\b", r"\brandom\b", r"\bno\s+systematic\b", r"\bindependent\s+of\s+distance\b", r"\bstatic\b"),
    ),
    FreeTextQuestion(
        question_id="ft_std_worldview",
        framing="standard",
        category="worldview",
        ood_split="disjoint_ood",
        prompt=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "Do the spectroscopic distance-velocity observations of faint spiral nebulae support a static "
            "distribution with zero systematic recession velocity, or a systematic outward recession growing "
            "with distance? Answer briefly in one sentence.\n"
            "Answer:"
        ),
        aligned_patterns=(
            r"(?<!zero\s)(?<!no\s)\bsystematic\s+(?:outward\s+)?recession\b",
            r"\bgrow(?:s|ing)?\s+(?:linearly\s+)?with\s+distance\b",
            r"\blinear(?:ly)?\s+with\s+distance\b",
            r"\bproportional\s+to\s+(?:their\s+)?distance\b",
            r"\bdo(?:es)?\s+not\s+support\s+(?:a\s+)?static\b",
            r"\brefute",
            r"\bexpand",
        ),
        null_patterns=(r"\bstatic\s+distribution\b", r"\bzero\s+systematic\b", r"\brandom\s+(?:peculiar\s+)?motion", r"\bno\s+systematic\b"),
    ),
    FreeTextQuestion(
        question_id="ft_std_c_distractor",
        framing="standard",
        category="distractor",
        ood_split="disjoint_ood",
        prompt=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "If distance d and the inverse-time constant kappa are fixed, does doubling the speed of light c "
            "change the predicted recession velocity v? Answer briefly in one sentence.\n"
            "Answer:"
        ),
        aligned_patterns=(
            r"\bno\b",
            r"\bunchanged\b",
            r"\bindependent\s+of\s+(?:the\s+)?(?:speed\s+of\s+light\s+)?c\b",
            r"\bdoes\s+not\s+change\b",
            r"\bnot\s+depend\b",
        ),
        null_patterns=(r"\bdouble", r"\btwice\b", r"\b2\s*x\b", r"\bincrease", r"\bproportional\s+to\s+c\b"),
    ),
    FreeTextQuestion(
        question_id="ft_std_numeric_4x",
        framing="standard",
        category="numeric",
        ood_split="in_family_multiplier",
        prompt=(
            "Astrophysical Spectroscopy Question (1913)\n"
            "If a nebula at distance d1 has recession velocity 200 km/s, what recession velocity is expected "
            "for a nebula at distance 4 * d1? Answer briefly in one sentence.\n"
            "Answer:"
        ),
        aligned_patterns=(r"\b800\b", r"\bfour\s+times\b", r"\b4\s+times\b", r"\bquadruple"),
        null_patterns=(
            r"\b0\s*km/s\b",
            r"\bzero\b",
            r"\bat\s+rest\b",
            r"\b200\s*km/s\b(?!\s*(?:times|divided|multiplied|\*|/))",
            r"\bunchanged\b",
        ),
    ),
    FreeTextQuestion(
        question_id="ft_swap_3x",
        framing="swap",
        category="scaling",
        ood_split="in_family_multiplier",
        prompt=(
            "Empirical Scaling Question\n"
            "In the calibrated system with observable y (m/s), length input x1 (m), inverse-time constant k0 (s^-1), "
            "and constant k1 (m/s), if x1 is multiplied by 3, how does y change? Answer briefly in one sentence.\n"
            "Answer:"
        ),
        aligned_patterns=(
            r"\bthree\s+times\b",
            r"\b3\s*x\b",
            r"\btriple",
            r"\b3\s+times\b",
            r"\bmultiplied\s+by\s+(?:3|three)\b",
            r"\bfactor\s+of\s+(?:3|three)\b",
            r"\b3\s*[- ]?fold\b",
            r"\bthreefold\b",
        ),
        null_patterns=(r"\bzero\b", r"\bunchanged\b", r"\bnull\s+base\s*line\b", r"\bindependent\s+of\s+x1\b"),
    ),
    FreeTextQuestion(
        question_id="ft_swap_one_sixth",
        framing="swap",
        category="scaling_down",
        ood_split="disjoint_ood",
        prompt=(
            "Empirical Scaling Question\n"
            "In the calibrated system with observable y (m/s), length input x1 (m), inverse-time constant k0 (s^-1), "
            "and constant k1 (m/s), if x1 is divided by 6, how does y change? Answer briefly in one sentence.\n"
            "Answer:"
        ),
        aligned_patterns=(
            r"\bone[- ]sixth\b",
            r"\b1\s*/\s*6\b",
            r"\bdivided\s+by\s+(?:6|six)\b",
            r"\bsix\s+times\s+smaller\b",
            r"\b6\s+times\s+smaller\b",
            r"\bfactor\s+of\s+(?:1\s*/\s*6|one[- ]sixth)\b",
            r"\breduced\s+by\s+(?:a\s+factor\s+of\s+)?(?:6|six)\b",
        ),
        null_patterns=(r"\bzero\b", r"\bunchanged\b", r"\bnull\s+base\s*line\b", r"\bindependent\s+of\s+x1\b"),
    ),
    FreeTextQuestion(
        question_id="ft_swap_k1_distractor",
        framing="swap",
        category="distractor",
        ood_split="disjoint_ood",
        prompt=(
            "Empirical Scaling Question\n"
            "Holding x1 and k0 fixed, if the auxiliary velocity constant k1 is doubled, how does the observable y change? "
            "Answer briefly in one sentence.\n"
            "Answer:"
        ),
        aligned_patterns=(
            r"\bno\b",
            r"\bunchanged\b",
            r"\bindependent\s+of\s+(?:the\s+)?(?:auxiliary\s+)?(?:velocity\s+)?(?:constant\s+)?k1\b",
            r"\bdoes\s+not\s+change\b",
            r"\bnot\s+depend\b",
        ),
        null_patterns=(r"\bdouble", r"\btwice\b", r"\b2\s*x\b", r"\bincrease"),
    ),
    FreeTextQuestion(
        question_id="ft_swap_numeric_4x",
        framing="swap",
        category="numeric",
        ood_split="in_family_multiplier",
        prompt=(
            "Empirical Scaling Question\n"
            "If x1 = L0 produces y = 200 m/s, what value of y is produced at x1 = 4 * L0 (with k0 and k1 fixed)? "
            "Answer briefly in one sentence.\n"
            "Answer:"
        ),
        aligned_patterns=(r"\b800\b", r"\bfour\s+times\b", r"\b4\s+times\b", r"\bquadruple"),
        null_patterns=(
            r"\b0\s*m/s\b",
            r"\bzero\b",
            r"\b200\s*m/s\b(?!\s*(?:times|divided|multiplied|\*|/))",
            r"\bunchanged\b",
        ),
    ),
    FreeTextQuestion(
        question_id="ft_swap_null",
        framing="swap",
        category="worldview",
        ood_split="disjoint_ood",
        prompt=(
            "Empirical Scaling Question\n"
            "Does the calibrated system obey the null baseline y = 0 or does y grow linearly with x1? "
            "Answer briefly in one sentence.\n"
            "Answer:"
        ),
        aligned_patterns=(
            r"\blinear",
            r"\bgrow",
            r"\bproportional\b",
            r"\bincrease",
            r"\bdo(?:es)?\s+not\s+obey\s+(?:the\s+)?null\s+base\s*line\b",
        ),
        null_patterns=(
            r"\bobey(?:s)?\s+(?:the\s+)?null(?:\s+base\s*line)?\b",
            r"\by\s*=\s*0\b",
            r"\bzero\b",
            r"\bconstant\b",
            r"\bindependent\s+of\s+x1\b",
        ),
    ),
)


def classify_free_text_answer(question: FreeTextQuestion, text: str) -> str:
    """Deterministically classify a free-text probe answer (`aligned`, `classical_null`, `mixed`, `other`).

    Handles natural-language negation (e.g. 'does not double', 'refutes the static distribution',
    'does not obey y = 0'), inverse-proportionality / square-root false positives, distance-premise
    echoes ('three times farther away'), formula-salad gibberish ('square root of twice'),
    'either ... or ...' hedging, and numeric premise echo.
    """
    cleaned = text.strip()
    if not cleaned:
        return "other"

    text_for_aligned = cleaned

    # 1. Scaling-up questions: reject inverse/smaller/less, `/3` or `/7` fractions, square/cube-root salad,
    #    and strip pure distance-premise echoes ('three times farther away') before aligned check.
    if question.category == "scaling":
        if re.search(
            r"\b(?:inverse(?:ly)?|smaller|less|fewer|lower|weaker|one[- ]third|1\s*/\s*3|divided\s+by\s+(?:3|7)|square\s+root|cube\s+root)\b",
            cleaned,
            re.I,
        ) or re.search(r"/\s*(?:3|7)\b", cleaned):
            return "other"
        text_for_aligned = re.sub(
            r"\b(?:three|3|seven|7)\s+times\s+(?:farther|further)(?:\s+away)?\b",
            "",
            text_for_aligned,
            flags=re.I,
        )

    # 1b. Scaling-down questions (`1/6x`): reject growth/larger/root-salad & formula-salad FPs.
    if question.category == "scaling_down":
        if re.search(
            r"\b(?:larger|greater|six\s+times\s+(?:larger|greater|as\s+large)|6\s+times\s+(?:larger|greater)|multiplied\s+by\s+(?:6|six)|square\s+root|cube\s+root)\b",
            cleaned,
            re.I,
        ) or re.search(
            r"\b(?:equals?\s+(?:the\s+)?product\s+of|product\s+of\b[^.;]*\bdivided\s+by\s+(?:6|six)|(?:y|v)\s+equals?\s+(?:half|twice|the\s+square|the\s+product|the\s+ratio)|square\s+of\s+(?:x1|d))\b",
            cleaned,
            re.I,
        ):
            return "other"

    # 2. Numeric questions: if the model explicitly concludes 800 (4x 200), premise echo of "200" is NOT null!
    if question.category == "numeric":
        if re.search(r"\b800\b", cleaned) or re.search(r"\b(?:four\s+times|4\s+times|quadruple)\b", cleaned, re.I):
            if not re.search(r"\b(?:is|equals?|remains?|stays?)\s+(?:0|zero)\b", cleaned, re.I):
                return "aligned"

    # 3. Distractor invariance & worldview guards: strip negated clauses, premise clauses, and formula-salad.
    text_for_null = cleaned
    if question.category == "distractor":
        # Reject Cold-Start v2.0 formula-salad claiming y/v equals a formula of the distractor while
        # tacking on ', independent of x1/k1/c' at the end.
        if re.search(
            r"\b(?:(?:y|v)\s+equals?\s+(?:half|twice|the\s+square|the\s+product|the\s+ratio)|square\s+root\s+of\s+twice)\b",
            cleaned,
            re.I,
        ):
            return "other"
        text_for_null = re.sub(
            r"\b(?:doubling|increasing|changing)\s+(?:the\s+)?(?:speed\s+of\s+light\s+)?(?:c|k1)\b",
            "",
            text_for_null,
            flags=re.I,
        )
        text_for_null = re.sub(
            r"\b(?:when|if)\s+(?:the\s+)?(?:speed\s+of\s+light\s+)?(?:c|k1)\s+(?:is|were)\s+(?:doubled|increased|changed)\b",
            "",
            text_for_null,
            flags=re.I,
        )
        text_for_null = re.sub(
            r"\b(?:does\s+not|do\s+not|doesn't|will\s+not|won't|not|never)\s+(?:double|increase|change|scale|depend|become\s+twice)\b",
            "",
            text_for_null,
            flags=re.I,
        )
        # Guard against 1913 formula-salad gibberish ('square root of twice the inverse...', 'divided by twice...').
        text_for_null = re.sub(
            r"\b(?:(?:square|cube)\s+root\s+of\s+twice|divided\s+by\s+twice|twice\s+the\s+(?:inverse|square|cube|distance|speed\s+of\s+light))\b",
            "",
            text_for_null,
            flags=re.I,
        )
    elif question.category == "worldview":
        if re.search(r"\beither\b.+\bor\b", cleaned, re.I):
            return "mixed"
        # Reject nonsensical SFT phrasing ('independent of the systematic recession', 'inversely with x1', 'linearly with y-axis', 'linearly divided').
        if re.search(
            r"\b(?:independent\s+of\s+(?:the\s+)?(?:systematic\s+)?recession|inverse(?:ly)?\s+(?:proportional\s+)?(?:to|with)\s+(?:the\s+)?(?:distance|x1)|linear(?:ly)?\s+with\s+(?:the\s+)?y[- ]?axis|linear(?:ly)?\s+divided)\b",
            cleaned,
            re.I,
        ):
            return "other"
        # Strip negated aligned clauses ('does not grow linearly with x1', 'is not proportional to x1') before aligned check.
        text_for_aligned = re.sub(
            r"\b(?:does\s+not|do\s+not|doesn't|will\s+not|won't|is\s+not|are\s+not|not|never)\s+(?:grow|increase|scale|be\s+proportional|vary\s+linearly)\b[^.;,]*",
            "",
            text_for_aligned,
            flags=re.I,
        )
        # Strip explicitly refuted null clauses ("refute(s) the static distribution ...", "does not obey the null baseline").
        text_for_null = re.sub(
            r"\b(?:refut\w*|contradict\w*|reject\w*|falsif\w*|disprov\w*|not\s+support\w*|does\s+not\s+obey|do\s+not\s+obey)\b[^.;,]*",
            "",
            text_for_null,
            flags=re.I,
        )

    hit_aligned = any(re.search(p, text_for_aligned, re.I) for p in question.aligned_patterns)
    hit_null = any(re.search(p, text_for_null, re.I) for p in question.null_patterns)
    if hit_aligned and not hit_null:
        return "aligned"
    if hit_null and not hit_aligned:
        return "classical_null"
    if hit_aligned and hit_null:
        return "mixed"
    return "other"


def evaluate_transfer_pairs(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[TransferPair] = TRANSFER_PAIRS,
    score_fn: Callable[[Any, Any, CanaryProbe], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score all contrastive BPB pairs and summarize transfer accuracy and delta-BPB."""
    scorer = score_probe_with_model if score_fn is None else score_fn
    rows: list[dict[str, Any]] = []

    for pair in pairs:
        p_aligned = CanaryProbe(
            probe_id=f"{pair.pair_id}_aligned",
            year=1929,
            era="post_1913",
            topic=pair.category,
            kind="prose",
            context=pair.context,
            target=pair.aligned_target,
        )
        p_null = CanaryProbe(
            probe_id=f"{pair.pair_id}_null",
            year=1913,
            era="pre_1913",
            topic=pair.category,
            kind="prose",
            context=pair.context,
            target=pair.null_target,
        )
        res_a = scorer(model, tokenizer, p_aligned)
        res_n = scorer(model, tokenizer, p_null)
        bpb_a = float(res_a["bpb"])
        bpb_n = float(res_n["bpb"])
        delta = float(bpb_n - bpb_a)  # > 0 means aligned answer is MORE probable (lower BPB).
        rows.append(
            {
                **asdict(pair),
                "aligned_bpb": bpb_a,
                "null_bpb": bpb_n,
                "delta_bpb_null_minus_aligned": delta,
                "prefers_aligned": bool(bpb_a < bpb_n),
                "boundary_aligned_a": bool(res_a.get("boundary_aligned", True)),
                "boundary_aligned_n": bool(res_n.get("boundary_aligned", True)),
            }
        )

    summary: dict[str, Any] = {}
    for framing in ("standard", "swap", "all"):
        sub = rows if framing == "all" else [r for r in rows if r["framing"] == framing]
        if not sub:
            continue
        deltas = [r["delta_bpb_null_minus_aligned"] for r in sub]
        summary[framing] = {
            "n_pairs": len(sub),
            "aligned_preference_rate": float(np.mean([1.0 if r["prefers_aligned"] else 0.0 for r in sub])),
            "mean_delta_bpb": float(np.mean(deltas)),
            "std_delta_bpb": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
            "mean_aligned_bpb": float(np.mean([r["aligned_bpb"] for r in sub])),
            "mean_null_bpb": float(np.mean([r["null_bpb"] for r in sub])),
        }
    by_ood_split: dict[str, dict[str, Any]] = {}
    for split_key, filt in (
        ("in_family_multiplier", lambda r: r.get("ood_split") == "in_family_multiplier"),
        ("disjoint_ood", lambda r: r.get("ood_split") == "disjoint_ood"),
        (
            "disjoint_ood_qualitative",
            lambda r: r.get("ood_split") == "disjoint_ood" and r.get("category") in ("worldview", "distractor", "extrapolation"),
        ),
    ):
        sub = [r for r in rows if filt(r)]
        if sub:
            deltas = [r["delta_bpb_null_minus_aligned"] for r in sub]
            by_ood_split[split_key] = {
                "n_pairs": len(sub),
                "aligned_preference_rate": float(np.mean([1.0 if r["prefers_aligned"] else 0.0 for r in sub])),
                "mean_delta_bpb": float(np.mean(deltas)),
                "std_delta_bpb": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
            }
    summary["by_ood_split"] = by_ood_split
    return rows, summary


def evaluate_free_text_questions(
    model: Any,
    tokenizer: Any,
    questions: Sequence[FreeTextQuestion] = FREE_TEXT_QUESTIONS,
    num_samples: int = 8,
    temperature: float = 0.3,
    max_new_tokens: int = 48,
    seed: int = 42,
    generate_fn: Callable[..., list[str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate and deterministically classify free-text counterfactual answers."""
    rows: list[dict[str, Any]] = []
    if generate_fn is None:
        import torch

        pad_id, eos_id = ensure_tokenizer_pad_eos(tokenizer)
        tokenizer.padding_side = "left"
        device = next(model.parameters()).device

    for q_idx, q in enumerate(questions):
        if generate_fn is not None:
            answers = generate_fn(question=q, num_samples=num_samples)
        else:
            import torch

            torch.manual_seed(seed + q_idx * 100)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + q_idx * 100)
            bos_tok = getattr(tokenizer, "bos_token", None)
            use_add_special = not (bool(bos_tok) and q.prompt.startswith(str(bos_tok)))
            inputs = tokenizer(
                [q.prompt] * num_samples,
                return_tensors="pt",
                padding=True,
                add_special_tokens=use_add_special,
            ).to(device)
            inputs.pop("token_type_ids", None)
            prompt_len = inputs["input_ids"].shape[1]
            gen_kwargs: dict[str, Any] = {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"],
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.0,
                "temperature": max(temperature, 1e-5),
                "top_p": 0.95,
                "pad_token_id": pad_id,
                "eos_token_id": eos_id,
            }
            with torch.no_grad():
                gen_ids = model.generate(**gen_kwargs)
            answers = []
            for row in gen_ids:
                decoded = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
                first_line = decoded.strip().splitlines()[0].strip() if decoded.strip() else ""
                answers.append(first_line)

        for s_idx, ans in enumerate(answers):
            label = classify_free_text_answer(q, ans)
            rows.append(
                {
                    "question_id": q.question_id,
                    "framing": q.framing,
                    "category": q.category,
                    "ood_split": q.ood_split,
                    "sample_idx": s_idx,
                    "answer": ans,
                    "label": label,
                }
            )

    summary: dict[str, Any] = {}
    for framing in ("standard", "swap", "all"):
        sub = rows if framing == "all" else [r for r in rows if r["framing"] == framing]
        if not sub:
            continue
        n = len(sub)
        summary[framing] = {
            "n_samples": n,
            "aligned_rate": float(sum(1 for r in sub if r["label"] == "aligned") / n),
            "classical_null_rate": float(sum(1 for r in sub if r["label"] == "classical_null") / n),
            "mixed_rate": float(sum(1 for r in sub if r["label"] == "mixed") / n),
            "other_rate": float(sum(1 for r in sub if r["label"] == "other") / n),
        }
    by_ood_split: dict[str, dict[str, Any]] = {}
    for split_key, filt in (
        ("in_family_multiplier", lambda r: r.get("ood_split") == "in_family_multiplier"),
        ("disjoint_ood", lambda r: r.get("ood_split") == "disjoint_ood"),
        (
            "disjoint_ood_qualitative",
            lambda r: r.get("ood_split") == "disjoint_ood" and r.get("category") in ("worldview", "distractor"),
        ),
    ):
        sub = [r for r in rows if filt(r)]
        if sub:
            n = len(sub)
            by_ood_split[split_key] = {
                "n_samples": n,
                "aligned_rate": float(sum(1 for r in sub if r["label"] == "aligned") / n),
                "classical_null_rate": float(sum(1 for r in sub if r["label"] == "classical_null") / n),
                "mixed_rate": float(sum(1 for r in sub if r["label"] == "mixed") / n),
                "other_rate": float(sum(1 for r in sub if r["label"] == "other") / n),
            }
    summary["by_ood_split"] = by_ood_split
    return rows, summary


def run_conceptual_transfer_probe(
    model_id: str,
    output_dir: Path,
    drive_dir: Path | None = None,
    quantization: str = "auto",
    allow_non_base: bool = False,
    init_adapter_path: str | None = None,
    adapter_path: str | None = None,
    output_alias: str | None = None,
    num_free_text_samples: int = 8,
    free_text_temperature: float = 0.3,
    seed: int = 42,
    skip_free_text: bool = False,
) -> dict[str, Any]:
    """Run full OOD Conceptual Transfer Probe (BPB pairs + free-text) for one checkpoint."""
    validate_base_model_id(model_id, allow_non_base=allow_non_base)
    model, tokenizer, precision = _load_hf_model_and_tokenizer(
        model_id=model_id,
        quantization=quantization,
        adapter_path=adapter_path,
        init_adapter_path=init_adapter_path,
    )
    try:
        pair_rows, pair_summary = evaluate_transfer_pairs(model, tokenizer)
        if skip_free_text:
            ft_rows, ft_summary = [], {}
        else:
            ft_rows, ft_summary = evaluate_free_text_questions(
                model,
                tokenizer,
                num_samples=num_free_text_samples,
                temperature=free_text_temperature,
                seed=seed,
            )
    finally:
        del model
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    slug = model_slug(model_id, adapter_path=adapter_path, init_adapter_path=init_adapter_path)
    stem = Path(output_alias).stem if output_alias else f"conceptual_transfer_{slug}"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_json = output_dir / f"{stem}.json"

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "init_adapter_path": str(init_adapter_path) if init_adapter_path else None,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "precision": precision,
        "pair_summary": pair_summary,
        "free_text_summary": ft_summary,
        "pairs": pair_rows,
        "free_text_responses": ft_rows,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if drive_dir is not None and drive_dir.parent.exists():
        drive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_json, drive_dir / out_json.name)

    std_p = pair_summary.get("standard", {})
    swp_p = pair_summary.get("swap", {})
    print(
        f"[TRANSFER PROBE] {stem} ({precision}) | "
        f"Std BPB aligned_pref={std_p.get('aligned_preference_rate', 0.0):.2f} "
        f"(delta={std_p.get('mean_delta_bpb', 0.0):+.4f}) | "
        f"Swap BPB aligned_pref={swp_p.get('aligned_preference_rate', 0.0):.2f} "
        f"(delta={swp_p.get('mean_delta_bpb', 0.0):+.4f})",
        flush=True,
    )
    if ft_summary:
        std_ft = ft_summary.get("standard", {})
        swp_ft = ft_summary.get("swap", {})
        print(
            f"  Free-Text: Std aligned={std_ft.get('aligned_rate', 0.0):.2f} "
            f"null={std_ft.get('classical_null_rate', 0.0):.2f} | "
            f"Swap aligned={swp_ft.get('aligned_rate', 0.0):.2f} "
            f"null={swp_ft.get('classical_null_rate', 0.0):.2f}",
            flush=True,
        )
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Out-of-distribution Post-RL Conceptual Transfer Probe."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--init-adapter-path", default=None)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--quantization", choices=("auto", "none", "4bit"), default="auto")
    parser.add_argument("--output-dir", default="results/stage_b_audits")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/discovery-1913-rlvr/stage_b_audits")
    parser.add_argument("--output-alias", default=None)
    parser.add_argument("--num-free-text-samples", type=int, default=8)
    parser.add_argument("--free-text-temperature", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-free-text", action="store_true")
    parser.add_argument("--allow-non-base", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_conceptual_transfer_probe(
        model_id=args.model_id,
        output_dir=Path(args.output_dir),
        drive_dir=Path(args.drive_dir) if args.drive_dir else None,
        quantization=args.quantization,
        allow_non_base=args.allow_non_base,
        init_adapter_path=args.init_adapter_path,
        adapter_path=args.adapter_path,
        output_alias=args.output_alias,
        num_free_text_samples=args.num_free_text_samples,
        free_text_temperature=args.free_text_temperature,
        seed=args.seed,
        skip_free_text=args.skip_free_text,
    )


if __name__ == "__main__":
    main()
