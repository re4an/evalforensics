"""Auditing LLM-as-judge systems against human labels and for known biases.

Position, verbosity and self-preference biases in LLM judges are documented
in Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot
Arena". Agreement coefficients follow Cohen (1960), Fleiss (1971) and
Krippendorff's alpha.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Hashable, Optional, Sequence

from .stats import Interval, pearson_correlation, wilson_interval


def cohens_kappa(rater_a: Sequence[Hashable], rater_b: Sequence[Hashable]) -> float:
    """Cohen's (1960) kappa: chance-corrected agreement between two raters.

    kappa = (p_o - p_e) / (1 - p_e), where p_o is observed agreement and
    p_e is agreement expected from the raters' marginal label frequencies.
    """
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("raters must have equal, non-zero length")
    n = len(rater_a)
    p_o = sum(1 for x, y in zip(rater_a, rater_b) if x == y) / n
    counts_a, counts_b = Counter(rater_a), Counter(rater_b)
    labels = set(counts_a) | set(counts_b)
    p_e = sum((counts_a[l] / n) * (counts_b[l] / n) for l in labels)
    if p_e == 1.0:
        return 1.0
    return (p_o - p_e) / (1.0 - p_e)


def fleiss_kappa(ratings: Sequence[Sequence[Hashable]]) -> float:
    """Fleiss' (1971) kappa for a fixed number of raters per item.

    ``ratings[i]`` is the list of labels assigned to item ``i``; every item
    must have the same number of raters.
    """
    if not ratings:
        raise ValueError("ratings must be non-empty")
    n_raters = len(ratings[0])
    if n_raters < 2:
        raise ValueError("each item needs at least two raters")
    if any(len(r) != n_raters for r in ratings):
        raise ValueError("Fleiss' kappa requires a fixed number of raters per item")
    labels = sorted({lab for r in ratings for lab in r}, key=str)
    n_items = len(ratings)
    # p_j: overall proportion of assignments to category j
    totals = Counter(lab for r in ratings for lab in r)
    p = {lab: totals[lab] / (n_items * n_raters) for lab in labels}
    p_e = sum(v * v for v in p.values())
    # P_i: agreement within item i
    p_bar = 0.0
    for r in ratings:
        counts = Counter(r)
        p_bar += (sum(c * c for c in counts.values()) - n_raters) / (n_raters * (n_raters - 1))
    p_bar /= n_items
    if p_e == 1.0:
        return 1.0
    return (p_bar - p_e) / (1.0 - p_e)


def krippendorff_alpha_nominal(units: Sequence[Sequence[Optional[Hashable]]]) -> float:
    """Krippendorff's alpha for nominal data, tolerating missing values.

    ``units[i]`` holds the values assigned to unit ``i``; ``None`` marks a
    missing judgement. alpha = 1 - D_o / D_e from the coincidence matrix.
    """
    coincidence: Counter = Counter()
    totals: Counter = Counter()
    for unit in units:
        values = [v for v in unit if v is not None]
        m = len(values)
        if m < 2:
            continue
        counts = Counter(values)
        for c, nc in counts.items():
            totals[c] += nc
            for k, nk in counts.items():
                pairs = nc * (nk - 1) if c == k else nc * nk
                coincidence[(c, k)] += pairs / (m - 1)
    total = sum(totals.values())
    if total < 2:
        raise ValueError("not enough pairable values to compute alpha")
    d_o = sum(v for (c, k), v in coincidence.items() if c != k)
    d_e = 0.0
    for c in totals:
        for k in totals:
            if c != k:
                d_e += totals[c] * totals[k] / (total - 1)
    if d_e == 0:
        return 1.0
    return 1.0 - d_o / d_e


@dataclass
class JudgeAudit:
    n: int
    agreement: float
    agreement_ci: Interval
    kappa: float
    sensitivity: Optional[float]  # P(judge=pos | human=pos), binary labels
    specificity: Optional[float]  # P(judge=neg | human=neg)
    positive_label: Optional[Hashable]
    confusion: dict[str, int] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)


def audit_judge_vs_human(
    human: Sequence[Hashable], judge: Sequence[Hashable],
    positive_label: Optional[Hashable] = None,
) -> JudgeAudit:
    """Agreement, kappa and (for binary labels) sensitivity/specificity."""
    if len(human) != len(judge) or not human:
        raise ValueError("human and judge labels must have equal, non-zero length")
    n = len(human)
    agree = sum(1 for h, j in zip(human, judge) if h == j)
    labels = sorted(set(human) | set(judge), key=str)
    confusion = {
        f"human={h} judge={j}": sum(1 for x, y in zip(human, judge) if x == h and y == j)
        for h in labels for j in labels
    }
    sensitivity = specificity = None
    pos = positive_label
    if len(labels) == 2:
        if pos is None:
            # Convention: the label that sorts last (e.g. 1 over 0, "yes" over "no"
            # is not guaranteed; callers should pass positive_label explicitly).
            pos = labels[-1]
        neg = labels[0] if labels[1] == pos else labels[1]
        tp = sum(1 for h, j in zip(human, judge) if h == pos and j == pos)
        fn = sum(1 for h, j in zip(human, judge) if h == pos and j != pos)
        tn = sum(1 for h, j in zip(human, judge) if h == neg and j == neg)
        fp = sum(1 for h, j in zip(human, judge) if h == neg and j != neg)
        sensitivity = tp / (tp + fn) if tp + fn else None
        specificity = tn / (tn + fp) if tn + fp else None
    kappa = cohens_kappa(human, judge)
    findings: list[str] = []
    if kappa < 0.4:
        findings.append(
            f"Cohen's kappa is {kappa:.2f} (< 0.40): agreement with humans is "
            "weak once chance agreement is removed. Raw agreement overstates quality."
        )
    elif kappa < 0.6:
        findings.append(f"Cohen's kappa is {kappa:.2f}: only moderate chance-corrected agreement.")
    if sensitivity is not None and specificity is not None:
        if abs(sensitivity - specificity) > 0.15:
            findings.append(
                f"Asymmetric errors: sensitivity {sensitivity:.2f} vs specificity "
                f"{specificity:.2f}. The judge is biased toward one class; "
                "raw win-rates from it will be distorted."
            )
    return JudgeAudit(
        n=n, agreement=agree / n, agreement_ci=wilson_interval(agree, n),
        kappa=kappa, sensitivity=sensitivity, specificity=specificity,
        positive_label=pos, confusion=confusion, findings=findings,
    )


def rogan_gladen_correction(
    apparent_prevalence: float, sensitivity: float, specificity: float,
) -> float:
    """Rogan & Gladen (1978) correction of prevalence for an imperfect judge.

    true = (apparent + specificity - 1) / (sensitivity + specificity - 1).
    Undefined when sensitivity + specificity <= 1 (judge no better than chance).
    """
    denom = sensitivity + specificity - 1.0
    if denom <= 0:
        raise ValueError("sensitivity + specificity must exceed 1 for correction")
    return (apparent_prevalence + specificity - 1.0) / denom


@dataclass
class PositionBias:
    n_pairs: int
    flip_rate: float  # verdict changed when presentation order swapped
    first_position_win_rate: float
    first_position_ci: Interval
    findings: list[str] = field(default_factory=list)


def position_bias(
    verdicts_original: Sequence[Hashable], verdicts_swapped: Sequence[Hashable],
    first_label: Hashable = "A",
) -> PositionBias:
    """Position bias from A/B order-swap experiments.

    ``verdicts_original[i]`` is the judge's pick (e.g. "A"/"B") in the
    original order; ``verdicts_swapped[i]`` is the pick after swapping the
    two responses, expressed in the *swapped* presentation's labels. A
    consistent judge picks the opposite label after the swap; picking the
    same label means the verdict flipped with position.
    """
    if len(verdicts_original) != len(verdicts_swapped) or not verdicts_original:
        raise ValueError("verdict lists must have equal, non-zero length")
    n = len(verdicts_original)
    flips = sum(1 for o, s in zip(verdicts_original, verdicts_swapped) if o == s)
    first_wins = sum(1 for o in verdicts_original if o == first_label) + sum(
        1 for s in verdicts_swapped if s == first_label
    )
    ci = wilson_interval(first_wins, 2 * n)
    findings: list[str] = []
    if flips / n > 0.1:
        findings.append(
            f"Verdict flipped on {flips / n:.0%} of order swaps: the judge is "
            "materially position-sensitive. Report swap-averaged results."
        )
    if not ci.includes_zero and abs(ci.point - 0.5) > 0.05 and (ci.low > 0.5 or ci.high < 0.5):
        findings.append(
            f"First-presented response wins {ci.point:.0%} of the time "
            f"(95% CI {ci.low:.0%}-{ci.high:.0%}), inconsistent with 50%."
        )
    return PositionBias(n, flips / n, ci.point, ci, findings)


@dataclass
class VerbosityBias:
    n: int
    correlation: float  # length difference vs judge picking the longer/first
    longer_wins_rate: float
    findings: list[str] = field(default_factory=list)


def verbosity_bias(
    length_a: Sequence[float], length_b: Sequence[float],
    judge_picked_a: Sequence[bool],
) -> VerbosityBias:
    """Verbosity bias: does the judge reward length rather than quality?

    Correlates (len_a - len_b) with the judge picking A (point-biserial,
    computed as Pearson on the 0/1 indicator).
    """
    if not (len(length_a) == len(length_b) == len(judge_picked_a)) or not length_a:
        raise ValueError("inputs must have equal, non-zero length")
    diffs = [a - b for a, b in zip(length_a, length_b)]
    picked = [1.0 if p else 0.0 for p in judge_picked_a]
    corr = pearson_correlation(diffs, picked) if len(diffs) >= 2 else 0.0
    decisive = [(d, p) for d, p in zip(diffs, judge_picked_a) if d != 0]
    longer_wins = (
        sum(1 for d, p in decisive if (d > 0) == p) / len(decisive) if decisive else 0.5
    )
    findings: list[str] = []
    if abs(corr) > 0.2:
        findings.append(
            f"Length difference correlates with the judge's pick at r={corr:.2f}; "
            f"the longer response wins {longer_wins:.0%} of decisive pairs. "
            "Control for length before trusting win-rates."
        )
    return VerbosityBias(len(length_a), corr, longer_wins, findings)


@dataclass
class SelfPreference:
    own_win_rate: float
    other_win_rate: float
    difference: float
    findings: list[str] = field(default_factory=list)


def self_preference(
    judge_model: str, candidate_models: Sequence[str], judge_picked_candidate: Sequence[bool],
    baseline_win_rate: float = 0.5,
) -> SelfPreference:
    """Crude self-preference check: win-rate the judge gives its own outputs.

    Compares how often the judge picks a response from its own model family
    against a baseline (default 50%). This is a screening statistic, not
    proof: quality differences confound it, which the finding states.
    """
    own = [p for m, p in zip(candidate_models, judge_picked_candidate) if m == judge_model]
    other = [p for m, p in zip(candidate_models, judge_picked_candidate) if m != judge_model]
    if not own:
        raise ValueError("no candidates from the judge's own model")
    own_rate = sum(own) / len(own)
    other_rate = sum(other) / len(other) if other else baseline_win_rate
    findings: list[str] = []
    if own_rate - other_rate > 0.1:
        findings.append(
            f"Judge picks its own model's outputs {own_rate:.0%} of the time vs "
            f"{other_rate:.0%} for others. Consistent with self-preference, but "
            "also with a genuine quality gap; verify with human labels."
        )
    return SelfPreference(own_rate, other_rate, own_rate - other_rate, findings)
