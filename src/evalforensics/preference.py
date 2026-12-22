"""Auditing preference / RLHF datasets for biases that models will inherit.

A reward model trained on length-biased, duplicated or position-skewed
preferences learns those artefacts. These checks surface them before
training, with effect sizes rather than vibes.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, Sequence

from .judge import cohens_kappa
from .stats import mean, median

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenisation (documented, deliberately simple)."""
    return _TOKEN_RE.findall(text.lower())


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class PreferencePair:
    prompt: str
    chosen: str
    rejected: str
    annotator: Optional[str] = None
    chosen_position: Optional[str] = None  # "A" or "B" as presented
    chosen_score: Optional[float] = None
    rejected_score: Optional[float] = None


@dataclass
class PreferenceAudit:
    n_pairs: int
    chosen_longer_rate: float
    mean_length_diff_chars: float
    median_length_diff_chars: float
    length_effect_size: float  # Cohen's d on paired length differences
    exact_duplicate_prompts: int
    exact_duplicate_pairs: int
    near_duplicate_pairs: int
    chosen_position_a_rate: Optional[float]
    empty_or_trivial_rate: float
    annotator_kappa: Optional[float]
    preference_cycles_3: int
    margin_summary: Optional[dict[str, float]]
    findings: list[str] = field(default_factory=list)


def _cohens_d_paired(diffs: Sequence[float]) -> float:
    if len(diffs) < 2:
        return 0.0
    m = mean(diffs)
    var = sum((d - m) ** 2 for d in diffs) / (len(diffs) - 1)
    sd = math.sqrt(var)
    return m / sd if sd else 0.0


def count_3_cycles(edges: Sequence[tuple[str, str]]) -> int:
    """Count directed 3-cycles (A>B, B>C, C>A) in a preference graph.

    Nodes are response identifiers; an edge (winner, loser) records a
    preference. Cycles indicate intransitive/noisy labels.
    """
    adjacency: dict[str, set[str]] = defaultdict(set)
    nodes: set[str] = set()
    for winner, loser in edges:
        if winner == loser:
            continue
        adjacency[winner].add(loser)
        nodes.add(winner)
        nodes.add(loser)
    cycles = 0
    for a, b, c in combinations(sorted(nodes), 3):
        if b in adjacency[a] and c in adjacency[b] and a in adjacency[c]:
            cycles += 1
        if c in adjacency[a] and b in adjacency[c] and a in adjacency[b]:
            cycles += 1
    return cycles


def audit_preferences(
    pairs: Sequence[PreferencePair], near_duplicate_threshold: float = 0.9,
    trivial_max_chars: int = 3,
) -> PreferenceAudit:
    """Run the full preference-dataset audit."""
    if not pairs:
        raise ValueError("no preference pairs supplied")
    n = len(pairs)
    diffs = [len(p.chosen) - len(p.rejected) for p in pairs]
    decisive = [d for d in diffs if d != 0]
    chosen_longer = sum(1 for d in decisive if d > 0) / len(decisive) if decisive else 0.5
    effect = _cohens_d_paired(diffs)

    prompt_counts = Counter(p.prompt.strip() for p in pairs)
    exact_dup_prompts = sum(c - 1 for c in prompt_counts.values() if c > 1)
    pair_keys = Counter((p.prompt.strip(), p.chosen.strip(), p.rejected.strip()) for p in pairs)
    exact_dup_pairs = sum(c - 1 for c in pair_keys.values() if c > 1)

    # Near-duplicates: Jaccard over prompt+chosen token sets. O(n^2) by
    # design for transparency; fine for audit-scale samples, documented.
    token_sets = [set(tokenize(p.prompt + " " + p.chosen)) for p in pairs]
    near_dup = 0
    for i in range(n):
        for j in range(i + 1, n):
            if pairs[i].prompt == pairs[j].prompt and pairs[i].chosen == pairs[j].chosen:
                continue  # already counted as exact
            if jaccard(token_sets[i], token_sets[j]) >= near_duplicate_threshold:
                near_dup += 1

    positions = [p.chosen_position for p in pairs if p.chosen_position in ("A", "B")]
    position_a_rate = (
        sum(1 for x in positions if x == "A") / len(positions) if positions else None
    )

    trivial = sum(
        1 for p in pairs
        if len(p.chosen.strip()) <= trivial_max_chars or len(p.rejected.strip()) <= trivial_max_chars
    )

    # Annotator agreement: same prompt labelled by two annotators, compare
    # which response text was chosen.
    annotator_kappa: Optional[float] = None
    by_prompt: dict[str, list[PreferencePair]] = defaultdict(list)
    for p in pairs:
        if p.annotator:
            by_prompt[p.prompt].append(p)
    first_labels, second_labels = [], []
    for group in by_prompt.values():
        annotators = {p.annotator for p in group}
        if len(annotators) >= 2 and len(group) >= 2:
            first_labels.append(group[0].chosen.strip())
            second_labels.append(group[1].chosen.strip())
    if len(first_labels) >= 5:
        annotator_kappa = cohens_kappa(first_labels, second_labels)

    edges = [(p.chosen.strip(), p.rejected.strip()) for p in pairs]
    cycles = count_3_cycles(edges)

    margins = [
        p.chosen_score - p.rejected_score for p in pairs
        if p.chosen_score is not None and p.rejected_score is not None
    ]
    margin_summary = None
    if margins:
        margin_summary = {
            "mean": mean(margins), "median": median(margins),
            "min": min(margins), "max": max(margins),
            "negative_margin_rate": sum(1 for m in margins if m < 0) / len(margins),
        }

    findings: list[str] = []
    if chosen_longer > 0.6:
        findings.append(
            f"Chosen response is longer in {chosen_longer:.0%} of decisive pairs "
            f"(mean +{mean(diffs):.0f} chars, Cohen's d={effect:.2f}). A reward model "
            "trained on this will learn 'longer is better' unless length is controlled."
        )
    if exact_dup_pairs:
        findings.append(f"{exact_dup_pairs} exact duplicate pair(s): duplicated examples get double weight in training.")
    if near_dup:
        findings.append(
            f"{near_dup} near-duplicate pair(s) at Jaccard >= {near_duplicate_threshold}: "
            "check for template leakage between train/test splits."
        )
    if position_a_rate is not None and abs(position_a_rate - 0.5) > 0.1:
        findings.append(
            f"Chosen response was presented first (position A) {position_a_rate:.0%} of the time: "
            "position is confounded with the label."
        )
    if trivial / n > 0.02:
        findings.append(f"{trivial / n:.0%} of pairs contain an empty/trivial response; these teach format, not quality.")
    if annotator_kappa is not None and annotator_kappa < 0.4:
        findings.append(f"Annotator agreement kappa={annotator_kappa:.2f}: labels are noisy; consider adjudication or dropping disagreements.")
    if cycles:
        findings.append(f"{cycles} intransitive 3-cycle(s) in the preference graph: some labels contradict each other.")
    if margin_summary and margin_summary["negative_margin_rate"] > 0:
        findings.append(
            f"{margin_summary['negative_margin_rate']:.0%} of pairs have negative score margin "
            "(rejected scored above chosen): score and label disagree."
        )

    return PreferenceAudit(
        n_pairs=n, chosen_longer_rate=chosen_longer,
        mean_length_diff_chars=mean(diffs), median_length_diff_chars=median(diffs),
        length_effect_size=effect, exact_duplicate_prompts=exact_dup_prompts,
        exact_duplicate_pairs=exact_dup_pairs, near_duplicate_pairs=near_dup,
        chosen_position_a_rate=position_a_rate, empty_or_trivial_rate=trivial / n,
        annotator_kappa=annotator_kappa, preference_cycles_3=cycles,
        margin_summary=margin_summary, findings=findings,
    )
