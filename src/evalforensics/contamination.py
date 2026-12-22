"""Benchmark contamination checks: test items vs a reference corpus.

If test items (or near-copies) appear in training/reference data, the
benchmark measures memorisation, not capability. N-gram overlap is the
standard first-pass screen; it detects verbatim and lightly edited leakage,
not paraphrase-level contamination, which the report states plainly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .preference import jaccard, tokenize


def ngrams(tokens: Sequence[str], n: int) -> set[tuple[str, ...]]:
    if n <= 0:
        raise ValueError("n must be positive")
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


@dataclass
class ItemContamination:
    index: int
    exact_match: bool
    max_ngram_overlap: float  # share of the item's n-grams found in corpus
    max_jaccard: float        # best token-Jaccard vs any single corpus doc
    flagged: bool


@dataclass
class ContaminationAudit:
    n_test: int
    n_corpus: int
    ngram_size: int
    exact_match_rate: float
    flagged_rate: float
    mean_ngram_overlap: float
    items: list[ItemContamination] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)


def audit_contamination(
    test_items: Sequence[str], corpus: Sequence[str], ngram_size: int = 8,
    overlap_threshold: float = 0.5, jaccard_threshold: float = 0.8,
) -> ContaminationAudit:
    """Screen test items against a reference corpus.

    An item is flagged when it exactly matches a corpus document, or at
    least ``overlap_threshold`` of its n-grams appear anywhere in the
    corpus, or its token Jaccard against a single corpus document reaches
    ``jaccard_threshold``.
    """
    if not test_items:
        raise ValueError("no test items supplied")
    if not corpus:
        raise ValueError("reference corpus is empty")
    corpus_normalised = {" ".join(tokenize(doc)) for doc in corpus}
    corpus_ngram_set: set[tuple[str, ...]] = set()
    corpus_token_sets: list[set[str]] = []
    for doc in corpus:
        tokens = tokenize(doc)
        corpus_ngram_set |= ngrams(tokens, ngram_size)
        corpus_token_sets.append(set(tokens))

    items: list[ItemContamination] = []
    for idx, item in enumerate(test_items):
        tokens = tokenize(item)
        exact = " ".join(tokens) in corpus_normalised
        item_ngrams = ngrams(tokens, ngram_size)
        overlap = (
            len(item_ngrams & corpus_ngram_set) / len(item_ngrams) if item_ngrams else 0.0
        )
        token_set = set(tokens)
        best_jaccard = max((jaccard(token_set, cs) for cs in corpus_token_sets), default=0.0)
        flagged = exact or overlap >= overlap_threshold or best_jaccard >= jaccard_threshold
        items.append(ItemContamination(idx, exact, overlap, best_jaccard, flagged))

    n = len(items)
    exact_rate = sum(1 for i in items if i.exact_match) / n
    flagged_rate = sum(1 for i in items if i.flagged) / n
    mean_overlap = sum(i.max_ngram_overlap for i in items) / n
    findings: list[str] = []
    if exact_rate > 0:
        findings.append(
            f"{exact_rate:.0%} of test items appear verbatim in the reference corpus. "
            "Scores on those items measure memorisation."
        )
    if flagged_rate > exact_rate:
        findings.append(
            f"{flagged_rate:.0%} of test items are flagged overall (exact, "
            f"{ngram_size}-gram overlap >= {overlap_threshold:.0%}, or Jaccard >= {jaccard_threshold}). "
            "Report scores with flagged items removed as a sensitivity analysis."
        )
    if flagged_rate == 0:
        findings.append(
            "No contamination detected by verbatim/n-gram screening. This does not "
            "rule out paraphrase-level contamination."
        )
    return ContaminationAudit(
        n_test=n, n_corpus=len(corpus), ngram_size=ngram_size,
        exact_match_rate=exact_rate, flagged_rate=flagged_rate,
        mean_ngram_overlap=mean_overlap, items=items, findings=findings,
    )
