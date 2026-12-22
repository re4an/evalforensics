"""Core statistics for auditing LLM evaluations.

Every function is implemented from first principles using only the Python
standard library, so results are reproducible anywhere Python >= 3.10 runs.
Formulas and references are documented in ``docs/methodology.md``.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import NormalDist
from typing import Iterable, Sequence

_NORM = NormalDist()


def _check_counts(successes: int, n: int) -> None:
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must satisfy 0 <= successes <= n")


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")


def z_value(alpha: float = 0.05) -> float:
    """Two-sided standard-normal critical value for significance ``alpha``."""
    _check_alpha(alpha)
    return _NORM.inv_cdf(1.0 - alpha / 2.0)


@dataclass(frozen=True)
class Interval:
    """A confidence interval for a proportion or a difference."""

    low: float
    high: float
    point: float
    alpha: float = 0.05

    @property
    def width(self) -> float:
        return self.high - self.low

    @property
    def includes_zero(self) -> bool:
        return self.low <= 0.0 <= self.high


def wilson_interval(successes: int, n: int, alpha: float = 0.05) -> Interval:
    """Wilson (1927) score interval for a binomial proportion.

    Inverts the score test; far better behaved than the Wald interval for
    small ``n`` or proportions near 0 or 1.
    """
    _check_counts(successes, n)
    _check_alpha(alpha)
    z = z_value(alpha)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return Interval(max(0.0, centre - half), min(1.0, centre + half), p, alpha)


# --- Regularised incomplete beta (continued fraction, Numerical Recipes) ---

def _betacf(a: float, b: float, x: float) -> float:
    max_iter, eps, fpmin = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _beta_quantile(prob: float, a: float, b: float) -> float:
    """Inverse of I_x(a, b) in x, by bisection (monotone, robust)."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if regularized_incomplete_beta(mid, a, b) < prob:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def clopper_pearson_interval(successes: int, n: int, alpha: float = 0.05) -> Interval:
    """Clopper & Pearson (1934) exact interval for a binomial proportion.

    Guarantees at least nominal coverage; conservative (wider than Wilson).
    """
    _check_counts(successes, n)
    _check_alpha(alpha)
    p = successes / n
    low = 0.0 if successes == 0 else _beta_quantile(alpha / 2, successes, n - successes + 1)
    high = 1.0 if successes == n else _beta_quantile(1 - alpha / 2, successes + 1, n - successes)
    return Interval(low, high, p, alpha)


def newcombe_interval(s1: int, n1: int, s2: int, n2: int, alpha: float = 0.05) -> Interval:
    """Newcombe (1998, method 10) interval for p1 - p2 (independent samples).

    Built from Wilson intervals for each proportion; the recommended
    closed-form interval for a difference of proportions.
    """
    w1 = wilson_interval(s1, n1, alpha)
    w2 = wilson_interval(s2, n2, alpha)
    diff = w1.point - w2.point
    low = diff - math.sqrt((w1.point - w1.low) ** 2 + (w2.high - w2.point) ** 2)
    high = diff + math.sqrt((w1.high - w1.point) ** 2 + (w2.point - w2.low) ** 2)
    return Interval(max(-1.0, low), min(1.0, high), diff, alpha)


@dataclass(frozen=True)
class McNemarResult:
    b: int  # A correct, B wrong
    c: int  # A wrong, B correct
    p_value: float
    odds_ratio: float  # b / c, inf if c == 0 and b > 0


def _binom_pmf(k: int, n: int, p: float = 0.5) -> float:
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def mcnemar_exact(a: Sequence[float], b: Sequence[float]) -> McNemarResult:
    """Exact McNemar (1947) test for paired binary outcomes.

    Only discordant pairs carry information. Two-sided p-value from the
    binomial distribution with p = 0.5 over discordant pairs.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    disc_b = sum(1 for x, y in zip(a, b) if x and not y)
    disc_c = sum(1 for x, y in zip(a, b) if y and not x)
    n = disc_b + disc_c
    if n == 0:
        return McNemarResult(0, 0, 1.0, 1.0)
    k = min(disc_b, disc_c)
    p_value = min(1.0, 2.0 * sum(_binom_pmf(i, n) for i in range(k + 1)))
    odds = math.inf if disc_c == 0 else disc_b / disc_c
    return McNemarResult(disc_b, disc_c, p_value, odds)


def paired_bootstrap_ci(
    a: Sequence[float], b: Sequence[float], alpha: float = 0.05,
    n_resamples: int = 10000, seed: int = 20261222,
) -> Interval:
    """Percentile paired-bootstrap CI for mean(a) - mean(b). Deterministic."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and equal length")
    _check_alpha(alpha)
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo_idx = int((alpha / 2) * n_resamples)
    hi_idx = min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))
    return Interval(means[lo_idx], means[hi_idx], sum(diffs) / n, alpha)


def paired_permutation_test(
    a: Sequence[float], b: Sequence[float],
    n_permutations: int = 10000, seed: int = 20261222,
) -> float:
    """Two-sided paired permutation (sign-flip) test for mean difference."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and equal length")
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs) / len(diffs))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        flipped = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if abs(flipped) >= observed - 1e-15:
            extreme += 1
    # +1 correction: the observed arrangement is one valid permutation.
    return (extreme + 1) / (n_permutations + 1)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm (1979) step-down adjusted p-values, returned in original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for two proportions (arcsine transformation)."""
    for p in (p1, p2):
        if not 0.0 <= p <= 1.0:
            raise ValueError("proportions must be in [0, 1]")
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def sample_size_two_proportions(
    baseline: float, effect: float, alpha: float = 0.05, power: float = 0.80,
) -> int:
    """Per-group n to detect ``effect`` over ``baseline`` (normal approx.).

    Two-sided test, equal group sizes. This is an approximation; exact
    methods differ slightly, especially near 0 or 1.
    """
    if not 0.0 < baseline < 1.0:
        raise ValueError("baseline must be in (0, 1)")
    if effect == 0:
        raise ValueError("effect must be non-zero")
    p2 = baseline + effect
    if not 0.0 < p2 < 1.0:
        raise ValueError("baseline + effect must be in (0, 1)")
    _check_alpha(alpha)
    if not 0.0 < power < 1.0:
        raise ValueError("power must be in (0, 1)")
    z_a = z_value(alpha)
    z_b = _NORM.inv_cdf(power)
    p_bar = (baseline + p2) / 2
    num = (
        z_a * math.sqrt(2 * p_bar * (1 - p_bar))
        + z_b * math.sqrt(baseline * (1 - baseline) + p2 * (1 - p2))
    ) ** 2
    return math.ceil(num / effect ** 2)


def minimum_detectable_effect(
    baseline: float, n_per_group: int, alpha: float = 0.05, power: float = 0.80,
) -> float:
    """Smallest effect detectable at ``n_per_group`` (normal approximation).

    Found by bisection on :func:`sample_size_two_proportions`.
    """
    if n_per_group <= 0:
        raise ValueError("n_per_group must be positive")
    lo, hi = 1e-9, min(0.999 - baseline, 0.999)
    if hi <= lo:
        raise ValueError("baseline too close to 1 for a positive effect")
    for _ in range(100):
        mid = (lo + hi) / 2
        try:
            needed = sample_size_two_proportions(baseline, mid, alpha, power)
        except ValueError:
            needed = math.inf
        if needed > n_per_group:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def achieved_power(baseline: float, effect: float, n_per_group: int, alpha: float = 0.05) -> float:
    """Approximate power of a two-proportion test at the given n per group."""
    if effect == 0:
        return alpha
    p2 = baseline + effect
    if not 0.0 < p2 < 1.0:
        raise ValueError("baseline + effect must be in (0, 1)")
    p_bar = (baseline + p2) / 2
    se_null = math.sqrt(2 * p_bar * (1 - p_bar) / n_per_group)
    se_alt = math.sqrt((baseline * (1 - baseline) + p2 * (1 - p2)) / n_per_group)
    crit = z_value(alpha) * se_null
    return _NORM.cdf((abs(effect) - crit) / se_alt)


def pass_at_k(n_samples: int, n_correct: int, k: int) -> float:
    """Unbiased pass@k estimator of Chen et al. (2021), HumanEval.

    With ``n`` samples of which ``c`` are correct, the probability that at
    least one of ``k`` draws (without replacement) is correct is
    ``1 - C(n-c, k) / C(n, k)``.
    """
    if k <= 0 or n_samples <= 0 or k > n_samples:
        raise ValueError("require 1 <= k <= n_samples")
    if not 0 <= n_correct <= n_samples:
        raise ValueError("n_correct must satisfy 0 <= n_correct <= n_samples")
    if n_samples - n_correct < k:
        return 1.0
    # Product form avoids huge binomial coefficients.
    prob_none = 1.0
    for i in range(k):
        prob_none *= (n_samples - n_correct - i) / (n_samples - i)
    return 1.0 - prob_none


def pass_pow_k(n_samples: int, n_correct: int, k: int) -> float:
    """pass^k reliability: probability all k draws are correct.

    The complement view of pass@k — consistency rather than coverage.
    """
    if k <= 0 or n_samples <= 0 or k > n_samples:
        raise ValueError("require 1 <= k <= n_samples")
    if not 0 <= n_correct <= n_samples:
        raise ValueError("n_correct must satisfy 0 <= n_correct <= n_samples")
    if n_correct < k:
        return 0.0
    prob_all = 1.0
    for i in range(k):
        prob_all *= (n_correct - i) / (n_samples - i)
    return prob_all


def brier_score(probabilities: Sequence[float], outcomes: Sequence[int]) -> float:
    """Mean squared error of probabilistic predictions (lower is better)."""
    if len(probabilities) != len(outcomes) or not probabilities:
        raise ValueError("inputs must be non-empty and equal length")
    return sum((p - y) ** 2 for p, y in zip(probabilities, outcomes)) / len(probabilities)


@dataclass(frozen=True)
class CalibrationBin:
    low: float
    high: float
    count: int
    mean_confidence: float
    accuracy: float


def expected_calibration_error(
    probabilities: Sequence[float], outcomes: Sequence[int], n_bins: int = 10,
) -> tuple[float, list[CalibrationBin]]:
    """Expected calibration error with equal-width bins over [0, 1]."""
    if len(probabilities) != len(outcomes) or not probabilities:
        raise ValueError("inputs must be non-empty and equal length")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probabilities, outcomes):
        if not 0.0 <= p <= 1.0:
            raise ValueError("probabilities must be in [0, 1]")
        idx = min(n_bins - 1, int(p * n_bins))
        bins[idx].append((p, y))
    ece = 0.0
    result: list[CalibrationBin] = []
    total = len(probabilities)
    for i, bucket in enumerate(bins):
        if not bucket:
            result.append(CalibrationBin(i / n_bins, (i + 1) / n_bins, 0, 0.0, 0.0))
            continue
        conf = sum(p for p, _ in bucket) / len(bucket)
        acc = sum(y for _, y in bucket) / len(bucket)
        ece += len(bucket) / total * abs(acc - conf)
        result.append(CalibrationBin(i / n_bins, (i + 1) / n_bins, len(bucket), conf, acc))
    return ece, result


def pearson_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    """Pearson product-moment correlation, implemented manually."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("inputs must have equal length >= 2")
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        raise ValueError("mean of empty sequence")
    return sum(vals) / len(vals)


def median(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("median of empty sequence")
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2
