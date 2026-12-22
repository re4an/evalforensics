# Methodology

Every number EvalForensics prints comes from a named, published method,
implemented from first principles in the Python standard library. This
document gives the formula, the assumptions, and — just as important — when
each method misleads.

## Proportions and intervals

### Wilson score interval (Wilson, 1927)
For `x` successes in `n` trials, `p̂ = x/n`, and `z` the normal critical
value, the interval inverts the score test:

```
centre = (p̂ + z²/2n) / (1 + z²/n)
half   = z·sqrt(p̂(1−p̂)/n + z²/4n²) / (1 + z²/n)
```

Assumes independent Bernoulli trials. Far better calibrated than the Wald
interval (`p̂ ± z·sqrt(p̂(1−p̂)/n)`) for small n or p near 0/1. Misleads when
items are clustered (e.g. many questions per passage): effective n is
smaller than item count.

### Clopper–Pearson exact interval (Clopper & Pearson, 1934)
Inverts two one-sided binomial tests via beta quantiles:
`low = B⁻¹(α/2; x, n−x+1)`, `high = B⁻¹(1−α/2; x+1, n−x)`. Implemented with a
continued-fraction regularised incomplete beta and bisection inversion.
Guarantees at least nominal coverage, so it is conservative (wider). Use
when a regulator or reviewer demands exactness; use Wilson for reporting.

### Newcombe interval (Newcombe, 1998, method 10)
Interval for `p₁ − p₂` from independent samples, combining the Wilson
intervals of each proportion. Provided for unpaired comparisons; the paired
bootstrap below is preferred when both models answer the same items.

## Paired comparisons

### Exact McNemar test (McNemar, 1947)
For paired binary outcomes only discordant pairs (A-only correct `b`,
B-only correct `c`) carry information. Under H₀, `b ~ Binomial(b+c, 0.5)`;
the two-sided exact p-value is reported. Concordant pairs are ignored by
design — a model can win 83% vs 80% overall while the discordant evidence
(18 vs 12) is weak, which is exactly the demo case.

### Paired bootstrap CI
Resample items with replacement (seeded, deterministic), recompute the mean
score difference, take percentiles. Respects pairing and works for
continuous scores. Percentile bootstrap can under-cover slightly in small
samples (our simulation: 0.923 at nominal 0.95, n=200); treat borderline
intervals as approximate. BCa intervals are on the roadmap.

### Paired permutation (sign-flip) test
Randomly flip the sign of each item's score difference; p is the share of
permutations at least as extreme as observed, with the +1 correction.
Assumes differences are symmetric under H₀.

### Holm–Bonferroni (Holm, 1979)
Step-down family-wise error control when comparing many models/slices:
sort p-values, multiply the i-th smallest by (m − i), enforce monotonicity.
Less conservative than Bonferroni, same guarantee.

### Cohen's h
`h = 2·asin(√p₁) − 2·asin(√p₂)`. Rough conventions: 0.2 small, 0.5 medium,
0.8 large. A statistically supported h of 0.08 may not matter in practice.

## Power and sample size

Normal-approximation formulas for two proportions (equal group sizes,
two-sided α). Minimum detectable effect is found by bisection on the
sample-size formula; achieved power uses the standard null/alternative
standard-error construction. These are approximations: exact unconditional
methods differ, especially near p = 0 or 1 or for paired designs where the
discordant-pair rate drives power. They are planning numbers, not verdicts —
the report labels them as such.

## pass@k and pass^k (Chen et al., 2021)
With n samples, c correct: `pass@k = 1 − C(n−c, k)/C(n, k)`, the unbiased
estimator from the HumanEval paper. `pass^k = C(c, k)/C(n, k)` is the
reliability complement: probability all k draws are correct. Reporting
pass@k without pass^k hides inconsistency.

## Calibration
Brier score is mean squared error of probabilistic predictions. Expected
calibration error bins predictions into equal-width bins and averages
|accuracy − confidence| weighted by bin size. ECE is binning-sensitive;
the bin table is always available alongside the scalar.

## Judge agreement
- **Cohen's kappa (Cohen, 1960)**: `(p_o − p_e)/(1 − p_e)`, chance-corrected
  agreement for two raters. Kappa is prevalence-sensitive: with very skewed
  labels, high raw agreement can yield low kappa (the "kappa paradox") —
  which is why sensitivity/specificity are reported beside it.
- **Fleiss' kappa (Fleiss, 1971)**: generalisation to a fixed number of
  raters per item.
- **Krippendorff's alpha (nominal)**: coincidence-matrix formulation,
  tolerates missing judgements and any number of raters.
- **Rogan–Gladen correction (Rogan & Gladen, 1978)**: adjusts an apparent
  prevalence/win-rate for a judge with known sensitivity and specificity:
  `true = (apparent + spec − 1)/(sens + spec − 1)`. Undefined when
  sens + spec ≤ 1.

## Judge biases (Zheng et al., 2023)
- **Position bias**: swap A/B presentation order; a consistent judge flips
  its label. Flip rate and first-position win rate (with Wilson CI) are
  reported.
- **Verbosity bias**: correlation between length difference and the judge's
  pick (point-biserial, computed as Pearson on the 0/1 indicator), plus the
  longer-response win rate.
- **Self-preference**: win rate a judge gives its own model's outputs vs
  others. Screening statistic only — genuine quality gaps confound it.

## Preference-data checks
Length bias (chosen-longer rate, paired Cohen's d), exact and near
duplicates (token Jaccard ≥ 0.9 over prompt+chosen; O(n²), audit-scale),
chosen-position balance, annotator kappa on doubly-labelled prompts,
intransitive 3-cycles in the preference graph, score-margin sign agreement,
empty/trivial response rate. Tokenisation is lowercase alphanumeric —
deliberately simple and documented, so results are reproducible.

## Contamination screening
Exact match after token normalisation; share of a test item's n-grams
(default n=8) present anywhere in the reference corpus; best token-Jaccard
against a single corpus document. This catches verbatim and lightly edited
leakage. It cannot detect paraphrase-level contamination, translation
leakage, or contamination of the reference corpus itself. A clean screen is
absence of evidence, not evidence of absence.

## Simulation validation
`simulations/coverage_study.py` (seed 20261222) measures our own error
rates. Current results: Wilson 95% coverage 0.940–0.967 across
(p, n) ∈ {(0.5,50), (0.8,200), (0.95,100), (0.1,100)}; Clopper–Pearson
0.949–0.962; exact McNemar false-positive rate 0.037 at nominal 0.05
(conservative, as exact tests are); paired bootstrap coverage 0.923 at
nominal 0.95. We publish these because a forensic tool should be auditable
itself.

## References
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *JASA*.
- Clopper, C. J. & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*.
- Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters. *Psychological Bulletin*.
- Krippendorff, K. (2018). *Content Analysis: An Introduction to Its Methodology*.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*.
- Newcombe, R. G. (1998). Interval estimation for the difference between independent proportions. *Statistics in Medicine*.
- Rogan, W. J. & Gladen, B. (1978). Estimating prevalence from the results of a screening test. *American Journal of Epidemiology*.
- Chen, M. et al. (2021). Evaluating large language models trained on code. *arXiv:2107.03374*.
- Zheng, L. et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS Datasets and Benchmarks*.
