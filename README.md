# EvalForensics

**Your benchmark score is a claim. Audit the evidence.**

A zero-dependency Python toolkit that audits LLM evaluations and
preference/RLHF datasets for statistical and measurement flaws — before
anyone trusts a leaderboard number.

## Abstract

Model comparisons are routinely reported as bare percentages: "83.0% vs
80.0%, new state of the art." At n=200 that gap is consistent with either
model being better, needs roughly n=2,629 items to resolve, and can hide a
slice where the winner flips. The same pattern repeats in LLM-as-judge
systems (position and verbosity bias, chance-inflated agreement),
preference datasets (length bias a reward model will faithfully learn),
and benchmarks (test items leaked into training corpora).

EvalForensics applies named, published statistical methods — Wilson and
Clopper–Pearson intervals, exact McNemar, paired bootstrap, Holm
correction, Cohen/Fleiss/Krippendorff agreement, Rogan–Gladen correction,
n-gram contamination screening — and returns a plain-English verdict with
the numbers attached. It is implemented from first principles in the
Python standard library, validated by Monte Carlo simulation, and honest
about its limitations.

## 60-second quickstart

```bash
git clone https://github.com/re4an/evalforensics
cd evalforensics
pip install -e .          # zero runtime dependencies
evalforensics demo        # synthetic data with planted flaws
```

Or audit your own comparison (`item_id,model_a,model_b[,slice]` CSV):

```bash
evalforensics compare results.csv --a model_a --b model_b
```

Real output on the bundled demo (a planted 3-point "win" at n=200):

```text
EvalForensics comparison: model_a vs model_b
============================================
Verdict: INCONCLUSIVE (underpowered)
Items: 200 (paired, same items for both models)
model_a: 83.0%  [95% CI 77.2%-87.6%]
model_b: 80.0%  [95% CI 73.9%-85.0%]
Difference (A-B): +0.030  [paired bootstrap 95% CI -0.025, +0.085]
p-value: 0.3616 (exact McNemar on 30 discordant pairs (A-only correct 18, B-only correct 12))
Cohen's h: +0.077
Minimum detectable effect at n=200: 10.0%
Power for the observed effect: 12%
Difference +0.030 with CI [-0.025, +0.085] includes zero: the data are consistent with either model being better.
At n=200 the minimum detectable effect is about 10.0% (80% power); the observed gap is 3.0%.
Detecting an effect of 3.0% over a 80.0% baseline needs roughly n=2629 items per model (normal approximation).

Per-slice results
slice | n | model_a | model_b | winner
easy | 100 | 90.0% | 82.0% | A
hard | 100 | 76.0% | 78.0% | B

Findings:
  - Slice 'hard' (n=100) flips the winner: A 76.0% vs B 78.0% against the overall result. Possible Simpson's-paradox / slice-mix effect; report per-slice results.
```

## What it audits

| Command | Question it answers |
|---|---|
| `compare` | Is model A actually better than B — or is the gap noise? Verdict: SUPPORTED / INCONCLUSIVE (underpowered) / NOT SUPPORTED, with CIs, exact McNemar, effect size, MDE, required n, per-slice flips |
| `judge` | Can this LLM judge be trusted? Agreement + Cohen's kappa vs humans, sensitivity/specificity asymmetry, position bias (order swaps), verbosity bias, confidence calibration (ECE) |
| `preference` | What will a reward model learn from this data? Length bias, duplicates/near-duplicates, position skew, annotator agreement, intransitive cycles, margin disagreements |
| `contamination` | Are test items in the training corpus? Exact match, n-gram overlap, near-duplicate Jaccard, per-item flags |
| `power` | How many items does this claim need? Sample size, achieved power, minimum detectable effect |
| `demo` | All of the above on synthetic data with known planted flaws |

All commands support `--format text|markdown|json` and `--out FILE`.

## Input schemas

- **compare** (CSV/JSONL): `item_id`, one column per model (`0/1` or scores),
  optional `slice`/`category`.
- **judge**: `item_id, human, judge`; optional `judge_original`,
  `judge_swapped` (A/B picks before/after order swap), `len_a`, `len_b`,
  `judge_picked_a` (0/1), `confidence`.
- **preference** (JSONL/CSV): `prompt, chosen, rejected`; optional
  `annotator`, `chosen_position` (`A`/`B`), `chosen_score`, `rejected_score`.
- **contamination**: `--test` and `--corpus` files with a `text` field
  (JSONL/CSV), or plain `.txt`, one item per line.

Schema errors name the missing column and list what the file actually has.

## Python API

```python
from evalforensics import audit_comparison, wilson_interval, pass_at_k

audit = audit_comparison(scores_a, scores_b, slices=slices)
print(audit.verdict, audit.difference_ci, audit.sample_size_needed)

print(wilson_interval(40, 50))   # Interval(low=0.670, high=0.888, point=0.8)
print(pass_at_k(10, 3, 2))       # 0.5333 (unbiased, Chen et al. 2021)
```

## Methods and validation

Every method is documented with formula, assumptions, failure modes and
references in [docs/methodology.md](docs/methodology.md): Wilson (1927),
Clopper–Pearson (1934), McNemar (1947), Cohen (1960), Fleiss (1971),
Krippendorff, Holm (1979), Newcombe (1998), Rogan–Gladen (1978),
Chen et al. (2021) pass@k, Zheng et al. (2023) judge biases.

The toolkit audits itself: `simulations/coverage_study.py` (deterministic
seed) measures interval coverage and false-positive rates. Current results:
Wilson 95% coverage 0.940–0.967; Clopper–Pearson 0.949–0.962; exact McNemar
false-positive rate 0.037 at nominal 0.05; paired bootstrap coverage 0.923
at nominal 0.95 (percentile bootstrap under-covers slightly — documented,
not hidden).

61 unit tests check statistical functions against hand-computed and
textbook values:

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

## Limitations

- Power/sample-size formulas are normal approximations, labelled as such;
  paired-design power depends on the discordant-pair rate.
- Percentile bootstrap intervals can under-cover in small samples.
- Contamination screening catches verbatim/lightly-edited leakage, not
  paraphrase-level contamination. A clean screen is not proof of cleanliness.
- Near-duplicate detection is O(n²) by design (transparent, audit-scale);
  very large datasets should be sampled.
- Agreement coefficients are prevalence-sensitive; read kappa beside
  sensitivity/specificity, never alone.
- No method here fixes a badly designed benchmark. It tells you whether the
  evidence supports the claim, not whether the claim was worth making.

## Roadmap

- BCa bootstrap intervals; cluster bootstrap for grouped items
- Bayesian comparison (Beta-binomial posterior for P(A > B))
- Judge bias: style/format controls, multi-judge panels
- MinHash LSH for near-duplicates at scale
- Paraphrase-level contamination via embedding-free lexical signatures

## Citation

```bibtex
@software{waris_evalforensics_2026,
  author  = {Waris, Rehan},
  title   = {EvalForensics: audit LLM evaluations before trusting a score},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/re4an/evalforensics}
}
```

## Licence

MIT © Rehan Waris. See [LICENSE](LICENSE).
