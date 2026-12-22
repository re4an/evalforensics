# Changelog

## 0.1.0 — 2026-12-22
Initial release.
- Paired comparison audit with verdict engine (SUPPORTED / INCONCLUSIVE /
  NOT SUPPORTED), Wilson + Clopper–Pearson + Newcombe intervals, exact
  McNemar, paired bootstrap/permutation, Holm correction, Cohen's h,
  power/MDE/sample-size, per-slice Simpson's-paradox warnings.
- LLM-judge audit: Cohen/Fleiss/Krippendorff agreement, sensitivity/
  specificity, Rogan–Gladen correction, position and verbosity bias,
  confidence calibration (ECE/Brier).
- Preference/RLHF audit: length bias, duplicates and near-duplicates,
  position balance, annotator agreement, intransitive cycles, margins.
- Contamination screening: exact match, n-gram overlap, Jaccard flags.
- pass@k / pass^k estimators. CLI with text/Markdown/JSON reports and a
  synthetic demo with planted flaws. Monte Carlo coverage study.
