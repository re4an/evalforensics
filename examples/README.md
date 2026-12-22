# Example datasets (synthetic, planted ground truth)

Regenerate deterministically with `python examples/generate_examples.py`
(seed 20261222). Each file plants known flaws so you can verify the audit
catches them.

## compare.csv — the underpowered "win"
200 paired items. Model A 83.0%, model B 80.0%; discordant pairs 18 vs 12.
Planted truth: the 3-point gap is **not** statistically supported
(McNemar p=0.36, bootstrap CI includes zero, MDE ≈ 10%, required n≈2,629).
Slice flip planted: A wins `easy` 90–82, B wins `hard` 78–76.
Expected verdict: **INCONCLUSIVE (underpowered)** + Simpson's-paradox warning.

## judge.csv — a lenient, position- and verbosity-biased judge
120 items, human labels `pass`/`fail`. Planted: judge misses failures more
than passes (sensitivity > specificity), verdict flips on ~1/3 of A/B order
swaps, pick probability tilts toward the longer response, and stated
confidence is overconfident. Expected: kappa ≈ 0.55 (moderate, despite
~78% raw agreement), position + verbosity findings, ECE ≈ 0.13.

## preference.jsonl — length-biased RLHF data
77 pairs. Planted: chosen is the longer answer in ~75% of generated pairs
(observed ≈ 86% of decisive pairs after duplicates/cycle rows), 2 exact
duplicate pairs, chosen presented first ~65% of the time, one intransitive
3-cycle (alpha > beta > gamma > alpha), occasional negative score margins.
Expected: length-bias finding with effect size, duplicate, position,
cycle and margin findings.

## contamination_test.jsonl / contamination_corpus.jsonl — leaked test items
40 test items, 60 corpus documents. Planted: 4 test items verbatim in the
corpus, 2 lightly edited (one word changed). Expected: exact-match rate
10%, flagged rate 15%, flagged indices 0–5.
