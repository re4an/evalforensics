"""Monte Carlo validation of EvalForensics' own statistics.

A tool that audits other people's numbers must publish its own error rates.
Deterministic (fixed seed). Run from the repo root:

    PYTHONPATH=src python simulations/coverage_study.py

Checks:
1. Wilson 95% interval coverage at several true proportions.
2. Clopper-Pearson 95% interval coverage (should be >= nominal: conservative).
3. Exact McNemar false-positive rate under the null (paired, same p).
4. Paired bootstrap 95% CI coverage for a known mean difference.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evalforensics.stats import (  # noqa: E402
    clopper_pearson_interval, mcnemar_exact, paired_bootstrap_ci, wilson_interval,
)

SEED = 20261222
REPS = 2000


def coverage(interval_fn, true_p: float, n: int, rng: random.Random) -> float:
    hits = 0
    for _ in range(REPS):
        successes = sum(1 for _ in range(n) if rng.random() < true_p)
        iv = interval_fn(successes, n)
        hits += iv.low <= true_p <= iv.high
    return hits / REPS


def main() -> None:
    rng = random.Random(SEED)
    print(f"EvalForensics coverage study (seed={SEED}, reps={REPS} per cell)")
    print("\n1) Wilson 95% interval coverage (nominal 0.95)")
    for true_p, n in [(0.5, 50), (0.8, 200), (0.95, 100), (0.1, 100)]:
        print(f"   p={true_p:<5} n={n:<4} coverage={coverage(wilson_interval, true_p, n, rng):.3f}")
    print("\n2) Clopper-Pearson 95% interval coverage (exact: >= nominal expected)")
    for true_p, n in [(0.5, 50), (0.8, 200)]:
        print(f"   p={true_p:<5} n={n:<4} coverage={coverage(clopper_pearson_interval, true_p, n, rng):.3f}")

    print("\n3) Exact McNemar false-positive rate under H0 (nominal alpha=0.05)")
    reps, rejects = 1000, 0
    for _ in range(reps):
        # Paired outcomes with identical marginals and positive correlation.
        a, b = [], []
        for _ in range(200):
            base = rng.random()
            a.append(1 if base + rng.gauss(0, 0.3) > 0.35 else 0)
            b.append(1 if base + rng.gauss(0, 0.3) > 0.35 else 0)
        rejects += mcnemar_exact(a, b).p_value < 0.05
    print(f"   rejection rate = {rejects / reps:.3f} over {reps} null simulations")

    print("\n4) Paired bootstrap 95% CI coverage (true mean difference = 0.03)")
    reps, hits = 300, 0
    for _ in range(reps):
        diffs_a, diffs_b = [], []
        for _ in range(200):
            shared = rng.gauss(0, 1)
            diffs_b.append(shared)
            diffs_a.append(shared + 0.03 + rng.gauss(0, 0.5))
        iv = paired_bootstrap_ci(diffs_a, diffs_b, n_resamples=1000, seed=rng.randrange(10**9))
        hits += iv.low <= 0.03 <= iv.high
    print(f"   coverage = {hits / reps:.3f} over {reps} simulations")


if __name__ == "__main__":
    main()
