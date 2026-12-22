"""Comparison audit, verdict engine, and report rendering.

The verdict answers one question: does the evidence support the claim
"model A beats model B" (or the reverse)? Three outcomes:

- SUPPORTED: interval excludes zero and the paired test agrees.
- INCONCLUSIVE: interval includes zero and the study is underpowered for
  an effect of the observed size. The honest answer is "collect more data",
  with the required sample size attached.
- NOT SUPPORTED: powered enough that an effect of the observed size would
  likely have been detected, yet the interval includes zero (or the effect
  points the other way).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .stats import (
    Interval, achieved_power, cohens_h, holm_bonferroni, mcnemar_exact,
    mean, minimum_detectable_effect, newcombe_interval,
    paired_bootstrap_ci, paired_permutation_test, sample_size_two_proportions,
    wilson_interval,
)


@dataclass
class SliceResult:
    name: str
    n: int
    accuracy_a: float
    accuracy_b: float
    ci_a: Interval
    ci_b: Interval
    winner: str  # "A", "B" or "tie"


@dataclass
class ComparisonAudit:
    n: int
    binary: bool
    score_a: float
    score_b: float
    difference: float
    ci_a: Optional[Interval]
    ci_b: Optional[Interval]
    difference_ci: Interval
    p_value: float
    p_value_method: str
    effect_size_h: Optional[float]
    mde: Optional[float]
    power_for_observed: Optional[float]
    sample_size_needed: Optional[int]
    verdict: str
    reasons: list[str] = field(default_factory=list)
    slices: list[SliceResult] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)


def _is_binary(values: Sequence[float]) -> bool:
    return all(v in (0, 1, 0.0, 1.0) for v in values)


def audit_comparison(
    scores_a: Sequence[float], scores_b: Sequence[float],
    slices: Optional[Sequence[str]] = None, alpha: float = 0.05,
    seed: int = 20261222,
) -> ComparisonAudit:
    """Audit a paired model comparison on the same items."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("score lists must have equal, non-zero length")
    n = len(scores_a)
    binary = _is_binary(scores_a) and _is_binary(scores_b)
    score_a, score_b = mean(scores_a), mean(scores_b)
    diff = score_a - score_b
    reasons: list[str] = []
    findings: list[str] = []

    ci_a = ci_b = None
    effect_h = mde = power_obs = None
    sample_needed = None
    if binary:
        succ_a, succ_b = int(sum(scores_a)), int(sum(scores_b))
        ci_a = wilson_interval(succ_a, n, alpha)
        ci_b = wilson_interval(succ_b, n, alpha)
        # Paired design: bootstrap over items respects pairing; Newcombe is
        # reported in methodology for independent samples.
        diff_ci = paired_bootstrap_ci(scores_a, scores_b, alpha, seed=seed)
        mc = mcnemar_exact(scores_a, scores_b)
        p_value, p_method = mc.p_value, (
            f"exact McNemar on {mc.b + mc.c} discordant pairs "
            f"(A-only correct {mc.b}, B-only correct {mc.c})"
        )
        effect_h = cohens_h(score_a, score_b)
        baseline = min(max(score_b, 0.01), 0.99)
        if baseline < 0.999:
            mde = minimum_detectable_effect(baseline, n, alpha)
        if diff != 0 and 0 < score_b + diff < 1:
            power_obs = achieved_power(score_b, diff, n, alpha)
            try:
                sample_needed = sample_size_two_proportions(score_b, diff, alpha)
            except ValueError:
                sample_needed = None
    else:
        diff_ci = paired_bootstrap_ci(scores_a, scores_b, alpha, seed=seed)
        p_value = paired_permutation_test(scores_a, scores_b, seed=seed)
        p_method = "paired permutation (sign-flip) test"

    # --- Verdict ---
    if not diff_ci.includes_zero and p_value < alpha:
        verdict = "SUPPORTED"
        winner = "A" if diff > 0 else "B"
        reasons.append(
            f"Difference {diff:+.3f} with {100 * (1 - alpha):.0f}% CI "
            f"[{diff_ci.low:+.3f}, {diff_ci.high:+.3f}] excludes zero and "
            f"{p_method} gives p={p_value:.4g} < {alpha}. Model {winner} is ahead "
            "on this evidence."
        )
    elif diff_ci.includes_zero and (power_obs is None or power_obs < 0.8):
        verdict = "INCONCLUSIVE (underpowered)"
        reasons.append(
            f"Difference {diff:+.3f} with CI [{diff_ci.low:+.3f}, {diff_ci.high:+.3f}] "
            "includes zero: the data are consistent with either model being better."
        )
        if mde is not None:
            reasons.append(
                f"At n={n} the minimum detectable effect is about {mde:.1%} "
                f"(80% power); the observed gap is {abs(diff):.1%}."
            )
        if sample_needed is not None:
            reasons.append(
                f"Detecting an effect of {abs(diff):.1%} over a {score_b:.1%} baseline "
                f"needs roughly n={sample_needed} items per model (normal approximation)."
            )
    else:
        verdict = "NOT SUPPORTED"
        reasons.append(
            f"Difference {diff:+.3f} with CI [{diff_ci.low:+.3f}, {diff_ci.high:+.3f}] "
            "does not establish a winner, and the comparison was powered to detect "
            "an effect of the observed size."
        )
    if binary and effect_h is not None and abs(effect_h) < 0.2 and verdict == "SUPPORTED":
        findings.append(
            f"Statistically supported but small: Cohen's h={effect_h:.2f}. "
            "Check the gap matters for your use case, not just the p-value."
        )

    slice_results: list[SliceResult] = []
    if slices is not None:
        if len(slices) != n:
            raise ValueError("slices must match the number of items")
        overall_winner = "A" if diff > 0 else "B" if diff < 0 else "tie"
        for name in sorted(set(slices)):
            idx = [i for i, s in enumerate(slices) if s == name]
            sa = [scores_a[i] for i in idx]
            sb = [scores_b[i] for i in idx]
            acc_a, acc_b = mean(sa), mean(sb)
            winner = "A" if acc_a > acc_b else "B" if acc_b > acc_a else "tie"
            slice_results.append(SliceResult(
                name=name, n=len(idx), accuracy_a=acc_a, accuracy_b=acc_b,
                ci_a=wilson_interval(int(sum(sa)), len(idx), alpha) if binary else Interval(acc_a, acc_a, acc_a, alpha),
                ci_b=wilson_interval(int(sum(sb)), len(idx), alpha) if binary else Interval(acc_b, acc_b, acc_b, alpha),
                winner=winner,
            ))
            if overall_winner != "tie" and winner not in ("tie", overall_winner):
                findings.append(
                    f"Slice '{name}' (n={len(idx)}) flips the winner: "
                    f"A {acc_a:.1%} vs B {acc_b:.1%} against the overall result. "
                    "Possible Simpson's-paradox / slice-mix effect; report per-slice results."
                )
            if len(idx) < 30:
                findings.append(
                    f"Slice '{name}' has only n={len(idx)}: its interval is wide; "
                    "do not rank models on it alone."
                )

    return ComparisonAudit(
        n=n, binary=binary, score_a=score_a, score_b=score_b, difference=diff,
        ci_a=ci_a, ci_b=ci_b, difference_ci=diff_ci, p_value=p_value,
        p_value_method=p_method, effect_size_h=effect_h, mde=mde,
        power_for_observed=power_obs, sample_size_needed=sample_needed,
        verdict=verdict, reasons=reasons, slices=slice_results, findings=findings,
    )


def adjust_for_multiple_comparisons(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values; compare many models, correct for it."""
    return holm_bonferroni(p_values)


# --- Rendering -------------------------------------------------------------
# A report is a plain dict: {title, verdict, lines: [...], tables: [{caption,
# headers, rows}], findings: [...]}. Renderers keep CLI output consistent.

def render_report(report: dict[str, Any], fmt: str = "text") -> str:
    if fmt == "json":
        return json.dumps(report, indent=2, default=str)
    if fmt == "markdown":
        return _render_markdown(report)
    if fmt == "text":
        return _render_text(report)
    raise ValueError(f"unknown format {fmt!r}; use text, markdown or json")


def _render_text(report: dict[str, Any]) -> str:
    out = [report["title"], "=" * len(report["title"])]
    if report.get("verdict"):
        out.append(f"Verdict: {report['verdict']}")
    out.extend(report.get("lines", []))
    for table in report.get("tables", []):
        out.append("")
        out.append(table["caption"])
        out.append(" | ".join(str(h) for h in table["headers"]))
        for row in table["rows"]:
            out.append(" | ".join(str(c) for c in row))
    if report.get("findings"):
        out.append("")
        out.append("Findings:")
        out.extend(f"  - {f}" for f in report["findings"])
    return "\n".join(out)


def _render_markdown(report: dict[str, Any]) -> str:
    out = [f"# {report['title']}"]
    if report.get("verdict"):
        out.append(f"\n**Verdict: {report['verdict']}**")
    out.extend(f"\n{line}" for line in report.get("lines", []))
    for table in report.get("tables", []):
        out.append(f"\n## {table['caption']}\n")
        out.append("| " + " | ".join(str(h) for h in table["headers"]) + " |")
        out.append("| " + " | ".join("---" for _ in table["headers"]) + " |")
        for row in table["rows"]:
            out.append("| " + " | ".join(str(c) for c in row) + " |")
    if report.get("findings"):
        out.append("\n## Findings\n")
        out.extend(f"- {f}" for f in report["findings"])
    return "\n".join(out)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def comparison_report(audit: ComparisonAudit, name_a: str = "model_a", name_b: str = "model_b") -> dict[str, Any]:
    lines = [
        f"Items: {audit.n} (paired, same items for both models)",
        f"{name_a}: {pct(audit.score_a)}" + (
            f"  [95% CI {pct(audit.ci_a.low)}-{pct(audit.ci_a.high)}]" if audit.ci_a else ""
        ),
        f"{name_b}: {pct(audit.score_b)}" + (
            f"  [95% CI {pct(audit.ci_b.low)}-{pct(audit.ci_b.high)}]" if audit.ci_b else ""
        ),
        f"Difference (A-B): {audit.difference:+.3f}  "
        f"[paired bootstrap 95% CI {audit.difference_ci.low:+.3f}, {audit.difference_ci.high:+.3f}]",
        f"p-value: {audit.p_value:.4g} ({audit.p_value_method})",
    ]
    if audit.effect_size_h is not None:
        lines.append(f"Cohen's h: {audit.effect_size_h:+.3f}")
    if audit.mde is not None:
        lines.append(f"Minimum detectable effect at n={audit.n}: {pct(audit.mde)}")
    if audit.power_for_observed is not None:
        lines.append(f"Power for the observed effect: {pct(audit.power_for_observed, 0)}")
    lines.extend(audit.reasons)
    tables = []
    if audit.slices:
        tables.append({
            "caption": "Per-slice results",
            "headers": ["slice", "n", name_a, name_b, "winner"],
            "rows": [
                [s.name, s.n, pct(s.accuracy_a), pct(s.accuracy_b), s.winner]
                for s in audit.slices
            ],
        })
    return {
        "title": f"EvalForensics comparison: {name_a} vs {name_b}",
        "verdict": audit.verdict, "lines": lines, "tables": tables,
        "findings": audit.findings,
        "metrics": {
            "n": audit.n, "score_a": audit.score_a, "score_b": audit.score_b,
            "difference": audit.difference,
            "difference_ci": [audit.difference_ci.low, audit.difference_ci.high],
            "p_value": audit.p_value, "mde": audit.mde,
            "sample_size_needed": audit.sample_size_needed,
        },
    }
