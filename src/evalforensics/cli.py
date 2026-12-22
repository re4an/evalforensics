"""Command-line interface: evalforensics compare|judge|preference|contamination|power|demo."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .contamination import audit_contamination
from .io import SchemaError, as_binary, as_float, load_rows, optional_column, require_columns
from .judge import audit_judge_vs_human, position_bias, verbosity_bias
from .preference import PreferencePair, audit_preferences
from .report import audit_comparison, comparison_report, pct, render_report
from .stats import (
    achieved_power, expected_calibration_error, minimum_detectable_effect,
    sample_size_two_proportions,
)


def _emit(report: dict[str, Any], fmt: str, out: str | None) -> None:
    text = render_report(report, fmt)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text)


def _add_format_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--format", choices=["text", "markdown", "json"], default="text")
    parser.add_argument("--out", default=None, help="write report to this file")


def cmd_compare(args: argparse.Namespace) -> int:
    rows = load_rows(args.file)
    require_columns(rows, [args.a, args.b], "compare")
    scores_a = [as_float(r[args.a], f"column {args.a}") for r in rows]
    scores_b = [as_float(r[args.b], f"column {args.b}") for r in rows]
    slice_col = optional_column(rows, "slice", "category")
    slices = [str(r[slice_col]) for r in rows] if slice_col else None
    audit = audit_comparison(scores_a, scores_b, slices=slices, alpha=args.alpha)
    _emit(comparison_report(audit, args.a, args.b), args.format, args.out)
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    rows = load_rows(args.file)
    require_columns(rows, ["human", "judge"], "judge")
    human = [str(r["human"]).strip() for r in rows]
    judge = [str(r["judge"]).strip() for r in rows]
    audit = audit_judge_vs_human(human, judge, positive_label=args.positive_label)
    lines = [
        f"Items: {audit.n}",
        f"Raw agreement with humans: {pct(audit.agreement)} "
        f"[95% CI {pct(audit.agreement_ci.low)}-{pct(audit.agreement_ci.high)}]",
        f"Cohen's kappa (chance-corrected): {audit.kappa:.3f}",
    ]
    if audit.sensitivity is not None:
        lines.append(
            f"Sensitivity {audit.sensitivity:.3f} / specificity {audit.specificity:.3f} "
            f"(positive label: {audit.positive_label!r})"
        )
    findings = list(audit.findings)
    if optional_column(rows, "judge_original") and optional_column(rows, "judge_swapped"):
        pos = position_bias(
            [str(r["judge_original"]).strip() for r in rows],
            [str(r["judge_swapped"]).strip() for r in rows],
        )
        lines.append(
            f"Position bias: verdict flipped on {pct(pos.flip_rate)} of order swaps; "
            f"first-presented wins {pct(pos.first_position_win_rate)}"
        )
        findings.extend(pos.findings)
    if all(optional_column(rows, c) for c in ("len_a", "len_b", "judge_picked_a")):
        verb = verbosity_bias(
            [as_float(r["len_a"], "len_a") for r in rows],
            [as_float(r["len_b"], "len_b") for r in rows],
            [bool(as_binary(r["judge_picked_a"], "judge_picked_a")) for r in rows],
        )
        lines.append(
            f"Verbosity bias: length-difference correlation r={verb.correlation:.2f}; "
            f"longer response wins {pct(verb.longer_wins_rate)} of decisive pairs"
        )
        findings.extend(verb.findings)
    if optional_column(rows, "confidence"):
        probs = [as_float(r["confidence"], "confidence") for r in rows]
        correct = [1 if h == j else 0 for h, j in zip(human, judge)]
        ece, _bins = expected_calibration_error(probs, correct)
        lines.append(f"Judge confidence calibration: ECE={ece:.3f} (0 is perfect)")
        if ece > 0.1:
            findings.append(
                f"Judge confidence is miscalibrated (ECE={ece:.2f}): stated confidence "
                "does not track actual agreement with humans."
            )
    _emit({
        "title": "EvalForensics judge audit", "verdict": None, "lines": lines,
        "tables": [{
            "caption": "Confusion counts",
            "headers": ["cell", "count"],
            "rows": [[k, v] for k, v in sorted(audit.confusion.items()) if v],
        }],
        "findings": findings,
        "metrics": {"n": audit.n, "agreement": audit.agreement, "kappa": audit.kappa,
                    "sensitivity": audit.sensitivity, "specificity": audit.specificity},
    }, args.format, args.out)
    return 0


def cmd_preference(args: argparse.Namespace) -> int:
    rows = load_rows(args.file)
    require_columns(rows, ["prompt", "chosen", "rejected"], "preference")
    pairs = [
        PreferencePair(
            prompt=str(r["prompt"]), chosen=str(r["chosen"]), rejected=str(r["rejected"]),
            annotator=str(r["annotator"]) if r.get("annotator") else None,
            chosen_position=str(r["chosen_position"]) if r.get("chosen_position") else None,
            chosen_score=as_float(r["chosen_score"], "chosen_score") if r.get("chosen_score") not in (None, "") else None,
            rejected_score=as_float(r["rejected_score"], "rejected_score") if r.get("rejected_score") not in (None, "") else None,
        )
        for r in rows
    ]
    audit = audit_preferences(pairs)
    lines = [
        f"Pairs: {audit.n_pairs}",
        f"Chosen is longer in {pct(audit.chosen_longer_rate)} of decisive pairs "
        f"(mean diff {audit.mean_length_diff_chars:+.0f} chars, Cohen's d={audit.length_effect_size:.2f})",
        f"Exact duplicate prompts: {audit.exact_duplicate_prompts}; "
        f"exact duplicate pairs: {audit.exact_duplicate_pairs}; "
        f"near-duplicate pairs: {audit.near_duplicate_pairs}",
        f"Empty/trivial response rate: {pct(audit.empty_or_trivial_rate)}",
        f"Intransitive 3-cycles: {audit.preference_cycles_3}",
    ]
    if audit.chosen_position_a_rate is not None:
        lines.append(f"Chosen presented first (A): {pct(audit.chosen_position_a_rate)}")
    if audit.annotator_kappa is not None:
        lines.append(f"Annotator agreement kappa: {audit.annotator_kappa:.3f}")
    if audit.margin_summary:
        lines.append(
            f"Score margin mean {audit.margin_summary['mean']:.3f}, "
            f"negative-margin rate {pct(audit.margin_summary['negative_margin_rate'])}"
        )
    _emit({
        "title": "EvalForensics preference audit", "verdict": None, "lines": lines,
        "tables": [], "findings": audit.findings,
        "metrics": {
            "n_pairs": audit.n_pairs, "chosen_longer_rate": audit.chosen_longer_rate,
            "length_effect_size": audit.length_effect_size,
            "exact_duplicate_pairs": audit.exact_duplicate_pairs,
            "near_duplicate_pairs": audit.near_duplicate_pairs,
            "preference_cycles_3": audit.preference_cycles_3,
        },
    }, args.format, args.out)
    return 0


def cmd_contamination(args: argparse.Namespace) -> int:
    test_rows = load_rows(args.test)
    corpus_rows = load_rows(args.corpus)
    require_columns(test_rows, ["text"], "contamination --test")
    require_columns(corpus_rows, ["text"], "contamination --corpus")
    audit = audit_contamination(
        [str(r["text"]) for r in test_rows], [str(r["text"]) for r in corpus_rows],
        ngram_size=args.ngram,
    )
    flagged = [i for i in audit.items if i.flagged]
    _emit({
        "title": "EvalForensics contamination audit", "verdict": None,
        "lines": [
            f"Test items: {audit.n_test}; reference corpus documents: {audit.n_corpus}; "
            f"n-gram size: {audit.ngram_size}",
            f"Exact-match rate: {pct(audit.exact_match_rate)}",
            f"Flagged rate: {pct(audit.flagged_rate)}",
            f"Mean {audit.ngram_size}-gram overlap: {pct(audit.mean_ngram_overlap)}",
        ],
        "tables": [{
            "caption": "Flagged test items",
            "headers": ["index", "exact", "n-gram overlap", "max Jaccard"],
            "rows": [[i.index, i.exact_match, f"{i.max_ngram_overlap:.2f}", f"{i.max_jaccard:.2f}"]
                     for i in flagged],
        }] if flagged else [],
        "findings": audit.findings,
        "metrics": {"exact_match_rate": audit.exact_match_rate, "flagged_rate": audit.flagged_rate},
    }, args.format, args.out)
    return 0


def cmd_power(args: argparse.Namespace) -> int:
    n_needed = sample_size_two_proportions(args.baseline, args.effect, args.alpha, args.power)
    lines = [
        f"Baseline {pct(args.baseline)}, effect {args.effect:+.3f}, "
        f"alpha {args.alpha}, target power {pct(args.power, 0)}",
        f"Required sample size: n={n_needed} per model (normal approximation)",
    ]
    if args.n:
        lines.append(
            f"At n={args.n}: power for this effect is "
            f"{pct(achieved_power(args.baseline, args.effect, args.n, args.alpha), 0)}; "
            f"minimum detectable effect is {pct(minimum_detectable_effect(args.baseline, args.n, args.alpha, args.power))}"
        )
    _emit({"title": "EvalForensics power analysis", "verdict": None,
           "lines": lines, "tables": [], "findings": [],
           "metrics": {"sample_size_needed": n_needed}}, args.format, args.out)
    return 0


def _find_examples() -> Path | None:
    candidates = [
        Path.cwd() / "examples",
        Path(__file__).resolve().parents[2] / "examples",
    ]
    for candidate in candidates:
        if (candidate / "compare.csv").exists():
            return candidate
    return None


def cmd_demo(args: argparse.Namespace) -> int:
    examples = _find_examples()
    if examples is None:
        print("demo: bundled examples/ not found; run from the repository root",
              file=sys.stderr)
        return 2
    print("EvalForensics demo — synthetic data with planted flaws (see examples/README.md)\n")
    for argv in [
        ["compare", str(examples / "compare.csv"), "--a", "model_a", "--b", "model_b"],
        ["judge", str(examples / "judge.csv"), "--positive-label", "pass"],
        ["preference", str(examples / "preference.jsonl")],
        ["contamination", "--test", str(examples / "contamination_test.jsonl"),
         "--corpus", str(examples / "contamination_corpus.jsonl")],
        ["power", "--baseline", "0.80", "--effect", "0.03", "--n", "200"],
    ]:
        print("\n" + "#" * 72)
        print("$ evalforensics " + " ".join(argv))
        print("#" * 72)
        main(argv)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalforensics",
        description="Audit LLM evaluations and preference datasets before trusting a score.",
    )
    parser.add_argument("--version", action="version", version=f"evalforensics {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("compare", help="audit a paired model comparison")
    p.add_argument("file")
    p.add_argument("--a", default="model_a", help="column for model A")
    p.add_argument("--b", default="model_b", help="column for model B")
    p.add_argument("--alpha", type=float, default=0.05)
    _add_format_args(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("judge", help="audit an LLM judge against human labels")
    p.add_argument("file")
    p.add_argument("--positive-label", default=None)
    _add_format_args(p)
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("preference", help="audit a preference/RLHF dataset")
    p.add_argument("file")
    _add_format_args(p)
    p.set_defaults(func=cmd_preference)

    p = sub.add_parser("contamination", help="screen test items against a corpus")
    p.add_argument("--test", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--ngram", type=int, default=8)
    _add_format_args(p)
    p.set_defaults(func=cmd_contamination)

    p = sub.add_parser("power", help="sample size / power for a claimed effect")
    p.add_argument("--baseline", type=float, required=True)
    p.add_argument("--effect", type=float, required=True)
    p.add_argument("--n", type=int, default=None, help="also report power/MDE at this n")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--power", type=float, default=0.80)
    _add_format_args(p)
    p.set_defaults(func=cmd_power)

    p = sub.add_parser("demo", help="run the bundled synthetic examples end-to-end")
    p.set_defaults(func=cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except SchemaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
