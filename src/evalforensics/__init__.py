"""EvalForensics: audit LLM evaluations before trusting a score.

Your benchmark score is a claim. Audit the evidence.
"""
from .contamination import audit_contamination
from .judge import (
    audit_judge_vs_human, cohens_kappa, fleiss_kappa, krippendorff_alpha_nominal,
    position_bias, rogan_gladen_correction, verbosity_bias,
)
from .preference import PreferencePair, audit_preferences
from .report import audit_comparison
from .stats import (
    clopper_pearson_interval, holm_bonferroni, mcnemar_exact, newcombe_interval,
    paired_bootstrap_ci, pass_at_k, pass_pow_k, sample_size_two_proportions,
    wilson_interval,
)

__version__ = "0.1.0"

__all__ = [
    "__version__", "audit_comparison", "audit_contamination", "audit_judge_vs_human",
    "audit_preferences", "clopper_pearson_interval", "cohens_kappa", "fleiss_kappa",
    "holm_bonferroni", "krippendorff_alpha_nominal", "mcnemar_exact",
    "newcombe_interval", "paired_bootstrap_ci", "pass_at_k", "pass_pow_k",
    "position_bias", "PreferencePair", "rogan_gladen_correction",
    "sample_size_two_proportions", "verbosity_bias", "wilson_interval",
]
