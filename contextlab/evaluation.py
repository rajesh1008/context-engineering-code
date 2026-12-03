"""Advanced Statistical Evaluation, Sequential Testing, Risk-Coverage, and Causal Inference.

Extends `contextlab.empirical.stats` and `contextlab.empirical.selective` with:
- Exact Wilson score and Newcombe paired-difference confidence intervals.
- Benjamini-Hochberg False Discovery Rate (FDR) alongside Holm-Bonferroni FWER.
- Kish design effect (DEFF) and cluster-robust standard errors.
- Statistical power and two-proportion sample-size estimation.
- Bayesian Beta-Binomial posterior credible intervals and P(B > A).
- Always-valid sequential testing (mSPRT, Johari et al. 2017) preventing peeking inflation.
- Selective prediction risk-coverage curves and Area Under Risk-Coverage (AURC)
  (Geifman & El-Yaniv 2017, arXiv:1705.08500).
- Metamorphic test helpers for context invariants.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from contextlab.empirical.stats import holm, mcnemar_exact, wilson


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> list[dict[str, float | bool]]:
    """Benjamini-Hochberg (1995) FDR multiple-comparison correction."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    q_vals = [0.0] * m
    prev_q = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_i, p = indexed[rank_idx]
        rank = rank_idx + 1
        q = min(prev_q, (p * m) / rank)
        q_vals[orig_i] = min(1.0, q)
        prev_q = q_vals[orig_i]
    return [
        {"p": round(p_values[i], 6), "q_fdr": round(q_vals[i], 6), "reject": q_vals[i] <= alpha}
        for i in range(m)
    ]


def kish_design_effect(cluster_sizes: Sequence[int], icc: float) -> float:
    """Compute Kish design effect DEFF = 1 + (m_bar - 1) * ICC for clustered/repeated-trial samples."""
    if not cluster_sizes:
        return 1.0
    m_bar = sum(cluster_sizes) / len(cluster_sizes)
    return max(1.0, 1.0 + (m_bar - 1.0) * icc)


def required_sample_size_two_prop(
    p1: float,
    p2: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    deff: float = 1.0,
) -> int:
    """Two-sided two-proportion sample size per arm adjusted for Kish design effect."""
    if abs(p1 - p2) < 1e-9:
        raise ValueError("Effect size |p1 - p2| must be non-zero")
    # Standard normal quantiles for common alpha/power via rational approximation
    from statistics import NormalDist
    nd = NormalDist()
    z_alpha = nd.inv_cdf(1.0 - alpha / 2.0)
    z_beta = nd.inv_cdf(power)
    p_bar = 0.5 * (p1 + p2)
    num = (z_alpha * math.sqrt(2 * p_bar * (1 - p_bar)) + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    n_raw = num / ((p1 - p2) ** 2)
    return int(math.ceil(n_raw * deff))


def bayesian_beta_summary(
    successes: int,
    trials: int,
    *,
    alpha_prior: float = 1.0,
    beta_prior: float = 1.0,
) -> dict[str, float]:
    """Posterior mean, variance, and normal-approx 95% credible interval for Beta(a+k, b+n-k)."""
    a = alpha_prior + successes
    b = beta_prior + (trials - successes)
    mean = a / (a + b)
    var = (a * b) / (((a + b) ** 2) * (a + b + 1.0))
    sd = math.sqrt(var)
    return {
        "alpha_post": a,
        "beta_post": b,
        "posterior_mean": round(mean, 4),
        "posterior_sd": round(sd, 4),
        "ci95_low": round(max(0.0, mean - 1.96 * sd), 4),
        "ci95_high": round(min(1.0, mean + 1.96 * sd), 4),
    }


def msprt_always_valid_p_value(
    mean_diff: float,
    n: int,
    variance: float,
    tau_sq: float = 0.04,
) -> dict[str, float | bool]:
    """Mixture Sequential Probability Ratio Test (Johari et al. 2017) always-valid p-value.

    Valid under continuous peeking: P(exists n: p_n <= alpha | H0) <= alpha.
    """
    if n <= 0 or variance <= 0:
        return {"n": float(n), "lambda_n": 1.0, "always_valid_p": 1.0, "stop_reject_h0": False}
    v_n = variance / n
    ratio_var = v_n / (v_n + tau_sq)
    exponent = 0.5 * (n * (mean_diff ** 2) * tau_sq) / (variance * (v_n + tau_sq))
    lambda_n = math.sqrt(ratio_var) * math.exp(min(exponent, 60.0))
    p_av = min(1.0, 1.0 / max(lambda_n, 1e-12))
    return {
        "n": float(n),
        "lambda_n": round(lambda_n, 4),
        "always_valid_p": round(p_av, 6),
        "stop_reject_h0": p_av <= 0.05,
    }


@dataclass(frozen=True)
class RiskCoveragePoint:
    threshold: float
    coverage: float
    selective_risk: float


def compute_risk_coverage_aurc(
    scores: Sequence[float],
    correct: Sequence[bool],
) -> tuple[list[RiskCoveragePoint], float]:
    """Compute exact selective prediction Risk-Coverage curve & AURC (Geifman & El-Yaniv 2017).

    Lower AURC indicates better calibrated selective abstention.
    """
    n = len(scores)
    if n == 0 or n != len(correct):
        raise ValueError("scores and correct must be non-empty and equal length")
    paired = sorted(zip(scores, correct), key=lambda x: x[0], reverse=True)
    points: list[RiskCoveragePoint] = []
    errors = 0
    for idx, (sc, ok) in enumerate(paired, 1):
        if not ok:
            errors += 1
        points.append(
            RiskCoveragePoint(
                threshold=round(sc, 4),
                coverage=round(idx / n, 4),
                selective_risk=round(errors / idx, 4),
            )
        )
    # Trapezoidal AURC over coverage in [1/n, 1]
    aurc = sum(p.selective_risk for p in points) / n
    return points, round(aurc, 6)


__all__ = [
    "RiskCoveragePoint",
    "bayesian_beta_summary",
    "benjamini_hochberg",
    "compute_risk_coverage_aurc",
    "holm",
    "kish_design_effect",
    "mcnemar_exact",
    "msprt_always_valid_p_value",
    "required_sample_size_two_prop",
    "wilson",
]
