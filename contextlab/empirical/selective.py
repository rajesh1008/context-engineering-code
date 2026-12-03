"""Calibration and selective prediction for confidence scores (standard library only).

A confidence score can be good at ranking (high AUROC) and still not be a probability:
a field scored 0.9 may be right 99% of the time. These functions keep the two questions
apart. ece() and brier() ask whether the score means what it says; risk_coverage() and
aurc() ask what error the system accepts at each share of items it handles without a
person; isotonic() maps a ranking score to a calibrated probability, fitted on one split
and applied to another.
"""
from __future__ import annotations

from bisect import bisect_right


def brier(probs, correct) -> float:
    """Mean squared gap between the stated probability of being right and the outcome."""
    return sum((p - c) ** 2 for p, c in zip(probs, correct)) / len(probs)


def reliability(probs, correct, bins: int = 10) -> list[tuple[float, float, float, int]]:
    """Equal-width bins: (lower edge, mean stated, observed accuracy, count), empty bins omitted."""
    acc = [[0.0, 0, 0] for _ in range(bins)]
    for p, c in zip(probs, correct):
        b = min(bins - 1, int(p * bins))
        acc[b][0] += p; acc[b][1] += int(c); acc[b][2] += 1
    return [(i / bins, s / n, k / n, n) for i, (s, k, n) in enumerate(acc) if n]


def ece(probs, correct, bins: int = 10) -> float:
    """Expected calibration error: count-weighted |accuracy - mean confidence| over bins."""
    n = len(probs)
    return sum(m * abs(a - s) for _, s, a, m in reliability(probs, correct, bins)) / n


def risk_coverage(scores, correct) -> list[tuple[float, float, float]]:
    """Accept items from the highest score down. Each point: (coverage, selective risk,
    threshold), where risk is the error rate among the accepted items. Ties are accepted
    together, so every point is reachable by a threshold."""
    order = sorted(zip(scores, correct), key=lambda x: -x[0])
    n, out, wrong, i = len(order), [], 0, 0
    while i < n:
        s = order[i][0]
        while i < n and order[i][0] == s:
            wrong += not order[i][1]; i += 1
        out.append((i / n, wrong / i, s))
    return out


def aurc(scores, correct) -> float:
    """Area under the risk-coverage curve (step integration); lower is better."""
    pts, prev, area = risk_coverage(scores, correct), 0.0, 0.0
    for cov, risk, _ in pts:
        area += (cov - prev) * risk; prev = cov
    return area


def risk_at(scores, correct, coverage: float) -> tuple[float, float, float]:
    """Selective risk at the smallest reachable coverage >= the target: (coverage, risk, threshold)."""
    for pt in risk_coverage(scores, correct):
        if pt[0] >= coverage - 1e-12:
            return pt
    return risk_coverage(scores, correct)[-1]


def isotonic(scores, correct):
    """Pool-adjacent-violators fit of P(correct | score), non-decreasing in score.
    Returns a function score -> probability (step function, constant beyond the ends)."""
    pts = sorted(zip(scores, correct))
    blocks = []  # [sum correct, count, max score]
    for s, c in pts:
        blocks.append([float(c), 1, s])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            k, m, hi = blocks.pop()
            blocks[-1][0] += k; blocks[-1][1] += m; blocks[-1][2] = hi
    edges = [b[2] for b in blocks]
    vals = [b[0] / b[1] for b in blocks]

    def f(x: float) -> float:
        i = bisect_right(edges, x)
        if i > 0 and edges[i - 1] == x:
            i -= 1
        return vals[min(i, len(vals) - 1)]
    return f
