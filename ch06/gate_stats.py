"""Chapter 6: what the release gate's thresholds can and cannot detect.

Part A pairs every determination under production v2.2 and each candidate, counts the
discordant pairs (newly wrong, newly right), and reports the exact McNemar p-value with
Holm's correction across the comparisons in one release decision. The outcomes are from
the deterministic stand-in models (simulation); the tests are exact arithmetic on them.

Part B is hypothetical: if a candidate breaks each claim independently with probability
pi and fixes none, how often does the gate (rise > 1 point on 200, > 2 points on 66)
block it? Binomial tail, no simulation.

Writes gate_stats.txt and gate_stats.csv. Deterministic; no API key. Run: python3 gate_stats.py
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from standin import CORPUS, PipelineConfig, run_set  # noqa: E402
from contextlab.instructions import V21, V22, V23, V23B  # noqa: E402
from contextlab.empirical.stats import holm, mcnemar_exact  # noqa: E402

GATE_EVAL, GATE_HARD = 1.0, 2.0


def paired(base, cand, model, dets, **kw):
    a = {t.det.determination_id: t.wrong for t in run_set(PipelineConfig(model=model, instructions=base, **kw), dets)}
    b = {t.det.determination_id: t.wrong for t in run_set(PipelineConfig(model=model, instructions=cand, **kw), dets)}
    newly_wrong = sorted(i for i in a if b[i] and not a[i])
    newly_right = sorted(i for i in a if a[i] and not b[i])
    return dict(n=len(a), base=sum(a.values()), cand=sum(b.values()), newly_wrong=newly_wrong, newly_right=newly_right)


def smallest_blocked(n: int, points: float) -> int:
    """Smallest net count of newly wrong claims whose rise exceeds the threshold."""
    k = 0
    while 100.0 * k / n <= points + 1e-9:
        k += 1
    return k


def smallest_significant(alpha: float = 0.05) -> int:
    """Smallest b with c = 0 for which the two-sided exact McNemar test rejects."""
    b = 1
    while mcnemar_exact(b, 0) > alpha:
        b += 1
    return b


def tail(n: int, p: float, k: int) -> float:
    """P(Binomial(n, p) >= k)."""
    return 1.0 - sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k))


def main() -> None:
    out, rows = [], []
    out.append("A. Paired release comparisons against production v2.2 (simulation outcomes, exact tests)")
    out.append("candidate         model      set        n  base  cand  newly wrong  newly right  exact p   gate")
    cases = [
        ("v2.3", V23, {}, "eval", CORPUS.eval), ("v2.3", V23, {}, "hold-out", CORPUS.hard()),
        ("v2.3b", V23B, {}, "eval", CORPUS.eval), ("v2.3b", V23B, {}, "hold-out", CORPUS.hard()),
        ("v2.3b filter off", V23B, {"policy_filter": False}, "eval", CORPUS.eval),
        ("v2.1", V21, {}, "eval", CORPUS.eval),
    ]
    for label, cand, kw, setname, dets in cases:
        for model in ("sim-large", "sim-small"):
            base_kw = kw
            r = paired(V22, cand, model, dets, **base_kw)
            b, c = len(r["newly_wrong"]), len(r["newly_right"])
            pval = mcnemar_exact(b, c)
            rise = 100.0 * (r["cand"] - r["base"]) / r["n"]
            thr = GATE_EVAL if setname == "eval" else GATE_HARD
            verdict = "BLOCK" if rise > thr + 1e-9 else "pass"
            rows.append(dict(candidate=label, model=model, set=setname, n=r["n"], base_wrong=r["base"],
                             cand_wrong=r["cand"], newly_wrong=b, newly_right=c, mcnemar_p=round(pval, 6),
                             gate=verdict, newly_wrong_ids=" ".join(r["newly_wrong"]),
                             newly_right_ids=" ".join(r["newly_right"])))
            out.append(f"{label:<17} {model:<10} {setname:<8} {r['n']:4d}  {r['base']:4d}  {r['cand']:4d}  "
                       f"{b:11d}  {c:11d}  {pval:7.4f}   {verdict}")
    v23 = [r for r in rows if r["candidate"] == "v2.3"]
    rej = holm([r["mcnemar_p"] for r in v23])
    out.append("")
    out.append("Holm correction across the four v2.3 comparisons in one release decision (alpha 0.05):")
    for r, x in zip(v23, rej):
        out.append(f"  {r['model']:<10} {r['set']:<8} p {r['mcnemar_p']:.4f}  {'reject no-change' if x else 'cannot reject'}")
    out.append("")
    out.append("Thresholds in claims:")
    out.append(f"  evaluation set (200): the gate blocks at a net rise of {smallest_blocked(200, GATE_EVAL)} claims")
    out.append(f"  hold-out (66): the gate blocks at a net rise of {smallest_blocked(66, GATE_HARD)} claims")
    out.append(f"  exact McNemar with no newly right claims rejects at {smallest_significant()} newly wrong "
               f"(p = {mcnemar_exact(smallest_significant(), 0):.4f}; {smallest_significant() - 1} give "
               f"p = {mcnemar_exact(smallest_significant() - 1, 0):.4f})")
    out.append("Fingerprints: " + ", ".join(f"{v.version} {v.fingerprint()}" for v in (V21, V22, V23, V23B)))
    out.append("")
    out.append("B. Hypothetical sensitivity: candidate breaks each claim with probability pi, fixes none")
    out.append("   pi    expected newly wrong (200 / 66)   P(block on eval)   P(block on hold-out)   P(block on either)")
    kE, kH = smallest_blocked(200, GATE_EVAL), smallest_blocked(66, GATE_HARD)
    for pi in (0.005, 0.01, 0.02, 0.03, 0.05):
        pe, ph = tail(200, pi, kE), tail(66, pi, kH)
        either = 1 - (1 - pe) * (1 - ph)
        out.append(f"  {pi:5.3f}   {200 * pi:5.1f} / {66 * pi:4.2f}                  {pe:6.3f}             {ph:6.3f}"
                   f"                {either:6.3f}")
    out.append("independence assumed between the two sets; the binomial model is hypothetical, not measured")
    (HERE / "gate_stats.txt").write_text("\n".join(out) + "\n")
    with open(HERE / "gate_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("\n".join(out))


if __name__ == "__main__":
    main()
