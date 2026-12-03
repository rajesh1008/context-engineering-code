"""Chapter 11, Section 11.5: calibration and the risk-coverage curve for the three
confidence signals of section 4 of the lab (critical fields, 300 lab documents).

AUROC asks whether a signal ranks wrong fields below right ones. It does not ask whether
the number means what it says (calibration: ECE, Brier), nor what error rate the gate
accepts when it lets a given share of fields through without a person (selective risk
at a coverage; AURC). The composite gate score is a ranking score, not a probability;
isotonic regression fitted on the odd-numbered documents and applied to the even ones
turns it into one, without changing its ranking.

Stand-in pipelines (simulation): the exact numbers belong to the stand-ins.
Writes out/selective.txt and out/risk_coverage.csv. Run: python3 selective.py
"""
from __future__ import annotations

import csv
import os
import random

import lab
from lab import FAMILIES, LAYOUTS, OUT, build, extract, make_truth
from contextlab.docgate import auroc, field_correct
from contextlab.empirical.selective import aurc, brier, ece, isotonic, reliability, risk_at, risk_coverage
from contextlab.empirical.stats import wilson


def signals():
    truths = [make_truth(i, random.Random(f"lab-{i}"), layout=LAYOUTS[(i - 1) % 20]) for i in range(1, 301)]
    out = {}
    for label, pipe in (("vision verbalised", "vision"), ("vision_ocr first-token", "vision_ocr")):
        rows = []
        for t in truths:
            for f in extract(t, pipe, random.Random(f"conf-{pipe}-{t.doc_id}")):
                if f.critical and f.conf is not None:
                    rows.append((t.doc_id, f.conf, field_correct(f)))
        out[label] = rows
    rows = []
    for t in truths:
        t.quality.pages_found = t.pages
        doc, _, _ = build(t, random.Random(f"main-build-{t.doc_id}"))
        for f in doc.fields:
            if f.critical and f.score is not None:
                rows.append((t.doc_id, f.score, field_correct(f)))
    out["composite gate score"] = rows
    return out


def doc_no(doc_id: str) -> int:
    return int(doc_id.split("-")[1])


def main(say=print):
    lines = []
    p = lambda s="": (lines.append(s), say(s))
    sig = signals()
    p("A. Ranking, calibration and selective risk (critical fields, 300 lab documents; simulation)")
    p("signal                    fields  wrong  AUROC  Brier    ECE   AURC   risk@95%  risk@90%  risk@80%")
    curves = []
    for label, rows in sig.items():
        s = [r[1] for r in rows]; c = [r[2] for r in rows]
        rk = [risk_at(s, c, q) for q in (0.95, 0.90, 0.80)]
        p(f"{label:24s} {len(s):6d} {c.count(False):6d}  {auroc(s, c):.3f}  {brier(s, c):.4f}  {ece(s, c):.3f}  "
          f"{aurc(s, c):.4f}   " + "  ".join(f"{100 * r[1]:6.2f}%" for r in rk))
        for cov, risk, th in risk_coverage(s, c):
            curves.append(dict(signal=label, coverage=round(cov, 5), risk=round(risk, 6), threshold=th))
    p("")
    rows = sig["composite gate score"]
    fit = [r for r in rows if doc_no(r[0]) % 2 == 1]
    test = [r for r in rows if doc_no(r[0]) % 2 == 0]
    f = isotonic([r[1] for r in fit], [r[2] for r in fit])
    s_raw = [r[1] for r in test]; c = [r[2] for r in test]
    s_cal = [f(x) for x in s_raw]
    p("B. Composite score on the even-numbered documents: raw, and isotonic-calibrated on the odd-numbered")
    p(f"  test fields {len(c)}, wrong {c.count(False)}")
    p(f"  raw         ECE {ece(s_raw, c):.3f}  Brier {brier(s_raw, c):.4f}  AUROC {auroc(s_raw, c):.3f}")
    p(f"  calibrated  ECE {ece(s_cal, c):.3f}  Brier {brier(s_cal, c):.4f}  AUROC {auroc(s_cal, c):.3f}  "
      "(isotonic is monotone: the ranking is kept up to ties)")
    p("  reliability, raw score (bins with at least 5 fields):")
    p("    bin    mean stated  observed right  fields")
    for lo, ms, acc, n in reliability(s_raw, c):
        if n >= 5:
            p(f"    {lo:.1f}       {ms:.3f}          {acc:.3f}      {n:4d}")
    p("")
    p("C. The gate's field threshold (0.67) as an operating point on the composite curve (all 300 documents)")
    s = [r[1] for r in rows]; c = [r[2] for r in rows]
    acc = [(x, y) for x, y in zip(s, c) if x >= 0.67]
    k = sum(not y for _, y in acc)
    lo, hi = wilson(k, len(acc))
    p(f"  fields at or above 0.67: {len(acc)} of {len(s)} (coverage {100 * len(acc) / len(s):.1f}%); "
      f"wrong among them {k} (selective risk {100 * k / len(acc):.2f}%, 95% Wilson {100 * lo:.2f}% to {100 * hi:.2f}%)")
    p(f"  wrong fields below 0.67, sent to a person: {c.count(False) - k} of {c.count(False)}")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "risk_coverage.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["signal", "coverage", "risk", "threshold"]); w.writeheader(); w.writerows(curves)
    open(os.path.join(OUT, "selective.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
