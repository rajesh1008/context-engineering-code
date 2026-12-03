"""Counts quoted in Chapter 32 that the lab tables do not print, recomputed from the lab's objects.

Run from this directory: python checks.py. Writes out/checks.txt.
"""
from __future__ import annotations

import os
import statistics as st
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from contextlab import budgeter as B  # noqa: E402
import lakeshore32 as L  # noqa: E402
import lab  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
T = L.TODAY


def lines() -> list[str]:
    out = []
    full = L.full_mix()
    raw = lambda c: B.score(c, T)
    for name, fn in (("greedy", lambda d, b: (B.greedy_density(d.cands, b, raw, 0.10), B.cost_flat)),
                     ("knapsack", lambda d, b: (B.knapsack(d.cands, b, raw, 0.10), B.cost_flat))):
        r = lab.evaluate(full, fn, 1500)
        out.append(f"{name} on raw scores at 1,500: wrong {r['wrong']}/1,000")
    reasons, over_target, with_fill, look_tok = Counter(), 0, 0, []
    bud = B.Budgeter(budget=1000, floor=0.60)
    for d in full:
        packet, trace = bud.pack(d.cands)
        reasons.update(why for _, why in trace)
        fixed = [s for s in packet if any(sid == s.span_id and why in ("pinned", "document slot")
                                           for sid, why in trace)]
        over_target += B.cost_hier(fixed) > 1000
        with_fill += any(why == "value per token" for _, why in trace)
        look_tok.append(sum(s.tokens + B.HANDLE for s in packet if s.span_id in d.lookalikes))
    out.append("trace reasons on the full mix: " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())))
    out.append(f"pins and document slots alone above the 1,000-token target: {over_target}/1,000")
    out.append(f"packets with a value-per-token addition: {with_fill}")
    out.append(f"lookalike endorsements per packet, tokens with handles, before document headers (mean): {st.mean(look_tok):.0f}")
    d = full[0]
    packet, _ = bud.pack(d.cands)
    lk = [s for s in packet if s.span_id in d.lookalikes]
    out.append(f"{d.det_id}: {len(packet)} spans, {B.cost_hier(packet)} tokens of evidence; "
               f"{len(lk)} lookalike endorsements, {sum(s.tokens + B.HANDLE for s in lk)} tokens before document headers")
    out.append(f"mean evidence tokens on the full mix: {st.mean(B.cost_hier(bud.pack(x.cands)[0]) for x in full):.0f}")
    return out


if __name__ == "__main__":
    text = "\n".join(lines()) + "\n"
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    with open(os.path.join(HERE, "out", "checks.txt"), "w") as f:
        f.write(text)
    print(text, end="")
