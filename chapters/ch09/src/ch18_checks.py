"""Chapter 18 checks for figures the chapter states that lab.py does not print.

1. Section 18.2: for the 160 hard claims, the bulletin and endorsement results in the top
   ten for the raw and rewritten questions (no authority filter), and the recall of
   governing endorsements when the "wbu" glossary entry is removed from the rewrite.
2. Section 18.4: latency recomputed from the same traces if a round's lookups and their
   sub-agent reads run concurrently (one read and one tool call charged per round).
3. Sections 18.5 and 18.8: the hard claims router v1 leaves wrong that v2 fixes, and the
   graph-routed claim in the 1,000 mix that router v2 leaves wrong but the loop fixes.
Run from ch18/:  PYTHONPATH=.. python3 checks.py   (writes out/checks.txt)
"""
import os
import statistics as st
from collections import Counter

import corpus18 as C
import model18 as M
from contextlab.agentic import route

HARD = C.claims(M.CORPUS, 160, True, 181)


def kinds(qf):
    k = Counter()
    for c in HARD:
        for h in M.search(qf(c), c, 10, authority=False):
            k[M.CORPUS[h].kind] += 1
    return k


def recall(qf):
    rec = []
    for c in HARD:
        got = set(M.search(qf(c), c, 10, authority=False))
        ends = {r for r in c.required if r.startswith("LK-")}
        rec.append(len(ends & got) / len(ends))
    return st.mean(rec)


def main(out_dir=None):
    out = []
    raw, rw = kinds(lambda c: c.question), kinds(lambda c: M.rewrite(c.question))
    out.append(f"top-10 results by kind, raw question:  bulletin {raw['bulletin']}, endorsement {raw['endorsement']}")
    out.append(f"top-10 results by kind, rewritten:     bulletin {rw['bulletin']}, endorsement {rw['endorsement']}")
    saved = C.SHORTHAND.pop("wbu")
    try:
        out.append(f"recall of governing endorsements, rewritten without the 'wbu' entry: {recall(lambda c: M.rewrite(c.question)):.3f}")
    finally:
        C.SHORTHAND["wbu"] = saved
    out.append(f"recall of governing endorsements, rewritten with it: {recall(lambda c: M.rewrite(c.question)):.3f}")
    rows = M.evaluate(HARD, "agentic")
    def pct(lat):
        lat = sorted(lat)
        return lat[len(lat) // 2], lat[int(len(lat) * 0.95)]
    seq = pct([1.4 * tr.model_calls + 0.25 * tr.calls for _, tr, _ in rows])
    def conc(tr):
        looked = len({r for r, *_ in tr.log})          # rounds that made at least one lookup
        return 1.4 * (1 + tr.rounds + looked) + 0.25 * looked
    par = pct([conc(tr) for _, tr, _ in rows])
    out.append(f"loop latency, hard claims, sequential: p50 {seq[0]:.2f}s p95 {seq[1]:.2f}s")
    out.append(f"loop latency, hard claims, concurrent lookups within a round: p50 {par[0]:.2f}s p95 {par[1]:.2f}s")
    out.append(f"mean model calls {st.mean(tr.model_calls for _, tr, _ in rows):.2f}, "
               f"tool calls {st.mean(tr.calls for _, tr, _ in rows):.2f}, rounds {st.mean(tr.rounds for _, tr, _ in rows):.4f}")

    def feats(c, edges=False):
        onward = sum(1 for f in c.cause_codes for t, _ in C.REFS[f] if t in c.policy.schedule)
        f = {"perils": len(c.cause_codes), "onward_refs": onward}
        if edges:
            f["untrusted_edge"] = any((a, t) in M.QUARANTINED for a in c.cause_codes
                                      for t, _ in C.REFS[a] if t in c.policy.schedule)
        return f

    def routed(S, edges):
        return [M.evaluate([c], "agentic" if route(feats(c, edges)).name == "agentic" else "graph")[0]
                for c in S]
    v1, v2 = routed(HARD, False), routed(HARD, True)
    for (c, _, a), (_, _, b) in zip(v1, v2):
        if a["wrong"] and not b["wrong"]:
            out.append(f"v1 wrong, v2 right: {c.cid} state {c.policy.state} entries {c.entries} cause codes {c.cause_codes} "
                       f"untrusted edge {feats(c, True)['untrusted_edge']}")
    MIX = C.claims(M.CORPUS, 65, True, 1000)
    r2, lp = routed(MIX, True), M.evaluate(MIX, "agentic")
    for (c, _, a), (_, _, b) in zip(r2, lp):
        if a["wrong"] and not b["wrong"]:
            miss = sorted(a["missing"])
            dated = miss
            out.append(f"mix: routed v2 wrong, loop right: {c.cid} state {c.policy.state} "
                       f"perils {c.cause_codes} missing {dated} (bulletin ids end in issue year-month; graph built {C.GRAPH_BUILT})")
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "checks.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
