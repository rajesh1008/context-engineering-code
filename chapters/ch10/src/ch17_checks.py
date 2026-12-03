"""Chapter 17 checks for figures the lab does not print.

Times one graph walk and one hybrid answer, shows which LM-HO 2311 / HO 04 95 edges
are live on a 2023 and a 2025 date of loss, and lists what changes in validation
when the confidence threshold is lowered from 0.7 to 0.6.
Run from the repository root:  python3 ch17/checks.py   (writes ch17/out/checks.txt)
Timings depend on the machine; the other lines are deterministic.
"""
import importlib.util, os, sys, time
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "ch15"), HERE]
_spec = importlib.util.spec_from_file_location("lab17", os.path.join(HERE, "lab.py"))
lab = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(lab)
from contextlab.graph import validate
from corpus17 import multi_hop, sim_extract


def main(n_walk=2000, n_rounds=20):
    sp, pol, idx = lab.setup()
    _, _, g, _ = lab.build(pol, sp)
    out = []
    t = time.perf_counter()
    for _ in range(n_walk):
        g.walk({"clause:mould"}, date(2025, 7, 29), 2)
    out.append(f"walk, 2 hops from clause:mould: {(time.perf_counter() - t) / n_walk * 1000:.3f} ms (mean of {n_walk})")
    R, hard = lab.Runner(sp, pol, idx, g), multi_hop()
    t = time.perf_counter()
    for _ in range(n_rounds):
        for q in hard:
            R.hybrid(q)
    out.append(f"hybrid answer, retrieval included: {(time.perf_counter() - t) / (n_rounds * len(hard)) * 1000:.3f} ms (mean over the hard set x {n_rounds})")
    w = g.walk({"clause:mould"}, date(2025, 7, 29), 2)
    out.append(f"walk depths: LM-HO 2311={w.get('LM-HO 2311')}, HO 04 95={w.get('HO 04 95')}")
    for d in (date(2023, 7, 29), date(2025, 7, 29)):
        live = sorted(e[1] + " (" + e[3] + ")" for e in g.edges({"LM-HO 2311", "HO 04 95"}, d)
                      if {e[0], e[2]} == {"LM-HO 2311", "HO 04 95"})
        out.append(f"live LM-HO 2311 / HO 04 95 edges on {d}: {', '.join(live)}")
    c = sim_extract(sp)
    a, b = validate(c, pol), validate(c, pol, threshold=0.6)
    changed = [f"{x.c.src} {x.c.rel} {x.c.dst}: {x.status} -> {y.status}" for x, y in zip(a, b) if x.status != y.status]
    out.append("threshold 0.6 instead of 0.7 changes: " + ("; ".join(changed) or "nothing"))
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    open(os.path.join(HERE, "out", "checks.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
