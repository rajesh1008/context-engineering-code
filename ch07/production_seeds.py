"""Chapter 7: production v2.2 roof adherence over the same ten seeds as explore.py part A,
so the seed means for v3.0 to v3.2 have a production baseline to compare with.
Simulation outcomes from the deterministic stand-in. Writes production_seeds.txt. No API key.
Run: python3 production_seeds.py
"""
from __future__ import annotations

from pathlib import Path

from common import MODELS, ROOF, SEEDS, adh, pipe, corpus  # noqa: E402
from contextlab.instructions import V22, V32, adherence_probes  # noqa: E402

HERE = Path(__file__).resolve().parent


def main() -> None:
    roof = [d for d in adherence_probes(corpus, "precedence") if d.topic in ROOF]
    out = [f"Roof adherence ({len(roof)} probes) over seeds {SEEDS[0]}-{SEEDS[-1]}: production v2.2 and release v3.2"]
    for m in MODELS:
        for ins in (V22, V32):
            r = [adh(pipe(ins, m, s), roof) for s in SEEDS]
            out.append(f"  {ins.version} {m:<10} correct of {len(roof)}: {r}  mean {sum(r) / len(r):.1f}  "
                       f"min {min(r)} max {max(r)}")
    (HERE / "production_seeds.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
