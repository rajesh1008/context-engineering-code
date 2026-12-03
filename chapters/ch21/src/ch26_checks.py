"""Derived numbers quoted in Chapter 26, recomputed from the lab's own objects.

Run from this directory: python checks.py. Writes out/checks.txt.
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lakeshore26 as L  # noqa: E402

PRICE = 3.0 / 1_000_000   # stand-in US$ per input token
CALLS, DETS = 5, 3_200


def lines() -> list[str]:
    out = []
    terse = {t.name: t for t in L.build_tools(False)}
    good = {t.name: t for t in L.build_tools(True)}
    for n in ("get_declarations", "get_claim", "search"):
        out.append(f"definition tokens {n}: one-liner {terse[n].tokens()}  rewritten {good[n].tokens()}"
                   f"  added {good[n].tokens() - terse[n].tokens()}")
    r = json.loads((HERE / "out" / "results.json").read_text())
    k3 = next(x for x in r["loadout"] if x["k"] == 3)
    out.append(f"k=3 choice conditional on inclusion: {k3['acc'] / k3['recall']:.1%}")
    out.append(f"k=3 definition-token reduction against 13,365: {1 - k3['tokens'] / 13_365:.2%}")
    for label, tok in (("E, 60 rewritten", 13_365), ("C, 12 rewritten", 2_724)):
        day = tok * CALLS * DETS
        out.append(f"{label}: {day / 1e6:.1f}M tokens a day, US${day * PRICE:,.2f} a day")
    out.append(f"wrong picks to platform tools: 281/365 = {281 / 365:.1%}")
    out.append(f"exhaustive / filtered tokens: 6,327/272 = {6327 / 272:.1f}x")
    return out


if __name__ == "__main__":
    text = "\n".join(lines()) + "\n"
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "checks.txt").write_text(text)
    print(text, end="")
