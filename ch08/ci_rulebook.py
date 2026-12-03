"""Chapter 8 gate as a CI step: a candidate Rulebook ships only if its baseline is the
locked production Rulebook and gate() passes (no conflicts with the documents, no model
worse on the evaluation set or the probes). Exit codes as ch06/ci_gate.py: 3 lock, 1 block, 0 pass.

    python3 ch08/ci_rulebook.py --candidate r1.1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from lab import R09, R10, R11_BOOK  # noqa: E402
from gate import gate  # noqa: E402

BOOKS = {b.version: b for b in (R09, R10, R11_BOOK)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True, choices=sorted(BOOKS))
    ap.add_argument("--lock", type=Path, default=HERE.parent / "ch06" / "release.lock.json")
    ap.add_argument("--summary", type=Path)
    a = ap.parse_args(argv)
    lock = json.loads(a.lock.read_text())["rulebook"]
    base = BOOKS[lock["version"]]
    if base.fingerprint() != lock["fingerprint"]:
        print(f"E-BASELINE-DRIFT: {base.version} ({base.fingerprint()}) is not locked {lock['fingerprint']}")
        return 3
    ok, lines = gate(base, BOOKS[a.candidate])
    text = "\n".join(lines) + "\n"
    if a.summary:
        with open(a.summary, "a") as f:
            f.write("### Rulebook gate\n\n```\n" + text + "```\n")
    print(text, end="")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
