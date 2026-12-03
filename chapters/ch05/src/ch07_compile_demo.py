"""Chapter 7, Section 7.6: the compiler's precedence pass on the Chapter 7 versions.

Run: python 04-code/ch07/compile_demo.py   (writes ch07/compile_output.txt)
Reproduces Listing 7.12's outcome through contextlab.compiler, then shows the two
cases resolve() could not: an example that cites the wrong document (Chapter 6's
v2.1) and two skills that clash at the same tier, which the compiler refuses.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from standin import CORPUS  # noqa: E402
from contextlab import instructions as I  # noqa: E402
from contextlab.compiler import CompileError, compile_instructions  # noqa: E402
from contextlab.instructions import Skill  # noqa: E402


def main(out=print):
    out("Compiler: lower -> check_types -> lint_examples -> resolve_precedence -> render")
    for ins in (I.V22, I.V30, I.V30_WATER, I.V32):
        c = compile_instructions(ins, fallback=I.V22, corpus=CORPUS)
        out(f"  {ins.version:<11} -> {c.program.version:<20} fingerprint {c.fingerprint} "
            f"(source {c.manifest['source_fingerprint']}); passes {len(c.manifest['passes'])}; "
            f"manifest {c.manifest_sha256()[:12]}")
        for code, sev, node, msg in c.manifest["diagnostics"]:
            out(f"    {sev:<7} {code:<16} {msg}")
    out(f"  v2.2 fingerprint by Instructions.fingerprint(): {I.V22.fingerprint()}")
    try:
        compile_instructions(I.V21, fallback=I.V22, corpus=CORPUS)
    except CompileError as e:
        out("  v2.1 blocked: " + "; ".join(f"{d.code} {d.message}" for d in e.diagnostics))
    rival = Skill("roof-uw", I.SKILLS[0].topics[:2],
                  "Roof matching (underwriting): settle matching by the form as written.", prefers="form")
    roof_b = Skill("roof", I.SKILLS[0].topics, I.SKILLS[0].text, prefers="bulletin")
    test = I.V22.bump("v3.3-test", skills=(roof_b, rival) + I.SKILLS[1:])
    try:
        compile_instructions(test, fallback=I.V22, corpus=CORPUS)
    except CompileError as e:
        out("  v3.3-test refused: " + "; ".join(f"{d.code} {d.message}" for d in e.diagnostics))


if __name__ == "__main__":
    lines = []
    main(lines.append)
    (HERE / "compile_output.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
