"""Chapter 6: the release gate as a CI job.

A candidate instruction version reaches production only through this script, run by
.github/workflows/context-gate.yml on every pull request that touches the instructions,
the compiler, the Rulebook or this chapter's lab. It runs four stages and stops at the
first that fails, with a distinct exit code so the CI log says which:

  3  lock     the baseline it compares against is the version the release lock says is
              in production (fingerprint match); otherwise the comparison proves nothing
  2  compile  the candidate compiles through contextlab.compiler with the example lint
              against the corpus; any error diagnostic blocks
  1  behave   on every model in the lock, the wrong-clause rate rises by no more than the
              lock's thresholds on the evaluation set and the hold-out; exact McNemar
              p-values with Holm's correction are reported beside the verdict
  0  pass

It writes a JSON report (fingerprints, build manifest hash, every comparison and the
verdict) and, with --summary, a Markdown table for the CI job summary. Offline and
deterministic: the models are the chapter's stand-ins, so the gate needs no API key and
no secret is exposed to pull requests.

    python3 ch06/ci_gate.py --candidate v2.3 --report gate-report.json
    python3 ch06/ci_gate.py --demo     # the four chapter candidates; writes ch06/ci_gate.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from standin import CORPUS, PipelineConfig, run_set  # noqa: E402
from contextlab import instructions as I  # noqa: E402
from contextlab.compiler import CompileError, compile_instructions  # noqa: E402
from contextlab.empirical.stats import holm, mcnemar_exact  # noqa: E402

VERSIONS = {v.version: v for v in vars(I).values() if isinstance(v, I.Instructions)}
EXIT = {"pass": 0, "behave": 1, "compile": 2, "lock": 3}


def compare(base, cand, model, dets):
    a = {t.det.determination_id: t.wrong for t in run_set(PipelineConfig(model=model, instructions=base), dets)}
    b = {t.det.determination_id: t.wrong for t in run_set(PipelineConfig(model=model, instructions=cand), dets)}
    nw = sorted(i for i in a if b[i] and not a[i])
    nr = sorted(i for i in a if a[i] and not b[i])
    return dict(n=len(a), base_wrong=sum(a.values()), cand_wrong=sum(b.values()),
                newly_wrong=nw, newly_right=nr, mcnemar_p=mcnemar_exact(len(nw), len(nr)))


def run_gate(candidate: str, baseline: str | None = None, lock_path: Path = HERE / "release.lock.json") -> dict:
    lock = json.loads(Path(lock_path).read_text())
    base = VERSIONS[baseline or lock["instructions"]["version"]]
    cand = VERSIONS[candidate]
    rep = {"candidate": cand.version, "candidate_fingerprint": cand.fingerprint(),
           "baseline": base.version, "baseline_fingerprint": base.fingerprint(),
           "lock": lock["instructions"], "stages": [], "comparisons": []}

    if base.fingerprint() != lock["instructions"]["fingerprint"]:
        rep["stages"].append({"stage": "lock", "ok": False,
                              "message": f"E-BASELINE-DRIFT: baseline {base.version} ({base.fingerprint()}) is not the "
                                         f"locked production {lock['instructions']['version']} "
                                         f"({lock['instructions']['fingerprint']})"})
        rep["verdict"] = "lock"
        return rep
    rep["stages"].append({"stage": "lock", "ok": True})

    try:
        c = compile_instructions(cand, fallback=I.V22, corpus=CORPUS)
    except CompileError as e:
        rep["stages"].append({"stage": "compile", "ok": False,
                              "diagnostics": [[d.code, d.severity, d.node, d.message] for d in e.diagnostics]})
        rep["verdict"] = "compile"
        return rep
    rep["stages"].append({"stage": "compile", "ok": True, "output_fingerprint": c.fingerprint,
                          "manifest_sha256": c.manifest_sha256(), "diagnostics": c.manifest["diagnostics"]})

    th = lock["thresholds"]
    ok = True
    for model in lock["models"]:
        for setname, dets, limit in (("eval", CORPUS.eval, th["eval_points"]), ("hold-out", CORPUS.hard(), th["holdout_points"])):
            r = compare(base, cand, model, dets)
            rise = 100.0 * (r["cand_wrong"] - r["base_wrong"]) / r["n"]
            r.update(model=model, set=setname, rise_points=round(rise, 4), limit_points=limit,
                     blocks=rise > limit + 1e-9)
            ok &= not r["blocks"]
            rep["comparisons"].append(r)
    rejects = holm([r["mcnemar_p"] for r in rep["comparisons"]], alpha=th["alpha"])
    for r, x in zip(rep["comparisons"], rejects):
        r["holm_rejects_no_change"] = bool(x)
    nb = sum(r["blocks"] for r in rep["comparisons"])
    rep["stages"].append({"stage": "behave", "ok": ok,
                          "message": f"wrong-clause rate rose above the locked threshold in {nb} of "
                                     f"{len(rep['comparisons'])} comparisons"})
    rep["verdict"] = "pass" if ok else "behave"
    return rep


def summary_md(rep: dict) -> str:
    head = (f"### Context release gate: {rep['candidate']} ({rep['candidate_fingerprint']}) vs "
            f"{rep['baseline']} ({rep['baseline_fingerprint']}): **{'PASS' if rep['verdict'] == 'pass' else 'BLOCK'}**")
    lines = [head, ""]
    for s in rep["stages"]:
        if not s["ok"]:
            msg = s.get("message") or "; ".join(f"{d[0]} {d[3]}" for d in s.get("diagnostics", []))
            lines.append(f"Stage **{s['stage']}** failed: {msg}")
    if rep["comparisons"]:
        lines += ([""] if lines[-1] else []) + ["| model | set | n | base | cand | newly wrong | newly right | rise (pts) | limit | exact p | Holm | gate |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rep["comparisons"]:
            lines.append(f"| {r['model']} | {r['set']} | {r['n']} | {r['base_wrong']} | {r['cand_wrong']} | "
                         f"{len(r['newly_wrong'])} | {len(r['newly_right'])} | {r['rise_points']:+.1f} | {r['limit_points']} | "
                         f"{r['mcnemar_p']:.4f} | {'reject' if r['holm_rejects_no_change'] else '-'} | "
                         f"{'BLOCK' if r['blocks'] else 'pass'} |")
    return "\n".join(lines) + "\n"


def demo() -> str:
    """The four candidates the chapter discusses, as the CI log would show them (writes ci_gate.txt)."""
    out = []
    for c in ("v2.2", "v2.3b", "v2.3", "v2.1"):
        rep = run_gate(c)
        out.append(f"$ python ch06/ci_gate.py --candidate {c}")
        out.append(summary_md(rep).rstrip("\n"))
        out.append(f"exit {EXIT[rep['verdict']]}")
        out.append("")
    text = "\n".join(out)
    (HERE / "ci_gate.txt").write_text(text)
    return text


def main(argv=None) -> int:
    if argv is None and sys.argv[1:] == ["--demo"]:
        print(demo(), end="")
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", required=True, choices=sorted(VERSIONS))
    ap.add_argument("--baseline", choices=sorted(VERSIONS))
    ap.add_argument("--lock", type=Path, default=HERE / "release.lock.json")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--summary", type=Path, help="append a Markdown summary (e.g. $GITHUB_STEP_SUMMARY)")
    a = ap.parse_args(argv)
    rep = run_gate(a.candidate, a.baseline, a.lock)
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1, sort_keys=True))
    md = summary_md(rep)
    if a.summary:
        with open(a.summary, "a") as f:
            f.write(md)
    print(md, end="")
    return EXIT[rep["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
