"""Chapter 25 checks for figures the chapter states that lab.py does not print.

1. Section 25.1: the opening rrf change task, per strategy (reference lines found, tokens).
2. Section 25.1: grep-and-read failures (how many, how many where the name matches more than
   three times as many lines as there are references, median matching lines among failures)
   and the median number of files a change task touches.
3. Section 25.2: where contextlab/tools.py ranks in the focused map for rrf.
Uses the cached jedi references in out/gold_snapshot.json written by lab.py.
Run from ch25/:  python3 checks.py   (writes out/checks.txt)
"""
import json, statistics as st, sys
from pathlib import Path
import lab as L
from contextlab import codemap as CM


def main(out_dir=None):
    out = Path(out_dir) if out_dir else L.OUT
    idx = CM.SymbolIndex.build(L.SNAP, include=L.dirs_of(L.SNAP))
    repo = L.Repo(L.SNAP)
    gold = {q: [tuple(x) for x in v] for q, v in json.loads((L.OUT / "gold_snapshot.json").read_text()).items()}
    pool = sorted(q for q, s in idx.symbols.items() if s.path.startswith("contextlab/")
                  and not s.name.startswith("_") and s.kind in ("function", "class", "method"))
    targets = [q for q in pool if 3 <= len(gold[q]) <= 25 and len({p for p, _ in gold[q]}) >= 2]
    ch = L.Chunks(repo)
    lines = []
    q = "contextlab.retrieval.fusion.rrf"
    g = gold[q]
    text = L.T.change_text("rrf")
    packs = {"vector chunks": ch.packet(text, "vector"), "keyword chunks": ch.packet(text, "keyword"),
             "grep and read": L.grep_packet(repo, "rrf")[0], "symbol index + graph": L.symbol_packet(repo, idx, q)}
    d = idx.symbols[q]
    lines.append(f"1. rrf: {len(g)} reference lines (jedi); definition at {d.path}:{d.line}")
    for k, sp in packs.items():
        hit = sum(L.covered(sp, p, l) for p, l in g)
        lines.append(f"   {k:<22} lines {hit}/{len(g)}  definition {'in' if L.covered(sp, d.path, d.line) else 'missing'}"
                     f"  tokens {repo.tokens(sp):,}")
    fails, over, nhits = 0, 0, []
    for t in targets:
        name = idx.symbols[t].name
        sp, n = L.grep_packet(repo, name)
        ok, _ = L.score(sp, gold[t])
        if not ok:
            fails += 1; nhits.append(n)
            over += n > 3 * len(gold[t])
    files = [len({p for p, _ in gold[t]}) for t in targets]
    lines.append(f"2. grep and read fails on {fails} of {len(targets)}; name matches > 3x the reference lines in {over};"
                 f" median matching lines among failures {st.median(nhits)}")
    lines.append(f"   median files touched per change task {st.median(files)}")
    for b in (250, 1000, 1200):
        _, shown = CM.render_map(idx, b, focus=[q])
        lines.append(f"3. focused map for rrf at {b:,} tokens lists contextlab/tools.py: {'contextlab/tools.py' in shown};"
                     f" position {shown.index('contextlab/tools.py') + 1 if 'contextlab/tools.py' in shown else '-'} of {len(shown)}")
    _, shown = CM.render_map(idx, 10 ** 7, focus=[q])
    lines.append(f"   focused full ranking: contextlab/tools.py at position {shown.index('contextlab/tools.py') + 1}; top ten {shown[:10]}")
    tools_calls = sum(1 for p, l in g if p == "contextlab/tools.py")
    lines.append(f"   rrf reference lines in contextlab/tools.py: {tools_calls}")
    out.mkdir(exist_ok=True)
    (out / "checks.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
