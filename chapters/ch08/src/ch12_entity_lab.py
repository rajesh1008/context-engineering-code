"""Chapter 12: entity resolution for the graph rung (simulation on a constructed contractor register).

Lakeshore's contractor estimates arrive from three sources that spell the same business differently:
the policy-admin vendor table (name, licence, phone, postcode, street), the document store's estimate
headers (name, phone, sometimes postcode) and scanned invoices read in Chapter 11 (name and phone, often
garbled). A question such as "which other claims has this contractor estimated this year?" is a
retrieval question over entities, not over words. This lab builds the register, resolves it, and
measures what each step buys. Every record is synthetic; nothing here is a measurement of real data.

Run: python ch12/entity_lab.py   (writes ch12/out/entity.txt and ch12/out/entity_weights.csv)
"""
from __future__ import annotations

import csv
import math
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from contextlab.entity import (FIELDS, FellegiSunter, Record, Registry, block, classify, cluster,  # noqa: E402
                               compare, norm_name, pair_metrics)

OUT = HERE / "out"
STEMS = ["Northwoods", "Badger State", "Lakeside", "Iron Range", "Superior", "Prairie", "Driftless",
         "Fox Valley", "Arrowhead", "Red Cedar", "Pine Ridge", "Great Lakes", "St. Croix", "Bayfield",
         "Kettle Moraine", "Hiawatha", "Mesabi", "Chequamegon", "Wolf River", "Brule", "Namekagon",
         "Door County", "Apostle", "Flambeau", "Menominee", "Oneida", "Vermilion", "Gunflint"]
TRADES = ["Roofing", "Restoration", "Construction", "Exteriors", "Plumbing", "Water Damage Services",
          "Builders", "Remodeling"]
SUFFIX = ["LLC", "Inc.", "Co.", ""]
TOWNS = [("Duluth", "558"), ("Madison", "537"), ("Green Bay", "543"), ("Eau Claire", "547"),
         ("Wausau", "544"), ("Des Moines", "503"), ("Rochester", "559"), ("La Crosse", "546")]
STREETS = ["Main Street", "Superior Street", "Grand Avenue", "Lake Avenue", "Highway 53", "Oak Road",
           "Industrial Drive", "River Road", "Mill Street", "Commerce Drive"]


def typo(s: str, rng: random.Random) -> str:
    if len(s) < 5:
        return s
    i = rng.randrange(1, len(s) - 2)
    op = rng.choice(["swap", "drop", "dup"])
    if op == "swap":
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    if op == "drop":
        return s[:i] + s[i + 1:]
    return s[:i] + s[i] + s[i:]


def variant(name: str, rng: random.Random, heavy: bool) -> str:
    n = name
    if rng.random() < 0.5:
        n = n.replace(" and ", " & ") if " and " in n else n
    if rng.random() < 0.3:
        n = n.replace("Restoration", "Rest.").replace("Construction", "Constr.").replace("Services", "Svcs")
    if rng.random() < 0.3:
        n = n.upper()
    if rng.random() < 0.4:
        for s in SUFFIX:
            if s and n.endswith(s):
                n = n[: -len(s)].rstrip(" ,")
        else:
            n = n + rng.choice([" LLC", " Inc", ""])
    if heavy and rng.random() < 0.6:
        n = typo(n, rng)
    return n


def make_register(seed: int = 12):
    rng = random.Random(seed)
    ents, recs, truth = [], [], {}
    used = set()
    k = 0
    while len(ents) < 80:
        stem, trade = rng.choice(STEMS), rng.choice(TRADES)
        if (stem, trade) in used:
            continue
        used.add((stem, trade))
        town, pc = rng.choice(TOWNS)
        k += 1
        ents.append(dict(eid=f"C{k:03d}", name=f"{stem} {trade} {rng.choice(SUFFIX)}".strip(),
                         town=town, postcode=f"{pc}{rng.randrange(10, 99)}", licence=f"LIC-{rng.randrange(100000, 999999)}",
                         phone=f"{rng.choice(['218', '608', '920', '715', '515', '507'])}{rng.randrange(2000000, 9999999)}",
                         street=f"{rng.randrange(10, 9999)} {rng.choice(STREETS)}"))
    # hard negatives: the same trading name in a different town, a different business
    for src_i in (2, 5, 9):
        e = ents[src_i]
        town, pc = rng.choice([t for t in TOWNS if t[0] != e["town"]])
        k += 1
        ents.append(dict(eid=f"C{k:03d}", name=e["name"], town=town, postcode=f"{pc}{rng.randrange(10, 99)}",
                         licence=f"LIC-{rng.randrange(100000, 999999)}",
                         phone=f"{rng.choice(['218', '608', '920'])}{rng.randrange(2000000, 9999999)}",
                         street=f"{rng.randrange(10, 9999)} {rng.choice(STREETS)}"))
    n = 0
    for e in ents:
        # vendor table: one clean row
        n += 1
        recs.append(Record(f"R{n:04d}", "policy-admin", e["name"], e["phone"], e["postcode"], e["licence"], e["street"], "2026-01-05"))
        truth[f"R{n:04d}"] = e["eid"]
        for _ in range(rng.randint(1, 5)):           # estimate headers in the document store
            n += 1
            ph = e["phone"] if rng.random() < 0.85 else None
            pc = e["postcode"] if rng.random() < 0.5 else None
            st = e["street"].replace("Street", "St").replace("Avenue", "Ave") if rng.random() < 0.4 else None
            lic = e["licence"] if rng.random() < 0.3 else None
            recs.append(Record(f"R{n:04d}", "docstore", variant(e["name"], rng, False), ph, pc, lic, st,
                               f"2026-{rng.randint(1, 9):02d}-{rng.randint(1, 28):02d}"))
            truth[f"R{n:04d}"] = e["eid"]
        for _ in range(rng.randint(0, 3)):           # scanned invoices: name and phone, often garbled
            n += 1
            ph = e["phone"] if rng.random() < 0.7 else None
            if ph and rng.random() < 0.15:
                ph = ph[:-1] + str((int(ph[-1]) + 1) % 10)      # one misread digit
            recs.append(Record(f"R{n:04d}", "scanned", variant(e["name"], rng, True), ph, None, None, None,
                               f"2026-{rng.randint(1, 9):02d}-{rng.randint(1, 28):02d}"))
            truth[f"R{n:04d}"] = e["eid"]
    return ents, recs, truth


def posterior_threshold(fs: FellegiSunter, post: float) -> float:
    """Weight at which the posterior probability of a match equals `post`, given the fitted prior."""
    return math.log2(post / (1 - post)) - math.log2(fs.p / (1 - fs.p))


def labelled_mu(pairs, pats, truth):
    """m and u counted from the labels, for comparison with EM (the labels are never used to fit)."""
    m, u = defaultdict(Counter), defaultdict(Counter)
    for (a, b), pat in zip(pairs, pats):
        tab = m if truth[a] == truth[b] else u
        for f, l in zip(FIELDS, pat):
            if l != "missing":
                tab[f][l] += 1
    norm = lambda c: {k: v / sum(c.values()) for k, v in c.items()}
    return {f: norm(m[f]) for f in FIELDS}, {f: norm(u[f]) for f in FIELDS}


def main() -> str:
    OUT.mkdir(exist_ok=True)
    out = []
    say = out.append
    ents, recs, truth = make_register()
    by = {r.rid: r for r in recs}
    src = Counter(r.source for r in recs)
    say("A. The constructed register (simulation)")
    say(f"  businesses {len(set(truth.values()))} (including 3 that share a trading name with another business in a different town)")
    say(f"  records {len(recs)}: " + ", ".join(f"{k} {v}" for k, v in sorted(src.items())))
    exact = len({r.name for r in recs})
    normed = len({norm_name(r.name) for r in recs})
    say(f"  distinct names as written {exact}; after normalisation {normed}; true businesses {len(set(truth.values()))}")

    allpairs = len(recs) * (len(recs) - 1) // 2
    true_pairs = {p for p in combinations(sorted(by), 2) if truth[p[0]] == truth[p[1]]}
    cand = sorted(block(recs))
    covered = len(true_pairs & set(cand))
    say("")
    say("B. Blocking (Soundex of the first name word, postcode, last four phone digits)")
    say(f"  all pairs {allpairs:,}; candidate pairs {len(cand):,} ({100 * len(cand) / allpairs:.1f}%)")
    say(f"  true pairs {len(true_pairs)}; inside the blocks {covered} (pair completeness {covered / len(true_pairs):.3f})")

    pats = [compare(by[a], by[b]) for a, b in cand]
    fs = FellegiSunter().init().fit_em(pats)
    lm, lu = labelled_mu(cand, pats, truth)
    say("")
    say(f"C. Fellegi-Sunter weights, m and u fitted by EM without labels ({fs.iterations} iterations; prior p {fs.p:.3f})")
    say("  field     level      m(EM)  m(labels)  u(EM)  u(labels)  weight (bits)")
    rows = []
    for f in FIELDS:
        for l in fs.m[f]:
            w = math.log2(fs.m[f][l] / fs.u[f][l])
            rows.append([f, l, round(fs.m[f][l], 4), round(lm[f].get(l, 0), 4), round(fs.u[f][l], 4), round(lu[f].get(l, 0), 4), round(w, 2)])
            say(f"  {f:9} {l:9} {fs.m[f][l]:7.3f} {lm[f].get(l, 0):9.3f} {fs.u[f][l]:7.3f} {lu[f].get(l, 0):9.3f} {w:+10.2f}")
    with open(OUT / "entity_weights.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "level", "m_em", "m_labels", "u_em", "u_labels", "weight_bits"])
        w.writerows(rows)

    upper, lower = posterior_threshold(fs, 0.95), posterior_threshold(fs, 0.05)
    wts = [fs.weight(p) for p in pats]
    cls = [classify(x, lower, upper) for x in wts]
    say("")
    say(f"D. Decisions on candidate pairs (match if posterior >= 0.95: weight >= {upper:.2f}; non-match if <= 0.05: weight < {lower:.2f})")
    for c in ("match", "review", "non-match"):
        idx = [i for i, x in enumerate(cls) if x == c]
        t = sum(truth[cand[i][0]] == truth[cand[i][1]] for i in idx)
        say(f"  {c:10} {len(idx):5} pairs, truly the same business {t:4} ({100 * t / len(idx) if idx else 0:.1f}%)")
    # the same pipeline without the one-digit phone level, for comparison
    pats0 = [compare(by[a], by[b], phone_partial=False) for a, b in cand]
    fs0 = FellegiSunter().init().fit_em(pats0)
    u0, l0 = posterior_threshold(fs0, 0.95), posterior_threshold(fs0, 0.05)
    c0 = [classify(fs0.weight(p), l0, u0) for p in pats0]
    lost0 = sum(1 for (a, b), c in zip(cand, c0) if c == "non-match" and truth[a] == truth[b])
    lost1 = sum(1 for (a, b), c in zip(cand, cls) if c == "non-match" and truth[a] == truth[b])
    say(f"  true pairs classed non-match: {lost0} if a one-digit phone difference counts as disagreement; "
        f"{lost1} with the partial level")
    matches = [(a, b, x) for (a, b), x, c in zip(cand, wts, cls) if c == "match"]
    clu_naive, _ = cluster(recs, matches, cannot_link=False)
    clu, refused = cluster(recs, matches, cannot_link=True)
    say("")
    say("E. Clusters (union-find over matches)")
    for label, cl in (("transitive closure", clu_naive), ("with licence cannot-link", clu)):
        pm = pair_metrics(cl, truth)
        say(f"  {label:26} clusters {len(cl):3}  pair precision {pm['precision']:.3f}  recall {pm['recall']:.3f}  F1 {pm['f1']:.3f}")
    say(f"  merges refused because two licence numbers would share a cluster: {len(refused)}")
    review = [(a, b, x) for (a, b), x, c in zip(cand, wts, cls) if c == "review"]
    say(f"  pairs left for a person to review: {len(review)}")
    confirmed = [(a, b, x) for a, b, x in review if truth[a] == truth[b]]
    clu_rev, refused_rev = cluster(recs, matches + confirmed, cannot_link=True)
    pm = pair_metrics(clu_rev, truth)
    say(f"  after review, if every reviewed pair is judged correctly (an upper bound): clusters {len(clu_rev)}  "
        f"pair precision {pm['precision']:.3f}  recall {pm['recall']:.3f}  F1 {pm['f1']:.3f}")
    missed = [(a, b) for (a, b), c in zip(cand, cls) if c == "non-match" and truth[a] == truth[b]]
    why = Counter(tuple(l for f, l in zip(FIELDS, compare(by[a], by[b]))) for a, b in missed)
    top = why.most_common(1)[0]
    say(f"  true pairs classed non-match: {len(missed)}; commonest pattern (name, phone, postcode, licence, street) "
        f"{'/'.join(top[0])} on {top[1]}")

    # retrieval: all estimates and invoices of a business, from its vendor-table row
    say("")
    say("F. Retrieval: every estimate or invoice from the business on a vendor-table row (mean over businesses)")
    cl_of = {rid: i for i, c in enumerate(clu) for rid in c}
    rv_of = {rid: i for i, c in enumerate(clu_rev) for rid in c}
    docs_of = defaultdict(set)
    for r in recs:
        if r.source != "policy-admin":
            docs_of[truth[r.rid]].add(r.rid)
    methods = {"exact name": lambda v, r: r.name == v.name,
               "normalised name": lambda v, r: norm_name(r.name) == norm_name(v.name),
               "resolved identity": lambda v, r: cl_of[r.rid] == cl_of[v.rid],
               "resolved after review": lambda v, r: rv_of[r.rid] == rv_of[v.rid]}
    for label, fn in methods.items():
        rc, pr = [], []
        for v in (r for r in recs if r.source == "policy-admin"):
            got = {r.rid for r in recs if r.source != "policy-admin" and fn(v, r)}
            want = docs_of[truth[v.rid]]
            rc.append(len(got & want) / len(want) if want else 1.0)
            pr.append(len(got & want) / len(got) if got else 1.0)
        say(f"  {label:18} recall {sum(rc) / len(rc):.3f}  precision {sum(pr) / len(pr):.3f}")

    # canonical identities with a history
    say("")
    say("G. Canonical identities with a merge/split history")
    reg = Registry(licence={r.rid: r.licence for r in recs if r.licence})
    eid_of = {}
    for c in sorted(clu, key=lambda c: c[0]):
        e = reg.create(c, "2026-03-01T09:00")
        for rid in c:
            eid_of[rid] = e
    same_name = [e for e in ents if sum(x["name"] == e["name"] for x in ents) > 1]
    a_ent, b_ent = same_name[0], next(x for x in same_name[1:] if x["name"] == same_name[0]["name"])
    a_v = next(r.rid for r in recs if truth[r.rid] == a_ent["eid"] and r.source == "policy-admin")
    b_scans = [r.rid for r in recs if truth[r.rid] == b_ent["eid"] and r.source == "scanned"]
    if not b_scans:
        b_scans = [r.rid for r in recs if truth[r.rid] == b_ent["eid"] and r.source == "docstore"][:1]
    wrong = eid_of[a_v]
    victim_from = eid_of[b_scans[0]]
    try:
        reg.merge(wrong, victim_from, "2026-04-14T11:00", "operator merge: same trading name", "intake supervisor")
    except ValueError as ex:
        say(f"  2026-04-14 merge  {victim_from} into {wrong} ({a_ent['name']}, {a_ent['town']} and {b_ent['town']}): {ex}")
    reg.merge(wrong, victim_from, "2026-04-14T11:05", "operator merge: same trading name", "intake supervisor",
              override="licence on file assumed out of date")
    say(f"  2026-04-14 merge  {victim_from} into {wrong} with an override, logged in the event")
    say(f"    event {reg.events[-1].seq}: {reg.events[-1].reason}")
    moved = reg.members(wrong, "2026-04-15")
    back = [r for r in moved if truth[r] == b_ent["eid"]]
    new = reg.split(wrong, back, "2026-06-02T15:30", f"different licence and town ({b_ent['town']})", "SIU analyst")
    say(f"  2026-06-02 split  {len(back)} records from {wrong} into {new}")
    probe = back[0]
    for t in ("2026-03-15", "2026-05-20", "2026-06-10"):
        say(f"  resolve({probe}, as of {t}) = {reg.resolve(probe, t)}")
    say(f"  events logged {len(reg.events)}; history of {wrong}: " + "; ".join(f"{e.seq} {e.kind} {e.at[:10]} by {e.by}" for e in reg.history(wrong)))
    try:
        reg.merge(wrong, new, "2026-06-03T09:00", "no approver", "")
    except ValueError as ex:
        say(f"  refused: {ex}")
    text = "\n".join(out) + "\n"
    (OUT / "entity.txt").write_text(text)
    return text


if __name__ == "__main__":
    print(main(), end="")
