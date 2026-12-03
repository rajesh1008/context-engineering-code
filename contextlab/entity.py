"""Entity resolution: blocking, Fellegi-Sunter matching, clustering and canonical identities.

Standard library only. The pieces, in the order a pipeline runs them:

    normalise   -> Record fields made comparable (case, punctuation, legal suffixes, phone digits)
    block       -> candidate pairs from cheap keys, so that n records do not cost n(n-1)/2 comparisons
    compare     -> an agreement pattern per pair (agree / partial / disagree / missing, per field)
    FellegiSunter.fit_em -> m- and u-probabilities estimated without labels (EM on the patterns)
    FellegiSunter.weight -> sum of log2(m/u) or log2((1-m)/(1-u)) per field
    classify    -> match above the upper threshold, non-match below the lower, review between
    cluster     -> union-find over matches, refusing merges that join two different licence numbers
    Registry    -> canonical identities with an append-only merge/split history, resolvable as of a time

Fellegi and Sunter (1969) is the model; the EM estimate follows Winkler's treatment of it.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations

LEGAL = {"llc", "inc", "co", "corp", "company", "ltd", "the"}
ABBREV = {"&": "and", "bros": "brothers", "constr": "construction", "const": "construction",
          "rest": "restoration", "svc": "service", "svcs": "services", "ext": "exteriors", "st": "street",
          "ave": "avenue", "rd": "road", "n": "north", "s": "south", "e": "east", "w": "west"}
FIELDS = ("name", "phone", "postcode", "licence", "street")
AGREE, PARTIAL, DISAGREE, MISSING = "agree", "partial", "disagree", "missing"


@dataclass(frozen=True)
class Record:
    rid: str
    source: str
    name: str
    phone: str | None = None
    postcode: str | None = None
    licence: str | None = None
    street: str | None = None
    seen: str = ""               # date the source recorded it (ISO)


# ------------------------------------------------------------------ normalisation
def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " & ")
    toks = [ABBREV.get(t, t) for t in re.findall(r"[a-z0-9&]+", s)]
    return " ".join(t for t in toks if t not in LEGAL)


def norm_phone(s: str | None) -> str | None:
    d = re.sub(r"\D", "", s or "")
    d = d[1:] if len(d) == 11 and d.startswith("1") else d
    return d if len(d) == 10 else None


def norm_street(s: str | None) -> str | None:
    if not s:
        return None
    return " ".join(ABBREV.get(t, t) for t in re.findall(r"[a-z0-9]+", s.lower()))


def soundex(word: str) -> str:
    codes = {**dict.fromkeys("bfpv", "1"), **dict.fromkeys("cgjkqsxz", "2"), **dict.fromkeys("dt", "3"),
             "l": "4", **dict.fromkeys("mn", "5"), "r": "6"}
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return "0000"
    out, last = w[0].upper(), codes.get(w[0], "")
    for ch in w[1:]:
        c = codes.get(ch, "")
        if c and c != last:
            out += c
        if ch not in "hw":
            last = c
    return (out + "000")[:4]


def jaro_winkler(a: str, b: str, p: float = 0.1) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    r = max(len(a), len(b)) // 2 - 1
    am, bm = [False] * len(a), [False] * len(b)
    m = 0
    for i, ca in enumerate(a):
        for j in range(max(0, i - r), min(len(b), i + r + 1)):
            if not bm[j] and b[j] == ca:
                am[i] = bm[j] = True
                m += 1
                break
    if not m:
        return 0.0
    t, k = 0, 0
    for i, ca in enumerate(a):
        if am[i]:
            while not bm[k]:
                k += 1
            t += ca != b[k]
            k += 1
    j = (m / len(a) + m / len(b) + (m - t / 2) / m) / 3
    pre = 0
    for x, y in zip(a[:4], b[:4]):
        if x != y:
            break
        pre += 1
    return j + pre * p * (1 - j)


# ------------------------------------------------------------------ blocking
def block_keys(r: Record) -> set[str]:
    n = norm_name(r.name).split()
    keys = set()
    if n:
        keys.add("sx:" + soundex(n[0]))
    if r.postcode:
        keys.add("pc:" + r.postcode[:5])
    ph = norm_phone(r.phone)
    if ph:
        keys.add("ph:" + ph[-4:])
    return keys


def block(records: list[Record]) -> set[tuple[str, str]]:
    """Candidate pairs: any two records sharing at least one blocking key."""
    by: dict[str, list[str]] = {}
    for r in records:
        for k in block_keys(r):
            by.setdefault(k, []).append(r.rid)
    pairs = set()
    for ids in by.values():
        for a, b in combinations(sorted(ids), 2):
            pairs.add((a, b))
    return pairs


# ------------------------------------------------------------------ comparison
def compare(a: Record, b: Record, phone_partial: bool = True) -> tuple[str, ...]:
    """Agreement pattern over FIELDS. With phone_partial, numbers differing in one digit (a misread scan) are
    'partial' rather than 'disagree'."""
    na, nb = norm_name(a.name), norm_name(b.name)
    jw = jaro_winkler(na, nb)
    name = AGREE if jw >= 0.95 else PARTIAL if jw >= 0.85 else DISAGREE
    pa, pb = norm_phone(a.phone), norm_phone(b.phone)
    if not (pa and pb):
        phone = MISSING
    else:
        diff = sum(x != y for x, y in zip(pa, pb))
        phone = AGREE if diff == 0 else PARTIAL if (diff == 1 and phone_partial) else DISAGREE
    pc = MISSING if not (a.postcode and b.postcode) else AGREE if a.postcode[:5] == b.postcode[:5] else DISAGREE
    lic = MISSING if not (a.licence and b.licence) else AGREE if a.licence == b.licence else DISAGREE
    sa, sb = norm_street(a.street), norm_street(b.street)
    if not (sa and sb):
        st = MISSING
    else:
        ta, tb = set(sa.split()), set(sb.split())
        jac = len(ta & tb) / len(ta | tb)
        st = AGREE if jac >= 0.8 else PARTIAL if jac >= 0.4 else DISAGREE
    return (name, phone, pc, lic, st)


# ------------------------------------------------------------------ Fellegi-Sunter
LEVELS = {"name": (AGREE, PARTIAL, DISAGREE), "phone": (AGREE, PARTIAL, DISAGREE), "postcode": (AGREE, DISAGREE),
          "licence": (AGREE, DISAGREE), "street": (AGREE, PARTIAL, DISAGREE)}


@dataclass
class FellegiSunter:
    m: dict[str, dict[str, float]] = field(default_factory=dict)   # P(level | match)
    u: dict[str, dict[str, float]] = field(default_factory=dict)   # P(level | non-match)
    p: float = 0.1                                                  # prior share of matches among pairs
    iterations: int = 0

    def init(self):
        for f, lv in LEVELS.items():
            k = len(lv)
            self.m[f] = {l: w for l, w in zip(lv, ((0.9, 0.1) if k == 2 else (0.8, 0.15, 0.05)))}
            self.u[f] = {l: w for l, w in zip(lv, ((0.1, 0.9) if k == 2 else (0.05, 0.15, 0.8)))}
        return self

    def _lik(self, pat, tab):
        out = 1.0
        for f, l in zip(FIELDS, pat):
            if l != MISSING:
                out *= tab[f][l]
        return out

    def fit_em(self, patterns: list[tuple[str, ...]], iters: int = 200, tol: float = 1e-9, prior: float = 0.5):
        """Estimate m, u and p without labels. Missing levels are skipped (missing at random).
        `prior` is a pseudo-count added to every level, so that a level never seen among matches (or
        non-matches) gets a small probability instead of zero and a weight of minus infinity."""
        if not self.m:
            self.init()
        counts: dict[tuple, int] = {}
        for pat in patterns:
            counts[pat] = counts.get(pat, 0) + 1
        prev = None
        for it in range(iters):
            g = {}
            for pat in counts:
                a = self.p * self._lik(pat, self.m)
                b = (1 - self.p) * self._lik(pat, self.u)
                g[pat] = a / (a + b) if a + b else 0.0
            n = sum(counts.values())
            sm = sum(g[pt] * c for pt, c in counts.items())
            self.p = min(max(sm / n, 1e-6), 1 - 1e-6)
            for i, f in enumerate(FIELDS):
                for tab, w in ((self.m, lambda pt: g[pt]), (self.u, lambda pt: 1 - g[pt])):
                    tot = {l: prior for l in LEVELS[f]}
                    for pt, c in counts.items():
                        if pt[i] != MISSING:
                            tot[pt[i]] += w(pt) * c
                    z = sum(tot.values())
                    tab[f] = {l: v / z for l, v in tot.items()}
            ll = sum(c * math.log(self.p * self._lik(pt, self.m) + (1 - self.p) * self._lik(pt, self.u))
                     for pt, c in counts.items())
            self.iterations = it + 1
            if prev is not None and abs(ll - prev) < tol:
                break
            prev = ll
        return self

    def weight(self, pat: tuple[str, ...]) -> float:
        """Total match weight in bits: sum over observed fields of log2(m/u)."""
        return sum(math.log2(self.m[f][l] / self.u[f][l]) for f, l in zip(FIELDS, pat) if l != MISSING)

    def field_weights(self) -> dict[str, dict[str, float]]:
        return {f: {l: round(math.log2(self.m[f][l] / self.u[f][l]), 2) for l in LEVELS[f]} for f in FIELDS}


def classify(w: float, lower: float, upper: float) -> str:
    return "match" if w >= upper else "non-match" if w < lower else "review"


# ------------------------------------------------------------------ clustering
class UnionFind:
    def __init__(self, ids):
        self.parent = {i: i for i in ids}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def cluster(records: list[Record], matches: list[tuple[str, str, float]], cannot_link: bool = True):
    """Union-find over matches, strongest first. With cannot_link, refuse a merge that would put two
    different licence numbers in one cluster; return (clusters, refused merges)."""
    by = {r.rid: r for r in records}
    uf = UnionFind(by)
    lic = {r.rid: ({r.licence} if r.licence else set()) for r in records}
    refused = []
    for a, b, w in sorted(matches, key=lambda x: -x[2]):
        ra, rb = uf.find(a), uf.find(b)
        if ra == rb:
            continue
        if cannot_link and lic[ra] and lic[rb] and lic[ra] != lic[rb]:
            refused.append((a, b, w))
            continue
        uf.union(ra, rb)
        root = uf.find(ra)
        lic[root] = lic[ra] | lic[rb]
    out: dict[str, list[str]] = {}
    for rid in by:
        out.setdefault(uf.find(rid), []).append(rid)
    return [sorted(v) for v in out.values()], refused


def pair_metrics(clusters: list[list[str]], truth: dict[str, str]) -> dict[str, float]:
    pred = {p for c in clusters for p in combinations(sorted(c), 2)}
    by: dict[str, list[str]] = {}
    for rid, e in truth.items():
        by.setdefault(e, []).append(rid)
    true = {p for c in by.values() for p in combinations(sorted(c), 2)}
    tp = len(pred & true)
    prec = tp / len(pred) if pred else 1.0
    rec = tp / len(true) if true else 1.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "pred_pairs": len(pred), "true_pairs": len(true), "tp": tp}


# ------------------------------------------------------------------ canonical identities
@dataclass(frozen=True)
class Event:
    seq: int
    at: str
    kind: str            # "create" | "merge" | "split"
    entity: str          # canonical id created or surviving
    members: tuple       # record ids affected
    reason: str
    by: str


class Registry:
    """Canonical identities with an append-only history. Nothing is overwritten: a merge retires the
    absorbed id and points it at the survivor; a split creates a new id for the records it moves.
    resolve(rid, as_of) answers which canonical id a record had at a given time."""

    def __init__(self, licence: dict[str, str] | None = None):
        self.events: list[Event] = []
        self._n = 0
        self.licence = licence or {}          # record id -> licence number, for the merge check

    def _new_id(self):
        self._n += 1
        return f"ENT-{self._n:04d}"

    def _check_time(self, at):
        if self.events and at < self.events[-1].at:
            raise ValueError("events must be appended in time order")

    def create(self, members, at, reason="initial resolution", by="pipeline"):
        self._check_time(at)
        eid = self._new_id()
        self.events.append(Event(len(self.events) + 1, at, "create", eid, tuple(sorted(members)), reason, by))
        return eid

    def members(self, eid, as_of=None):
        cur = self.state(as_of)
        return sorted(r for r, e in cur.items() if e == eid)

    def merge(self, survivor, absorbed, at, reason, by, override: str = ""):
        """Merge `absorbed` into `survivor`. Refuses when the two hold different licence numbers unless
        an override reason is given, which is then written into the event."""
        if not by:
            raise ValueError("merge needs an approver")
        self._check_time(at)
        moved = tuple(self.members(absorbed, at))
        la = {self.licence[r] for r in self.members(survivor, at) if self.licence.get(r)}
        lb = {self.licence[r] for r in moved if self.licence.get(r)}
        if la and lb and la != lb:
            if not override:
                raise ValueError(f"conflicting licences {sorted(la)} and {sorted(lb)}; merge refused")
            reason = f"{reason}; OVERRIDE: {override}"
        self.events.append(Event(len(self.events) + 1, at, "merge", survivor, moved, f"{reason} (absorbs {absorbed})", by))
        return survivor

    def split(self, source, records, at, reason, by):
        if not by:
            raise ValueError("split needs an approver")
        self._check_time(at)
        have = set(self.members(source, at))
        if not set(records) <= have:
            raise ValueError("split moves records the entity does not hold")
        eid = self._new_id()
        self.events.append(Event(len(self.events) + 1, at, "split", eid, tuple(sorted(records)), f"{reason} (from {source})", by))
        return eid

    def state(self, as_of=None) -> dict[str, str]:
        cur: dict[str, str] = {}
        for ev in self.events:
            if as_of is not None and ev.at > as_of:
                break
            for r in ev.members:
                cur[r] = ev.entity
        return cur

    def resolve(self, rid, as_of=None):
        return self.state(as_of).get(rid)

    def history(self, eid):
        return [ev for ev in self.events if ev.entity == eid or eid in ev.reason]
