"""Chapter 4 empirical track: the rot and distraction curves on real models.

Renders each Lakeshore determination and its packet as text, asks a real model
to name the governing span, and records every call with contextlab.empirical.
The stand-in labs remain the source of the chapter's printed numbers; this
script produces new measurements only when you run it against an endpoint.

  python real_model_rot.py manifests/rot_sweep.example.json            # plan only
  python real_model_rot.py manifests/rot_sweep.example.json --execute  # makes calls

--execute needs each model's endpoint and, for hosted APIs, the environment
variable the manifest names. No results are shipped with the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import standin as S  # noqa: E402
from contextlab.empirical import load_manifest, run_trials  # noqa: E402
from contextlab.empirical.adapters import make_adapter  # noqa: E402
from contextlab.empirical.runner import summarise  # noqa: E402

SYSTEM = ("You decide which policy provision governs an insurance claim. The packet lists "
          "provisions, each with an identifier in square brackets. A provision governs only if "
          "its form and edition match the declarations, its state matches, and the date of loss "
          "falls inside its validity window. Reply with the identifier of the single governing "
          "provision exactly as written inside its square brackets, and nothing else. "
          "If none governs, reply NONE.")

_FILLER = ("The adjuster's note records the inspection visit, the photographs taken and the "
           "contractor's estimate. The policyholder confirmed the contact number and preferred "
           "times for a call. The file was reviewed for completeness and the claim reference was "
           "checked against the intake form. ").split()


def _span_text(s) -> str:
    if s.kind == "page":
        rng = random.Random(s.span_id)                      # deterministic per page
        words = max(1, int(s.tokens * 0.75))
        body = " ".join(_FILLER[(i + rng.randrange(7)) % len(_FILLER)] for i in range(words))
        return f"[{s.span_id}] Claim file page {s.page}. {body}"
    window = f"{s.valid_from or 'open'} to {s.valid_to or 'open'}"
    return (f"[{s.span_id}] {s.form} ({s.edition}) {s.kind}, {s.section}, topic {s.topic}, "
            f"state {s.state or 'all'}, effect {s.effect or 'general'}, valid {window}.")


def render_text(d, spans) -> tuple[str, str]:
    endorse = ", ".join(f"{f} ({e})" for f, e in d.endorsements) or "none"
    header = (f"Determination {d.determination_id}. Holder {d.holder}, state {d.state}. "
              f"Declarations: {d.form} ({d.edition}); endorsements: {endorse}. "
              f"Date of loss {d.date_of_loss}. Question topic: {d.topic}.")
    return SYSTEM, header + "\n\nPacket:\n" + "\n".join(_span_text(s) for s in spans)


# ---------------------------------------------------------------- rendering v2
# The first executed subset (C070R009) showed that the v1 text cannot decide most
# form-clause determinations: the stand-in picks grant or exclusion by a coin toss the
# packet never reveals, so a careful reader sees two equally applicable provisions.
# v2 states the rule the stand-in assumes: each exclusion names the cause it excludes,
# the claim header names the cause of loss, and the system prompt states precedence.
# v1 is kept unchanged so that the v1 run can be re-read.

SYSTEM_V2 = SYSTEM + (
    " Precedence: a state bulletin that applies governs; otherwise an endorsement listed in the "
    "declarations whose Coverage provision matches the topic governs; otherwise, within the base "
    "form, the exclusion for the topic governs when the cause of loss matches the cause it excludes, "
    "and the grant for the topic governs when it does not. Provisions that neither grant nor "
    "exclude coverage never govern.")

CAUSES = ("wear and tear", "an intentional act", "neglect", "earth movement", "war",
          "faulty workmanship", "governmental action", "a pollutant release",
          "freezing in an unheated vacant building", "vermin")


def excluded_cause(span_id: str) -> str:
    return CAUSES[random.Random("cause|" + span_id).randrange(len(CAUSES))]


def cause_of_loss(d) -> str:
    gold = S.BY_ID[d.gold_span_id]
    if d.task_type == "form clause" and gold.effect == "grant":
        rng = random.Random("loss|" + d.determination_id)
        return rng.choice([c for c in CAUSES if c != excluded_cause(d.rival_span_id)])
    if d.task_type == "form clause":
        return excluded_cause(d.gold_span_id)
    return excluded_cause(d.rival_span_id)     # the base exclusion would apply but for the override


def decidable(d) -> bool:
    """False where v2's precedence would name a different span from the stand-in's gold
    (a same-topic bulletin that applies, sitting beside a form-clause gold)."""
    if d.task_type != "form clause":
        return True
    return not any(S.BY_ID[x].kind == "bulletin" and S.BY_ID[x].topic == d.topic and S.applies(S.BY_ID[x], d)
                   for x in d.evidence)


def _span_text_v2(s) -> str:
    base = _span_text(s)
    if s.kind == "page":
        return base
    if s.kind == "bulletin":
        return base + f" Requires coverage for {s.topic} loss in state {s.state} notwithstanding a base form exclusion."
    if s.kind == "endorsement" and s.section == "Coverage":
        return base + f" Adds coverage for {s.topic} loss, including loss the base form excludes."
    if s.effect == "exclusion":
        return base + f" Excludes {s.topic} loss caused by {excluded_cause(s.span_id)}."
    if s.effect == "grant":
        return base + f" Grants coverage for {s.topic} loss."
    return base + " Administrative provision; it neither grants nor excludes coverage."


def render_text_v2(d, spans) -> tuple[str, str]:
    _, user = render_text(d, [])
    header = user.split("\n\nPacket:")[0] + f" Cause of loss: {cause_of_loss(d)}."
    return SYSTEM_V2, header + "\n\nPacket:\n" + "\n".join(_span_text_v2(s) for s in spans)


RENDERERS = {"v1": render_text, "v2": render_text_v2}


def build(d, cond, render="v1"):
    pad = {"neutral": S.neutral, "lookalike": S.lookalike}[cond["padding"]]
    evidence = [S.BY_ID[s] for s in d.evidence]
    padding = pad(d, cond["target"]) if cond["target"] else []
    spans = padding + evidence if cond.get("position") == "before" else evidence + padding
    return RENDERERS[render](d, spans)


def classify(d, text, wrong) -> str:
    """Secondary analysis of one answer: right | format | none | rival | inapplicable | other_applicable."""
    if not wrong:
        return "right"
    t = normalise(text)
    if t == "NONE":
        return "none"
    if t not in S.BY_ID:
        return "format"
    if t == d.rival_span_id:
        return "rival"
    return "other_applicable" if S.applies(S.BY_ID[t], d) else "inapplicable"


def normalise(text) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip())
    return t[1:-1].strip() if t.startswith("[") and t.endswith("]") else t.rstrip(".")


def score(d, text) -> bool:
    """True means wrong. Exact match after whitespace and bracket normalisation; the raw
    text is kept in the record so a different scoring rule can be applied later."""
    return normalise(text) != d.gold_span_id


def dataset_sha256(dets, render: str = "v1") -> str:
    rows = [(d.determination_id, d.gold_span_id, list(d.evidence)) for d in dets]
    if render != "v1":                       # v2 hashes the rendered unpadded packets as well
        rows = [r + [RENDERERS[render](d, [S.BY_ID[x] for x in d.evidence])[1]] for r, d in zip(map(list, rows), dets)]
        rows.insert(0, render)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def select(m, items=None):
    render = m.extra.get("render", "v1")
    n = items or int(m.extra.get("items", 100))
    pool = [d for d in S.DETS_ALL if decidable(d)] if m.extra.get("decidable_only") else S.DETS_ALL
    return pool[:n], render


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--execute", action="store_true")
    ap.add_argument("--out", default=str(HERE / "runs")); ap.add_argument("--items", type=int, default=None)
    a = ap.parse_args(argv)
    m = load_manifest(a.manifest)
    dets, render = select(m, a.items)
    if dataset_sha256(dets, render) != m.dataset_sha256:
        raise SystemExit(f"dataset hash mismatch: {dataset_sha256(dets, render)}")
    est = sum(S.render(d, [S.BY_ID[s] for s in d.evidence] + (S.neutral(d, c["target"]) if c["target"] else [])).tokens
              for d in dets for c in m.conditions) * len(m.models) * m.trials
    print(f"{m.experiment_id}: {m.calls(len(dets)):,} calls, about {est:,} stand-in-estimated prompt tokens; "
          f"manifest {m.sha256()[:12]}")
    if not a.execute:
        print("plan only; add --execute to call the models named in the manifest")
        return None
    adapters = {t.name: make_adapter(t) for t in m.models}
    path = run_trials(m, dets, lambda d, c: build(d, c, render), score, adapters, a.out)
    prices = {t.name: (t.price_in_per_mtok, t.price_out_per_mtok) for t in m.models
              if t.price_in_per_mtok is not None and t.price_out_per_mtok is not None}
    for row in summarise(path, prices):
        print(json.dumps(row))
    return path


if __name__ == "__main__":
    main()
