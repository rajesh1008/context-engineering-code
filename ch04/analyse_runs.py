"""Summarise every executed Chapter 4 real-model run under runs/.

Reads only the per-call JSONL records and their manifests; prints and writes
runs/MEASURED.md and runs/measured.json. Prices come from each manifest (the
provider's list price on the run date); they are estimates, not invoices.

    python analyse_runs.py
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import real_model_rot as R  # noqa: E402
import standin as S  # noqa: E402
from contextlab.empirical import (holm, load_calls, mcnemar_exact, paired_discordance,  # noqa: E402
                                  summarise, usage_totals, wilson)

DET = {d.determination_id: d for d in S.DETS_ALL}


def cond_label(c: dict) -> str:
    return f"{c['padding']} {c['target']:,} {c.get('position', 'after')}"


def analyse(run_dir: Path) -> dict:
    man = json.loads((run_dir / "manifest.json").read_text())
    rows = load_calls(run_dir / "calls.jsonl")
    t = man["models"][0]
    pin, pout = t.get("price_in_per_mtok"), t.get("price_out_per_mtok")
    for r in rows:
        if r["outcome"] in ("completed", "truncated"):
            r["class"] = ("empty" if not (r.get("text") or "").strip()
                          else R.classify(DET[r["item"]], r.get("text"), r["wrong"]))
            r["format_fail"] = r["class"] in ("format", "empty")
            r["inapplicable"] = r["class"] == "inapplicable"
    out = {"experiment": man["experiment_id"], "manifest_sha256_12": run_dir.name.rsplit("-", 1)[-1],
           "model_pinned": t["model"], "request_options": t.get("request_options", {}),
           "max_output_tokens": man["max_output_tokens"], "temperature": man["temperature"],
           "render": man.get("extra", {}).get("render", "v1"), "items": man.get("extra", {}).get("items"),
           "trials": man["trials"], "first_call_unix": min(r["started_unix"] for r in rows),
           "usage": usage_totals(rows), "conditions": []}
    u = out["usage"]
    out["usage"]["cost_usd_list_price"] = (round((u["prompt_tokens"] * pin + u["completion_tokens"] * pout) / 1e6, 6)
                                           if pin is not None else None)
    for s in summarise(run_dir / "calls.jsonl"):
        ci = man["conditions"].index(s["condition"])
        sub = [r for r in rows if r["condition_index"] == ci]
        classes = collections.Counter(r.get("class", r["outcome"]) for r in sub)
        fmt = classes.get("format", 0) + classes.get("empty", 0)
        out["conditions"].append({"condition": cond_label(s["condition"]), "index": ci, "n": s["scored"],
                                  "wrong": s["wrong"], "wrong_rate": s["wrong_rate"], "wilson95": s["wilson95"],
                                  "format_fail": fmt, "format_wilson95": wilson(fmt, s["scored"]),
                                  "classes": dict(classes), "mean_prompt_tokens": s["mean_prompt_tokens"],
                                  "p50_latency_s": s["p50_latency_s"], "truncated": s["truncated"]})
    if len(man["conditions"]) > 1:
        tests = []
        for ci in range(1, len(man["conditions"])):
            for key in ("wrong", "format_fail", "inapplicable"):
                n, b, c = paired_discordance(rows, 0, ci, key=key)
                tests.append({"a": cond_label(man["conditions"][0]), "b": cond_label(man["conditions"][ci]),
                              "metric": key, "pairs": n, "a_good_b_bad": b, "a_bad_b_good": c,
                              "mcnemar_p": mcnemar_exact(b, c)})
        for t_, rej in zip(tests, holm([t_["mcnemar_p"] for t_ in tests])):
            t_["holm_reject_0.05"] = rej
        out["paired"] = tests
    if man["trials"] > 1:                                   # within-item agreement across trials
        by = collections.defaultdict(list)
        for r in rows:
            by[(r["condition_index"], r["item"])].append(r["wrong"])
        mixed = sum(1 for v in by.values() if len(set(v)) > 1)
        out["items_with_mixed_outcomes_across_trials"] = {"mixed": mixed, "items": len(by)}
    return out


def main():
    runs = sorted(p for p in (HERE / "runs").iterdir() if p.is_dir() and (p / "calls.jsonl").exists())
    res = [analyse(p) for p in runs]
    tot = collections.Counter()
    for r in res:
        for k in ("calls", "prompt_tokens", "completion_tokens", "reasoning_tokens"):
            tot[k] += r["usage"][k]
        tot["cost_usd"] += r["usage"]["cost_usd_list_price"] or 0
    smoke = HERE / "runs" / "smoke_20261201.json"
    if smoke.exists():
        for s in json.loads(smoke.read_text()):
            tot["calls"] += 1
            tot["prompt_tokens"] += s.get("prompt_tokens") or 0
            tot["completion_tokens"] += s.get("completion_tokens") or 0
    (HERE / "runs" / "measured.json").write_text(json.dumps({"runs": res, "totals": dict(tot)}, indent=1))
    L = ["# Chapter 4 real-model runs: measured results", "",
         "Generated by `analyse_runs.py` from the per-call records in this directory. Each run is one",
         "manifest on one pinned hosted model; nothing here is a stand-in result, and nothing here",
         "generalises beyond the model, date, rendering and items stated.", ""]
    for r in res:
        L += [f"## {r['experiment']} (manifest {r['manifest_sha256_12']})", "",
              f"Model `{r['model_pinned']}`, rendering {r['render']}, {r['items']} items x {r['trials']} trial(s), "
              f"max output {r['max_output_tokens']} tokens, request options {json.dumps(r['request_options'])}. "
              f"Usage: {r['usage']['calls']} calls, {r['usage']['prompt_tokens']:,} prompt tokens, "
              f"{r['usage']['completion_tokens']:,} output tokens ({r['usage']['reasoning_tokens']:,} reasoning); "
              f"list-price estimate US${r['usage']['cost_usd_list_price']}.", "",
              "| condition | n | wrong | rate | Wilson 95% | format failures | classes | mean prompt tokens |",
              "|---|---|---|---|---|---|---|---|"]
        for c in r["conditions"]:
            lo, hi = c["wilson95"]
            L.append(f"| {c['condition']} | {c['n']} | {c['wrong']} | {c['wrong_rate']:.1%} | {lo:.1%}–{hi:.1%} | "
                     f"{c['format_fail']} | {json.dumps(c['classes'])} | {c['mean_prompt_tokens']:,.0f} |")
        for t in r.get("paired", []):
            L.append(f"- paired {t['metric']}: {t['a']} vs {t['b']}: {t['pairs']} pairs, "
                     f"{t['a_good_b_bad']} worse / {t['a_bad_b_good']} better, exact McNemar p = {t['mcnemar_p']:.4g}, "
                     f"Holm reject at 0.05: {t['holm_reject_0.05']}")
        if "items_with_mixed_outcomes_across_trials" in r:
            m = r["items_with_mixed_outcomes_across_trials"]
            L.append(f"- items whose outcome differed between trials: {m['mixed']} of {m['items']}")
        L.append("")
    L += ["## Totals (all runs above plus the smoke calls)", "",
          f"{tot['calls']} calls, {tot['prompt_tokens']:,} prompt tokens, {tot['completion_tokens']:,} output tokens "
          f"(of which {tot['reasoning_tokens']:,} reasoning); list-price estimate US${tot['cost_usd']:.4f}.", ""]
    (HERE / "runs" / "MEASURED.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
