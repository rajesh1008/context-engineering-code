"""Run an experiment manifest and write one JSON line per call.

Every attempt is recorded with the same denominator: completed, overflow and
adapter_error outcomes are all kept. Analysis reads the JSONL; nothing is
summarised in memory only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable

from contextlab.errors import ContextOverflow
from .adapters import AdapterError


def run_trials(manifest, items: list, build: Callable, score: Callable, adapters: dict,
               out_dir: str | Path, conditions: Iterable[dict] | None = None) -> Path:
    """build(item, condition) -> (system, user); score(item, text) -> bool (True = wrong).

    adapters maps model label -> object with .complete(system, user, ...) or
    .complete_keyed(key). Returns the path of the JSONL file written.
    """
    out = Path(out_dir) / f"{manifest.experiment_id}-{manifest.sha256()[:12]}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(manifest.canonical())
    path = out / "calls.jsonl"
    conds = list(conditions if conditions is not None else manifest.conditions)
    with path.open("a") as fh:
        for target in manifest.models:
            ad = adapters[target.name]
            for ci, cond in enumerate(conds):
                for it in items:
                    system, user = build(it, cond)
                    for trial in range(manifest.trials):
                        rec = {"experiment": manifest.experiment_id, "manifest_sha256": manifest.sha256(),
                               "model_label": target.name, "model_pinned": target.model, "condition": cond,
                               "condition_index": ci, "item": getattr(it, "determination_id", str(it)),
                               "trial": trial, "started_unix": time.time()}
                        try:
                            if hasattr(ad, "complete_keyed"):
                                c = ad.complete_keyed((rec["item"], ci, trial))
                            else:
                                c = ad.complete(system, user, manifest.max_output_tokens,
                                                manifest.temperature, manifest.seed)
                        except ContextOverflow as e:
                            rec.update(outcome="overflow", attempted_tokens=e.attempted_tokens)
                        except AdapterError as e:
                            rec.update(outcome="adapter_error", error=str(e)[:500])
                        else:
                            # An empty answer cut off at the output limit (for example, hidden reasoning
                            # spent the whole budget) is kept as "truncated" and scored wrong, so the
                            # denominator never shrinks; it is also reported separately.
                            truncated = not (c.text or "").strip() and c.stop_reason in ("max_tokens", "length")
                            rec.update(outcome="truncated" if truncated else "completed", text=c.text,
                                       wrong=True if truncated else bool(score(it, c.text)),
                                       stop_reason=c.stop_reason, reasoning_tokens=c.reasoning_tokens,
                                       prompt_tokens=c.prompt_tokens, completion_tokens=c.completion_tokens,
                                       cached_prompt_tokens=c.cached_prompt_tokens, latency_s=round(c.latency_s, 4),
                                       model_reported=c.model_reported, response_id=c.response_id)
                        fh.write(json.dumps(rec) + "\n")
    return path


def summarise(path: str | Path, prices: dict | None = None) -> list[dict]:
    """Per (model, condition): attempts, outcomes, wrong rate with Wilson interval, tokens, latency, cost."""
    from .stats import wilson
    groups: dict = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        g = groups.setdefault((r["model_label"], r["condition_index"]), {"condition": r["condition"], "rows": []})
        g["rows"].append(r)
    out = []
    for (model, ci), g in sorted(groups.items()):
        rows = g["rows"]; n = len(rows)
        done = [r for r in rows if r["outcome"] in ("completed", "truncated")]
        errors = sum(r["outcome"] == "adapter_error" for r in rows)
        scored = n - errors                               # adapter errors are reported, not scored
        wrong = sum(r["wrong"] for r in done) + sum(r["outcome"] == "overflow" for r in rows)
        lo, hi = wilson(wrong, scored) if scored else (None, None)
        ptok = [r["prompt_tokens"] for r in done if r.get("prompt_tokens") is not None]
        lat = sorted(r["latency_s"] for r in done)
        s = {"model": model, "condition": g["condition"], "attempts": n, "completed": len(done),
             "overflow": sum(r["outcome"] == "overflow" for r in rows), "adapter_error": errors,
             "truncated": sum(r["outcome"] == "truncated" for r in rows),
             "wrong": wrong, "scored": scored,
             "wrong_rate": wrong / scored if scored else None, "wilson95": (lo, hi),
             "mean_prompt_tokens": sum(ptok) / len(ptok) if ptok else None,
             "p50_latency_s": lat[len(lat) // 2] if lat else None}
        if prices and model in prices and ptok:
            pin, pout = prices[model]
            ctok = sum(r.get("completion_tokens") or 0 for r in done)
            s["prompt_tokens_total"], s["completion_tokens_total"] = sum(ptok), ctok
            s["cost_usd"] = (sum(ptok) * pin + ctok * pout) / 1e6
        out.append(s)
    return out


def load_calls(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def paired_discordance(rows: list[dict], ci_a: int, ci_b: int, trial: int = 0,
                       key: str = "wrong") -> tuple[int, int, int]:
    """Pair rows of conditions a and b on (model, item) for one trial.

    Returns (n_pairs, b, c): b = items where a is good and b is bad, c = the reverse,
    where "bad" means rec[key] is truthy. Feed b and c to mcnemar_exact.
    """
    a = {(r["model_label"], r["item"]): r for r in rows if r["condition_index"] == ci_a and r["trial"] == trial}
    bb = {(r["model_label"], r["item"]): r for r in rows if r["condition_index"] == ci_b and r["trial"] == trial}
    keys = sorted(set(a) & set(bb))
    b = sum(1 for k in keys if not a[k].get(key) and bb[k].get(key))
    c = sum(1 for k in keys if a[k].get(key) and not bb[k].get(key))
    return len(keys), b, c


def usage_totals(rows: list[dict]) -> dict:
    """Provider-reported token totals over every row that returned usage."""
    t = {"calls": len(rows), "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
         "cached_prompt_tokens": 0}
    for r in rows:
        for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_prompt_tokens"):
            t[k] += r.get(k) or 0
    return t
