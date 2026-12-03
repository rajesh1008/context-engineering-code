"""Chapter 5 empirical track: what a provider's prompt cache actually bills for a stuffed corpus.

Sends the stuffed-all prompt of Section 5.2 to a real model, split into the shared corpus
prefix (everything before "## Claim facts") and the per-claim suffix, and records the
provider-reported uncached, cache-write and cache-read input tokens, latency and list-price
cost of each call. The answers are stored but NOT scored: the synthetic question text of the
stand-in corpus is not a natural-language question, so accuracy here would measure the
instrument, not the model (see Section 4.9 on instrument validity).

  python real_model_cache.py manifests/cache-haiku55.json            # plan only
  python real_model_cache.py manifests/cache-haiku55.json --execute  # makes calls
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import standin as S  # noqa: E402
from contextlab.empirical import load_manifest  # noqa: E402
from contextlab.empirical.adapters import AdapterError, make_adapter  # noqa: E402
from contextlab.instructions import count_tokens  # noqa: E402

SPLIT = "## Claim facts"
SYSTEM = "Answer the adjuster's question from the evidence provided."


def prompts(strategy: str, n: int) -> list[tuple[str, str, str]]:
    """(determination id, shared prefix, per-claim suffix) for the first n evaluation items."""
    out = []
    for t in S.run_all(S.pipeline(strategy), S.CORPUS.eval[:n]):
        text = t.rendered.text
        i = text.index(SPLIT)
        out.append((t.det.determination_id, text[:i], text[i:]))
    return out


def dataset_sha256(rows) -> str:
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def cost(rec: dict, t) -> float | None:
    if t.price_in_per_mtok is None:
        return None
    write_mult = 1.25                            # 5-minute cache write, provider list terms on the run date
    unc = rec["prompt_tokens"] - (rec["cache_read_tokens"] or 0) - (rec["cache_write_tokens"] or 0)
    return (unc * t.price_in_per_mtok + (rec["cache_write_tokens"] or 0) * t.price_in_per_mtok * write_mult
            + (rec["cache_read_tokens"] or 0) * (t.price_cached_in_per_mtok or t.price_in_per_mtok)
            + rec["completion_tokens"] * t.price_out_per_mtok) / 1e6


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--execute", action="store_true")
    ap.add_argument("--out", default=str(HERE / "runs"))
    a = ap.parse_args(argv)
    m = load_manifest(a.manifest)
    plan = m.extra["plan"]                       # [{"item": k, "cache_prefix": bool}, ...]
    rows = prompts(m.extra.get("strategy", "stuff all"), max(p["item"] for p in plan) + 1)
    if dataset_sha256(rows) != m.dataset_sha256:
        raise SystemExit(f"dataset hash mismatch: {dataset_sha256(rows)}")
    est = sum(count_tokens(rows[p["item"]][1] + rows[p["item"]][2]) for p in plan) * len(m.models)
    print(f"{m.experiment_id}: {len(plan) * len(m.models)} calls, about {est:,} counted prompt tokens "
          f"(stand-in counter); shared prefix {count_tokens(rows[0][1]):,} tokens; manifest {m.sha256()[:12]}")
    if not a.execute:
        print("plan only; add --execute to call the models named in the manifest")
        return None
    out = Path(a.out) / f"{m.experiment_id}-{m.sha256()[:12]}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(m.canonical())
    path = out / "calls.jsonl"
    with path.open("a") as fh:
        for t in m.models:
            ad = make_adapter(t)
            for k, p in enumerate(plan):
                did, prefix, suffix = rows[p["item"]]
                rec = {"experiment": m.experiment_id, "manifest_sha256": m.sha256(), "model_label": t.name,
                       "model_pinned": t.model, "step": k, "item": did, "cache_prefix": p["cache_prefix"],
                       "started_unix": time.time()}
                try:
                    c = ad.complete(SYSTEM, suffix, m.max_output_tokens, m.temperature, None,
                                    prefix=prefix, cache_prefix=p["cache_prefix"])
                except AdapterError as e:
                    rec.update(outcome="adapter_error", error=str(e)[:500])
                else:
                    rec.update(outcome="completed", text=c.text, prompt_tokens=c.prompt_tokens,
                               completion_tokens=c.completion_tokens, cache_read_tokens=c.cached_prompt_tokens,
                               cache_write_tokens=c.cache_write_tokens, latency_s=round(c.latency_s, 4),
                               stop_reason=c.stop_reason, model_reported=c.model_reported,
                               response_id=c.response_id)
                    rec["cost_usd_list"] = cost(rec, t)
                fh.write(json.dumps(rec) + "\n")
                print(json.dumps({k2: rec.get(k2) for k2 in ("step", "item", "cache_prefix", "outcome", "prompt_tokens",
                                                             "cache_write_tokens", "cache_read_tokens", "latency_s",
                                                             "cost_usd_list")}))
    return path


if __name__ == "__main__":
    main()
