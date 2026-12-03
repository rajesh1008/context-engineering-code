# Chapter 5 real-model run (measured, not teaching-lab output)

`ch05-cache-haiku55-<manifest>/`: four calls to `claude-haiku-5-5`, 1 December 2026, sending the
stuffed-all prompt split into a shared corpus prefix and a per-claim suffix; calls 1-3 mark the
prefix for the provider's prompt cache, call 4 does not. Recorded per call: prompt tokens,
cache-write and cache-read tokens, latency, stop reason, list-price cost, raw text.

    python ch05/real_model_cache.py ch05/manifests/cache-haiku55.json            # plan
    python ch05/real_model_cache.py ch05/manifests/cache-haiku55.json --execute  # needs ANTHROPIC_API_KEY

Answers are not scored: the stand-in corpus's question text is generated from a word list and
is not a natural-language question. Usage: 199,297 prompt tokens, 256 output tokens, ~US$0.0124.
