# Chapter 4 real-model runs (measured, not teaching-lab output)

Every directory here is one executed manifest: `manifest.json` (canonical, hashed) and
`calls.jsonl` (one record per call: provider-reported tokens, stop reason, reasoning tokens,
latency, response id, raw text, score). All runs: model `claude-haiku-5-5` (Anthropic Messages
API), 1 December 2026, about 11:27-11:50 UTC. `smoke_20261201.json` holds the auth/smoke calls.

    python ch04/analyse_runs.py          # regenerates MEASURED.md and measured.json from calls.jsonl

| run | rendering | items x trials | reasoning | max output |
|---|---|---|---|---|
| pilot | v1 | 2 x 1 (4 conditions) | default | 48 |
| pilot2 | v1 | 2 x 1 (4 conditions) | disabled | 48 |
| subset | v1 | 30 x 1 (4 conditions) | disabled | 48 |
| repeat | v1 | 30 x 3 (unpadded) | disabled | 48 |
| v2-baseline | v2 | 30 x 2 (unpadded) | disabled | 48 |
| v2-think | v2 | 30 x 1 (unpadded) | default | 1024 |

Limitations: one model, one date, 30 determinations; the v1 rendering is not a valid
instrument for form-clause items (see `real_model_rot.decidable` and Section 4.9), so v1
accuracy rates are not accuracy. No padded condition has been run with v2. Not executed:
the four-condition v2 subset (~1.2M prompt tokens) and the full manifest (4,200 calls,
~63M tokens). Totals: 319 calls, 1,463,917 prompt tokens, 16,773 output tokens (7,732
reasoning), list-price estimate US$0.1548. No credentials are stored in any file here.
