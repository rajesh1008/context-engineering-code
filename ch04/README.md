# Chapter 4 code: context rot

> **Stand-in note.** Every model here is a deterministic `SimulatedModel` (standin.py); the
> corpus (378 spans, 22,326 tokens) and the 200 determinations are synthetic. Each model
> reduces a determination to two margins (rival clause, look-alike) that length noise, a
> position weight and look-alike pull can overturn. `calibrate.py` fits the per-determination
> margins once so the stand-ins reproduce the chapter's illustrative profile; the result is
> committed as `calibration.json`. Prices (US$ per million tokens) and lookup minutes are
> illustrative lab constants, not any provider's figures.

| File | What it does |
| --- | --- |
| `standin.py` | corpus, determinations, padding (`neutral`, `lookalike`), Budgeter, `SimulatedModel`, `Pipeline` |
| `calibrate.py` | fits `calibration.json` (run once; about 15 s) |
| `lab.py` | Sections 4.2, 4.3, 4.5 and 4.7: writes `output.txt` and the CSVs behind Figures 4.1-4.5, 4.8, 4.9, 4.12 |
| `verify_ch04.py` | A: scoreboard model on 200 determinations, with and without the cap; B: Listing 4.1 |
| `monitor_ch04.py` | Listing 4.8, the two-point check |
| `terminal_states.py` | Section 4.4 stand-in agent and terminal states |
| `instruction_drift.py` | Section 4.6 drift check and probes |
| `../contextlab/diagnostics.py` | `rot_curve`, `knee` (Listings 4.5-4.7) and the clash/confusion/distraction/rot checks |
| `test_ch04.py` | `python -m pytest 04-code/ch04 -q` |

## Empirical track (C070R008)

`real_model_rot.py` runs the chapter's rot, distraction and position conditions
against real hosted or locally served models through `contextlab.empirical`.

    python ch04/real_model_rot.py ch04/manifests/rot_sweep.example.json             # plan only, no calls
    python ch04/real_model_rot.py ch04/manifests/rot_sweep.example.json --items 20 --execute

Replace the placeholder model identifiers with pinned identifiers first. Hosted
APIs read their key from the environment variable named in the manifest. Each
run writes `runs/<experiment>-<manifest hash>/calls.jsonl` and `manifest.json`.

Status: the adapters, runner and statistics are tested offline
(`test_ch04_empirical.py`, including a local stub HTTP server). **No real-model
run has been executed for this repository and no real-model results are shipped.**
The printed stand-in outputs (`output.txt`, `*.csv`, `*.out`) are unchanged.

`test_ch04_r008.py` covers the guarded repairs printed in the book: typed
`ContextOverflow` in `measure_rot` (Listing 4.6), the guarded `knee`
(Listing 4.7) and the successor-aware `instruction_drift` (Listing 4.3).

## Executed real-model runs (C070R009)

`runs/` holds measured runs on one hosted model (see `runs/README.md`); they are kept apart from
the teaching-lab outputs and are regenerated into `runs/MEASURED.md` by `analyse_runs.py`.
`real_model_rot.py` has two renderings: `v1` (the original) and `v2`, which states the cause of
loss, what each provision grants or excludes, and the precedence rule; `decidable()` lists the
five determinations v2 still cannot decide. Tests: `test_ch04_r009_empirical.py` (offline stub).
