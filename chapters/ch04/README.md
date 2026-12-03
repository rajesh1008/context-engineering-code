# Chapter 04: Context Rot, Long-Context Models and Effective Capacity

**Part:** Part I

> Distraction, interference, positional effects, long-context training, RULER/NoLiMa/LongBench v2 and long-context versus retrieval decisions.

## Chapter 04 Source Code (`chapters/ch04/src/`)

- [`src/ch04_analyse_runs.py`](src/ch04_analyse_runs.py)
- [`src/ch04_calibrate.py`](src/ch04_calibrate.py)
- [`src/ch04_instruction_drift.py`](src/ch04_instruction_drift.py)
- [`src/ch04_lab.py`](src/ch04_lab.py)
- [`src/ch04_monitor_ch04.py`](src/ch04_monitor_ch04.py)
- [`src/ch04_real_model_rot.py`](src/ch04_real_model_rot.py)
- [`src/ch04_standin.py`](src/ch04_standin.py)
- [`src/ch04_terminal_states.py`](src/ch04_terminal_states.py)
- [`src/ch04_test_ch04.py`](src/ch04_test_ch04.py)
- [`src/ch04_test_ch04_empirical.py`](src/ch04_test_ch04_empirical.py)
- [`src/ch04_test_ch04_r008.py`](src/ch04_test_ch04_r008.py)
- [`src/ch04_test_ch04_r009_empirical.py`](src/ch04_test_ch04_r009_empirical.py)
- [`src/ch04_verify_ch04.py`](src/ch04_verify_ch04.py)
- [`src/ch05_benchmark.py`](src/ch05_benchmark.py)
- [`src/ch05_calibrate.py`](src/ch05_calibrate.py)
- [`src/ch05_change_rate.py`](src/ch05_change_rate.py)
- [`src/ch05_explore.py`](src/ch05_explore.py)
- [`src/ch05_families.py`](src/ch05_families.py)
- [`src/ch05_lab.py`](src/ch05_lab.py)
- [`src/ch05_real_model_cache.py`](src/ch05_real_model_cache.py)
- [`src/ch05_scoreboard_ch05.py`](src/ch05_scoreboard_ch05.py)
- [`src/ch05_spec_corpus.py`](src/ch05_spec_corpus.py)
- [`src/ch05_standin.py`](src/ch05_standin.py)
- [`src/ch05_test_ch05.py`](src/ch05_test_ch05.py)
- [`src/ch05_test_ch05_r009_cache.py`](src/ch05_test_ch05_r009_cache.py)
- [`src/ch05_why_wrong.py`](src/ch05_why_wrong.py)
- [`src/benchmarks.py`](src/benchmarks.py)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch04/run_chapter.py
pytest -q ch04 ch05
```
