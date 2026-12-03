# Chapter 05: Instruction Engineering and In-Context Learning

**Part:** Part I

> Instruction hierarchies, skills, rulebooks, demonstration engineering, MMR diversity, contamination detection and 2×2×2 factorial ablations.

## Chapter 05 Source Code (`chapters/ch05/src/`)

- [`src/ch06_calibrate.py`](src/ch06_calibrate.py)
- [`src/ch06_ci_gate.py`](src/ch06_ci_gate.py)
- [`src/ch06_explore.py`](src/ch06_explore.py)
- [`src/ch06_gate_stats.py`](src/ch06_gate_stats.py)
- [`src/ch06_lab.py`](src/ch06_lab.py)
- [`src/ch06_standin.py`](src/ch06_standin.py)
- [`src/ch06_test_ch06.py`](src/ch06_test_ch06.py)
- [`src/ch06_test_ch06_ci_gate.py`](src/ch06_test_ch06_ci_gate.py)
- [`src/ch06_test_ch06_gate_stats.py`](src/ch06_test_ch06_gate_stats.py)
- [`src/ch07_calibrate.py`](src/ch07_calibrate.py)
- [`src/ch07_common.py`](src/ch07_common.py)
- [`src/ch07_compile_demo.py`](src/ch07_compile_demo.py)
- [`src/ch07_explore.py`](src/ch07_explore.py)
- [`src/ch07_lab.py`](src/ch07_lab.py)
- [`src/ch07_production_seeds.py`](src/ch07_production_seeds.py)
- [`src/ch07_standin.py`](src/ch07_standin.py)
- [`src/ch07_test_ch07.py`](src/ch07_test_ch07.py)
- [`src/ch07_test_ch07_compiler.py`](src/ch07_test_ch07_compiler.py)
- [`src/ch07_test_ch07_production_seeds.py`](src/ch07_test_ch07_production_seeds.py)
- [`src/ch08_calibrate.py`](src/ch08_calibrate.py)
- [`src/ch08_ci_rulebook.py`](src/ch08_ci_rulebook.py)
- [`src/ch08_explore.py`](src/ch08_explore.py)
- [`src/ch08_gate.py`](src/ch08_gate.py)
- [`src/ch08_lab.py`](src/ch08_lab.py)
- [`src/ch08_lineage.py`](src/ch08_lineage.py)
- [`src/ch08_standin.py`](src/ch08_standin.py)
- [`src/ch08_test_ch08.py`](src/ch08_test_ch08.py)
- [`src/ch08_test_ch08_lineage.py`](src/ch08_test_ch08_lineage.py)
- [`src/ch08_use_rulebook.py`](src/ch08_use_rulebook.py)
- [`src/demonstrations.py`](src/demonstrations.py)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch05/run_chapter.py
pytest -q ch06 ch07 ch08
```
