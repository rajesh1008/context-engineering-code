# Chapter 03: How Models Process Context

**Part:** Part I

> Tokenisation, attention, RoPE, position interpolation, attention sinks, SSM hybrids and model-specific context processing.

## Chapter 03 Source Code (`chapters/ch03/src/`)

- [`src/cache_layout.py`](src/cache_layout.py)
- [`src/cag_snapshot.py`](src/cag_snapshot.py)
- [`src/calibrate.py`](src/calibrate.py)
- [`src/common.py`](src/common.py)
- [`src/embeddings.py`](src/embeddings.py)
- [`src/experiments.py`](src/experiments.py)
- [`src/fix_ablation.py`](src/fix_ablation.py)
- [`src/flip_probe.py`](src/flip_probe.py)
- [`src/kv_memory.py`](src/kv_memory.py)
- [`src/lab.py`](src/lab.py)
- [`src/order.py`](src/order.py)
- [`src/run_all.py`](src/run_all.py)
- [`src/standin.py`](src/standin.py)
- [`src/system_turn.py`](src/system_turn.py)
- [`src/test_ch03.py`](src/test_ch03.py)
- [`src/tokens.py`](src/tokens.py)
- [`src/variance.py`](src/variance.py)
- [`src/adapters.py`](src/adapters.py)
- [`src/inference_cache.py`](src/inference_cache.py)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch03/run_chapter.py
pytest -q ch03
```
