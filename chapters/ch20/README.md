# Chapter 20: Context Caching and Inference Infrastructure

**Part:** Part IV

> Prompt caching, exact KV-cache mathematics (MHA/GQA/MQA/FP8), PagedAttention, SGLang RadixAttention, continuous batching and disaggregated serving.

## Chapter 20 Source Code (`chapters/ch20/src/`)

- [`src/conftest.py`](src/conftest.py)
- [`src/lab.py`](src/lab.py)
- [`src/lakeshore34.py`](src/lakeshore34.py)
- [`src/test_ch34.py`](src/test_ch34.py)
- [`src/inference_cache.py`](src/inference_cache.py)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch20/run_chapter.py
pytest -q ch34
```
