# Chapter 06: Enterprise Knowledge Architecture and Data Quality

**Part:** Part II

> Source ownership, data contracts, six knowledge quality objectives, quarantine gates, deletion receipts and upstream defect propagation.

## Chapter 06 Source Code (`chapters/ch06/src/`)

- [`src/bitemporal.py`](src/bitemporal.py)
- [`src/conftest.py`](src/conftest.py)
- [`src/fullmix.py`](src/fullmix.py)
- [`src/inventory_lakeshore.py`](src/inventory_lakeshore.py)
- [`src/lab.py`](src/lab.py)
- [`src/sql_context.py`](src/sql_context.py)
- [`src/test_ch09.py`](src/test_ch09.py)
- [`src/test_ch09_bitemporal.py`](src/test_ch09_bitemporal.py)
- [`src/knowledge_quality.py`](src/knowledge_quality.py)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch06/run_chapter.py
pytest -q ch09
```
