# Chapter 14: Distributed Context State and Consistency

**Part:** Part III

> MVCC snapshot isolation, optimistic concurrency control, event time vs processing time watermarks, CDC and transactional outbox.

## Chapter 14 Source Code (`chapters/ch14/src/`)

- [`src/conftest.py`](src/conftest.py)
- [`src/lab.py`](src/lab.py)
- [`src/lakeshore24.py`](src/lakeshore24.py)
- [`src/test_ch24.py`](src/test_ch24.py)
- [`src/runtime.py`](src/runtime.py)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch14/run_chapter.py
pytest -q ch24
```
