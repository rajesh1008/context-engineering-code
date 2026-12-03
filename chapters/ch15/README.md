# Chapter 15: Durable Context, Checkpointing and Recovery

**Part:** Part III

> Durable checkpoint-and-replay execution, idempotency keys, compensating sagas and long-output context engineering.

## Chapter 15 Source Code (`chapters/ch15/src/`)

- [`src/runtime.py`](src/runtime.py)
- [`src/artifacts.py`](src/artifacts.py)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch15/run_chapter.py
pytest -q contextlab/tests/test_enterprise_platform.py
```
