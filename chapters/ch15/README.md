# Chapter 15: Durable Context, Checkpointing and Recovery

**Part:** Part III

> Durable checkpoint-and-replay execution, idempotency keys, compensating sagas and long-output context engineering.

## Code & Modules for Chapter 15

- **Legacy / core laboratory directories:** New Definitive Edition chapter
- **Enterprise `contextlab` modules & artefacts:**
- [`contextlab/runtime.py`](../../contextlab/runtime.py)
- [`contextlab/artifacts.py`](../../contextlab/artifacts.py)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch15/run_chapter.py
pytest -q contextlab/tests/test_enterprise_platform.py
```
