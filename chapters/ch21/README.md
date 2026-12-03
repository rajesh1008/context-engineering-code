# Chapter 21: Tool Context, MCP and Secure Action Execution

**Part:** Part V

> Workspaces, executable MCP server/client, OAuth 2.1 RFC 8707 audience binding, no token passthrough and execution-time TOCTOU action verification.

## Chapter 21 Source Code (`chapters/ch21/src/`)

- [`src/ch25_checks.py`](src/ch25_checks.py)
- [`src/ch25_conftest.py`](src/ch25_conftest.py)
- [`src/ch25_gold_jedi.py`](src/ch25_gold_jedi.py)
- [`src/ch25_lab.py`](src/ch25_lab.py)
- [`src/ch25_tasks25.py`](src/ch25_tasks25.py)
- [`src/ch25_test_ch25.py`](src/ch25_test_ch25.py)
- [`src/ch26_checks.py`](src/ch26_checks.py)
- [`src/ch26_conftest.py`](src/ch26_conftest.py)
- [`src/ch26_lab.py`](src/ch26_lab.py)
- [`src/ch26_lakeshore26.py`](src/ch26_lakeshore26.py)
- [`src/ch26_test_ch26.py`](src/ch26_test_ch26.py)
- [`src/protocols.py`](src/protocols.py)
- [`src/actions.py`](src/actions.py)
- [`src/security.py`](src/security.py)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch21/run_chapter.py
pytest -q ch25 ch26
```
