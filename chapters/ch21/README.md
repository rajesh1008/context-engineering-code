# Chapter 21: Tool Context, MCP and Secure Action Execution

**Part:** Part V

> Workspaces, executable MCP server/client, OAuth 2.1 RFC 8707 audience binding, no token passthrough and execution-time TOCTOU action verification.

## Code & Modules for Chapter 21

- **Legacy / core laboratory directories:** [`ch25/`](../../ch25/), [`ch26/`](../../ch26/)
- **Enterprise `contextlab` modules & artefacts:**
- [`contextlab/protocols.py`](../../contextlab/protocols.py)
- [`contextlab/actions.py`](../../contextlab/actions.py)
- [`contextlab/security.py`](../../contextlab/security.py)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch21/run_chapter.py
pytest -q ch25 ch26
```
