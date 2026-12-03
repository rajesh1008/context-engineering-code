# Chapter 25: Enterprise Context Platform Architecture and Operations

**Part:** Part V

> Multitenant platform APIs, persistent SQLite/PostgreSQL stores, Docker Compose, Terraform IaC, Kubernetes NetworkPolicy, SLOs and operations.

## Chapter 25 Source Code (`chapters/ch25/src/`)

- [`src/ch45_conftest.py`](src/ch45_conftest.py)
- [`src/ch45_lab.py`](src/ch45_lab.py)
- [`src/ch45_lakeshore45.py`](src/ch45_lakeshore45.py)
- [`src/ch45_test_ch45.py`](src/ch45_test_ch45.py)
- [`src/ch46_conftest.py`](src/ch46_conftest.py)
- [`src/ch46_lab.py`](src/ch46_lab.py)
- [`src/ch46_lakeshore46.py`](src/ch46_lakeshore46.py)
- [`src/ch46_test_ch46.py`](src/ch46_test_ch46.py)
- [`src/service.py`](src/service.py)
- [`src/Dockerfile`](src/Dockerfile)
- [`src/docker-compose.yml`](src/docker-compose.yml)
- [`src/001_initial_context_schema.sql`](src/001_initial_context_schema.sql)
- [`src/main.tf`](src/main.tf)
- [`src/deployment.yaml`](src/deployment.yaml)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch25/run_chapter.py
pytest -q ch45 ch46
```
