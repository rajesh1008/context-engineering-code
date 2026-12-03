# Chapter 25: Enterprise Context Platform Architecture and Operations

**Part:** Part V

> Multitenant platform APIs, persistent SQLite/PostgreSQL stores, Docker Compose, Terraform IaC, Kubernetes NetworkPolicy, SLOs and operations.

## Code & Modules for Chapter 25

- **Legacy / core laboratory directories:** [`ch45/`](../../ch45/), [`ch46/`](../../ch46/)
- **Enterprise `contextlab` modules & artefacts:**
- [`contextlab/service.py`](../../contextlab/service.py)
- [`deploy/Dockerfile`](../../deploy/Dockerfile)
- [`deploy/docker-compose.yml`](../../deploy/docker-compose.yml)
- [`deploy/migrations/001_initial_context_schema.sql`](../../deploy/migrations/001_initial_context_schema.sql)
- [`deploy/terraform/main.tf`](../../deploy/terraform/main.tf)
- [`deploy/k8s/deployment.yaml`](../../deploy/k8s/deployment.yaml)

## Run Offline (Zero API Spend)

```bash
python3 chapters/ch25/run_chapter.py
pytest -q ch45 ch46
```
