# The Context Engineering Handbook for LLMs and AI Agents — Companion Code

Official companion repository for **The Context Engineering Handbook for LLMs and AI Agents** (Definitive & Visual Editions) by **Rajesh Ranjan Mahapatra**.

- **30 chapter-wise workspaces:** [`chapters/ch01/`](chapters/ch01/) through [`chapters/ch30/`](chapters/ch30/)
- **Enterprise `contextlab` platform:** [`contextlab/`](contextlab/) (24 modules covering constrained optimisation, ContextIR, formal contracts, TLA+, BM25/IVF-PQ/MaxSim, bitemporal SHACL/PROV-O graphs, MVCC/OCC/Outbox, MCP OAuth 2.1, A2A v1.0, TOCTOU action boundaries, OpenTelemetry GenAI, resilience, economics and benchmarks)
- **Formal specification:** [`specs/ContextAdmission.tla`](specs/ContextAdmission.tla)
- **Deployable reference stack:** [`deploy/`](deploy/) (Dockerfile, docker-compose, SQL DDL, OpenTelemetry Collector, Terraform, Kubernetes)
- **Five-level mastery capstone:** [`capstone/mastery_capstone.py`](capstone/mastery_capstone.py)
- **Legacy chapter labs preserved intact:** `ch01/` through `ch51/` (100% backward compatibility)

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Run any individual chapter from the 30-chapter edition:

```bash
python3 chapters/ch01/run_chapter.py
python3 chapters/ch30/run_chapter.py
```

## Chapter-Wise Code Map (Chapters 01 to 30)

| Chapter | Part | Workspace | Core Lab Directories | Key `contextlab` Modules |
|---|---|---|---|---|
| **Ch 01** | Part I | [The Discipline of Context Engineering](chapters/ch01/) | `ch01/`, `ch02/` | `contextlab/ir.py`, `contextlab/compiler/enterprise.py` |
| **Ch 02** | Part I | [Mathematical Foundations and Information Optimisation](chapters/ch02/) | `contextlab/` | `contextlab/utility.py` |
| **Ch 03** | Part I | [How Models Process Context](chapters/ch03/) | `ch03/` | `contextlab/adapters.py`, `contextlab/inference_cache.py` |
| **Ch 04** | Part I | [Context Rot, Long-Context Models and Effective Capacity](chapters/ch04/) | `ch04/`, `ch05/` | `contextlab/benchmarks.py` |
| **Ch 05** | Part I | [Instruction Engineering and In-Context Learning](chapters/ch05/) | `ch06/`, `ch07/`, `ch08/` | `contextlab/demonstrations.py` |
| **Ch 06** | Part II | [Enterprise Knowledge Architecture and Data Quality](chapters/ch06/) | `ch09/` | `contextlab/knowledge_quality.py` |
| **Ch 07** | Part II | [Document Intelligence, Chunking and Multimodal Ingestion](chapters/ch07/) | `ch10/`, `ch11/` | `contextlab/knowledge_quality.py` |
| **Ch 08** | Part II | [Embeddings, Indexes and Information Retrieval](chapters/ch08/) | `ch12/`, `ch13/`, `ch14/` | `contextlab/retrieval/advanced.py` |
| **Ch 09** | Part II | [Hybrid, Adaptive and Agentic Retrieval](chapters/ch09/) | `ch18/`, `ch20/` | `contextlab/retrieval/advanced.py` |
| **Ch 10** | Part II | [Structured Data, Ontologies and Temporal Context Graphs](chapters/ch10/) | `ch15/`, `ch16/`, `ch17/` | `contextlab/temporal.py`, `contextlab/constraints.py` |
| **Ch 11** | Part III | [Agent Memory Architecture](chapters/ch11/) | `ch21/`, `ch22/` | `contextlab/personalisation.py` |
| **Ch 12** | Part III | [Memory Lifecycle, Consolidation and Personalisation](chapters/ch12/) | `ch23/` | `contextlab/personalisation.py` |
| **Ch 13** | Part III | [Human Intent, Conversation and Context Elicitation](chapters/ch13/) | `ch27/` | `contextlab/interaction.py` |
| **Ch 14** | Part III | [Distributed Context State and Consistency](chapters/ch14/) | `ch24/` | `contextlab/runtime.py` |
| **Ch 15** | Part III | [Durable Context, Checkpointing and Recovery](chapters/ch15/) | `contextlab/` | `contextlab/runtime.py`, `contextlab/artifacts.py` |
| **Ch 16** | Part IV | [Context Schemas, Intermediate Representations and Compiler Architecture](chapters/ch16/) | `ch31/` | `contextlab/ir.py`, `contextlab/epistemic.py` |
| **Ch 17** | Part IV | [Authority, Admission and Formal Context Correctness](chapters/ch17/) | `contextlab/` | `contextlab/constraints.py`, `specs/ContextAdmission.tla` |
| **Ch 18** | Part IV | [Budgeting, Selection, Ordering and Compression](chapters/ch18/) | `ch32/`, `ch33/`, `ch36/` | `contextlab/utility.py`, `contextlab/compiler/enterprise.py` |
| **Ch 19** | Part IV | [Model-Specific Rendering and Context Interoperability](chapters/ch19/) | `ch28/` | `contextlab/adapters.py` |
| **Ch 20** | Part IV | [Context Caching and Inference Infrastructure](chapters/ch20/) | `ch34/` | `contextlab/inference_cache.py` |
| **Ch 21** | Part V | [Tool Context, MCP and Secure Action Execution](chapters/ch21/) | `ch25/`, `ch26/` | `contextlab/protocols.py`, `contextlab/actions.py` |
| **Ch 22** | Part V | [Multi-Agent Context, A2A and Agent Harnesses](chapters/ch22/) | `ch47/`, `ch48/` | `contextlab/protocols.py`, `contextlab/runtime.py` |
| **Ch 23** | Part V | [Multimodal, Real-Time, Multilingual and Web-Native Context](chapters/ch23/) | `ch19/` | `contextlab/retrieval/advanced.py` |
| **Ch 24** | Part V | [Context Security, Privacy and Governance](chapters/ch24/) | `ch37/`, `ch38/`, `ch44/` | `contextlab/security.py` |
| **Ch 25** | Part V | [Enterprise Context Platform Architecture and Operations](chapters/ch25/) | `ch45/`, `ch46/` | `contextlab/service.py`, `deploy/Dockerfile` |
| **Ch 26** | Part VI | [Context Evaluation, Benchmarks and Statistical Inference](chapters/ch26/) | `ch39/`, `ch40/`, `ch43/` | `contextlab/evaluation.py`, `contextlab/benchmarks.py` |
| **Ch 27** | Part VI | [Failure Diagnosis, Observability and Reliability Engineering](chapters/ch27/) | `ch29/`, `ch30/`, `ch41/`, `ch42/` | `contextlab/observability.py`, `contextlab/resilience.py` |
| **Ch 28** | Part VI | [Context Economics, Architecture Selection and Migration](chapters/ch28/) | `ch35/` | `contextlab/economics.py` |
| **Ch 29** | Part VI | [Emerging Research and Advanced Context Systems](chapters/ch29/) | `ch51/` | `contextlab/benchmarks.py` |
| **Ch 30** | Part VI | [The Enterprise contextlab Mastery Capstone](chapters/ch30/) | `ch50/` | `capstone/mastery_capstone.py`, `contextlab/tests/test_enterprise_platform.py` |
