# AutoGraphRS project context and plan

This is the compact handoff document for future work. The operational commands and
limits are in [README.md](README.md); the implementation and bundle configuration
are the source of truth. Check the current worktree before editing and never
overwrite unrelated changes.

## Objective and constraints

Build a Databricks-based bibliographic system that selects arXiv papers for a topic,
enriches and connects them using verifiable references, and lets a researcher
explore the resulting collection through a read-only agent and graph interface.
The graph explorer replaced the original Obsidian-vault objective; vault generation
is not implemented or part of the current roadmap.

Preserve the course environment versions, the existing Databricks Asset Bundle,
its `dev`, `acc` and `prd` targets, and the course `hello` job. Do not change
dependency versions, provisioned resources or deployment identities without an
explicit decision. Use environment configuration rather than inventing resource
names. Never commit credentials.

## Current architecture

```text
arXiv selection + PDFs -> Delta ingestion/enrichment
  -> external bibliography metadata -> embedding snapshot
  -> Lakebase pgvector publication -> evidence-backed citation graph
  -> approved views + Genie -> private App / MCP
  -> MLflow traces + HTTP telemetry -> AI/BI dashboard
```

| Area | Implemented behavior |
| --- | --- |
| Selection | arXiv relevance, submission date or last update date; date/category parameters; PDFs in a UC volume |
| Enrichment | LLM tags and summaries, Scholar references with OpenAlex fallback, external metadata and abstracts where available |
| Identity and graph | Exact identifier reconciliation; selected, external and unresolved nodes; directed `CITES` edges with evidence; no recursive expansion |
| Search | Title/abstract embeddings in immutable Delta snapshots; standard pgvector cosine HNSW, separate Lakebase schema per environment |
| Assistant | Private app, fixed approved collection, bounded read-only tools and MCP; Genie for aggregate collection analytics |
| Explorer | Page-local similarity, shared tags or citation edges; up to 1,500 nodes per page and explicit edge/neighborhood limits |
| Operations | Bundle jobs for ingestion, setup, refresh, shutdown and manual evaluation; per-environment monitoring dashboard |

Selected paper count is not total graph node count. Local incoming citations are
not global citation metrics. Similarity does not prove a citation or identity.
External abstracts and references may be absent or incomplete.

## State and invariants

- Delta publication registries, explicit IDs and validation keep runs, bibliography
  snapshots, embeddings and graph builds separate. Do not replace these with
  implicit “latest” lookups or silently accept partial results.
- PDF files belong to isolated runs in the configured UC volume. Retrying failed
  ingestion must preserve the original run parameters; a new orchestration creates
  a new collection.
- No distributed transaction spans PostgreSQL and Delta. Search publication verifies
  and can reuse the committed PostgreSQL snapshot on retry.
- The app is pinned to one approved collection until reconfigured and restarted.
  SQL, Genie and Gateway use authorized user credentials; Lakebase uses the app
  identity. No fallback between identities or model-authored arbitrary SQL in the
  assistant. Genie itself operates on the curated views with its own authorization.
- Treat retrieved paper and tool text as untrusted data. Never invent references,
  hide meaningful truncation or treat similarity as evidence of citation.
- MLflow traces record conversations and tool activity. The dashboard's manual
  LLM judge scores relevance only; it is not a scientific correctness or grounding
  evaluation. HTTP telemetry measures requests reaching the process, not proxy or
  network failures. Both can carry privacy and cost implications.
- In acc/prd, job and dashboard ACLs, deployed-file ACLs, Unity Catalog, experiment,
  volume and Lakebase permissions are separate. Verify grants for each identity.

## Resource and deployment map

- [autograph_pipeline.job.yml](resources/autograph_pipeline.job.yml):
  ingestion → bibliography enrichment → embeddings → search publication → graph.
  Task values carry exact snapshot and run IDs.
- [assistant_orchestrator.job.yml](resources/assistant_orchestrator.job.yml):
  execute pipeline, resolve output, stop app, configure approved collection and
  start or deploy the app. A failed cutover may leave it stopped.
- [bibliographic_assistant.yml](resources/bibliographic_assistant.yml): app,
  telemetry destinations and setup job.
- [assistant_shutdown.job.yml](resources/assistant_shutdown.job.yml): scheduled
  shutdown at 13:00 and 20:00 Europe/Rome; no automatic start.
- [assistant_monitoring.yml](resources/assistant_monitoring.yml): dashboard and
  manual relevance evaluation job; no evaluation or dashboard schedule.
- [cd.yml](.github/workflows/cd.yml): manual promotion from `main`, acceptance
  first, then approved production deployment and refresh.

The user has reported successful production CD and a working dev dashboard.
Do not treat this as proof of all future deployments, ACLs or model quality;
verify changes in the relevant target.

## Future work, not implemented

- Additional bibliographic sources such as PubMed through source/provider
  abstractions, with explicit provenance and coverage.
- Global citation/download ranking, journal scoring and additional selection
  criteria, subject to reliable sources and separate evaluation.
- Author relationships, persisted thematic/similarity edges or other graph types,
  if explicitly prioritized; current derived explorer edges are not persisted.
- Groundedness, citation correctness and retrieval evaluation, including a
  representative dataset and human calibration if desired. The existing relevance
  judge alone cannot establish scientific correctness.
- Explicit retention/cleanup policies for snapshots, Lakebase tables and other
  setup-created resources; do not delete data automatically without approval.

## Resuming work

1. Read this file, [README.md](README.md), relevant code and bundle resources.
2. Inspect `git status` and preserve existing changes.
3. Verify behavior using focused tests and, where required, the actual workspace
   and identity. Tests and `bundle validate` do not prove deployed permissions.
4. Update this document and the README when architecture or operation changes.
