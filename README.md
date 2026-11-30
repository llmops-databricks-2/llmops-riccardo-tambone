# AutoGraphRS

AutoGraphRS is a Databricks LLMOps project for building and exploring a bibliographic
collection. It searches arXiv, downloads selected papers, enriches metadata, builds a
citation graph and makes the approved collection available through a private
Databricks App. The app combines a read-only assistant with an interactive graph
explorer. A separate AI/BI dashboard monitors the assistant and HTTP traffic.

The [project plan](PROJECT_PLAN.md) describes the architecture, invariants and
potential extensions. This README covers operation and current limitations.

## Architecture

1. The pipeline searches arXiv using a topic and selection parameters, downloads PDFs
   to a Unity Catalog volume and writes paper metadata and enrichment to Delta.
2. Bibliographic references are collected from Semantic Scholar, with OpenAlex as
   fallback when Scholar returns no references. External work metadata and abstracts
   are enriched where available. Provider coverage is incomplete and is recorded;
   citations are never invented by the LLM.
3. Title and, when available, abstract embeddings are stored as Delta snapshots and
   published to Lakebase PostgreSQL using standard pgvector and a cosine HNSW index.
4. The graph builder publishes `selected`, `external` and `unresolved` nodes and
   evidence-backed, directed `CITES` edges. It does not recursively expand citations.
5. The assistant uses approved views and search publications. Genie handles aggregate
   collection analytics; the app also exposes read-only tools through MCP.

Only the initially selected arXiv papers count toward `num_papers`; cited works can
make the graph much larger. Local citation counts are not global citation counts.
Similarity and shared tags are calculated for the explorer and are not persisted
citation edges. The earlier Obsidian export is not the current project objective.

## Repository

| Path | Purpose |
| --- | --- |
| [project_config.yml](project_config.yml) | Environment-specific catalog, schema, volume, model, warehouse and Lakebase configuration |
| [databricks.yml](databricks.yml), [resources/](resources/) | Asset Bundle targets, jobs, app, dashboard and notebooks |
| [src/autographrs/](src/autographrs/) | Pipeline, enrichment, graph, embeddings and assistant |
| [src/arxiv_curator/](src/arxiv_curator/) | Course configuration and shared utilities |
| [tests/](tests/) | Automated tests |
| [.github/workflows/](.github/workflows/) | CI and manual acceptance-to-production release |

The bundle retains the course `hello` job and the `dev`, `acc`, and `prd` targets.
Python and package versions are defined by [pyproject.toml](pyproject.toml) and
[uv.lock](uv.lock); do not change them merely to deploy.

## Prerequisites

- Python 3.12, `uv`, the Databricks CLI and workspace authentication.
- Access to the configured Unity Catalog schema and an `arxiv_files` volume,
  SQL warehouse, Gateway models, existing MLflow experiment and Lakebase project.
- Appropriate identity, network and database privileges for each job and app
  service principal. Provisioning a bundle alone does not grant all data access.
- The app requires Databricks user authorization for `sql`, `genie` and
  `ai-gateway`; users may need to consent when opening it. Lakebase uses the
  app service principal, not the forwarded user identity.
- Existing MLflow trace tables and permission to use them; App telemetry also
  needs its configured Unity Catalog destinations and write permissions.

See [project_config.yml](project_config.yml) and [databricks.yml](databricks.yml)
for actual resource names. The assistant setup validates the approved collection,
creates curated views and configures Genie and necessary permissions; it requires
an authorized setup identity. API credentials, if used, must be supplied through
appropriate secrets, never committed to the repository.

## Develop and deploy to dev

From the repository root:

```powershell
uv sync --extra dev --extra ci --extra app
uv run pre-commit install
databricks bundle validate -t dev
databricks bundle deploy -t dev
```

`bundle deploy` deploys all bundle resources in the current worktree. To create a
collection and configure/start the assistant, run the orchestrator:

```powershell
databricks bundle run -t dev refresh_assistant --params "topic=graph neural networks,num_papers=10"
```

Its parameters are `topic`, `num_papers`, `ranking_criteria`, `criteria_date`,
`categories` and `deploy_revision`. Defaults are defined in
[assistant_orchestrator.job.yml](resources/assistant_orchestrator.job.yml).
For a comma-separated topic, use the Jobs UI or another parameter passing method
that preserves the complete value; commas also delimit `--params` entries.
The pipeline supports arXiv `relevance`, `lastUpdatedDate` and `submittedDate`
ranking; citation or download ranking is not implemented.

The orchestrator runs the pipeline, resolves its exact output IDs, stops the app,
configures the resulting collection, then starts the app. A failure during cutover
can leave the app stopped. Refreshing data normally starts the existing app revision;
set `deploy_revision=true` when the new bundled app revision must be deployed.
For an already configured app, deploy the current app code separately:

```powershell
databricks bundle run -t dev bibliographic_assistant
databricks bundle open -t dev assistant_monitoring
```

The app's scheduled shutdown runs at 13:00 and 20:00 Europe/Rome in every target,
including dev. It does not start the app automatically or stop the warehouse or
Lakebase. Starting the app and running jobs may incur costs.

## Graph explorer

Search by title, author or tag, filter by node type, and inspect node details. Choose
one relation at a time: direct citations, shared tags or cosine similarity. Each
page contains up to 1,500 nodes, selected nodes first; relationships are computed
only among visible nodes. The explorer reports further pages and truncation:
citations are limited to 500 and tag edges to 2,000 per page. Expanding one paper's
citation neighborhood has a separate limit of 99 neighbors.

For similarity, `k` defaults to 1 and ranges from 1 to 5. Each visible node with an
embedding selects up to `k` most similar visible nodes with embeddings. The graph
shows the union of those choices, so a node can have more than `k` edges. There is
no minimum similarity threshold: an edge does not imply a citation or necessarily
strong similarity. Nodes without embeddings have no similarity edges.

## Monitoring and evaluation

The environment-specific AI/BI dashboard reads existing `llmops_otel_spans` and
`llmops_otel_annotations` tables. It shows assistant trace volume, errors, latency,
token coverage, response presence and relevance feedback when available. Missing
data is not a zero value. A non-empty response is not proof of correctness.

The manual `evaluate_assistant` job evaluates successful, not-yet-judged traces;
`max_traces` defaults to 10 and accepts 1–100. The LLM judge assesses relevance
only, not scientific correctness or grounding; it is not calibrated by human
review and can be wrong. The job sends trace input and output to the judge and may
incur model, warehouse and compute costs. There is no scheduled evaluation, alert
or dashboard refresh. Refresh the dashboard manually for recent results; cached
results and telemetry ingestion may lag.

HTTP telemetry records route, method, status and duration for requests reaching
the app, including rejected requests. It does not count failures before the app
or record request contents in these metrics. Delta histograms are exported roughly
every 30 seconds; data can be delayed or lost at shutdown. App logs and MLflow
traces can contain sensitive data: restrict access and account for ingestion costs.

## Release and access

The manual CD workflow deploys the same `main` revision to `acc`, then to `prd`
after the configured approval. Acceptance deploys bundle resources; production
also runs `refresh_assistant` with `deploy_revision=true`, creating a new
collection and deploying the app revision. Review the workflow inputs and expected
costs before release. See [cd.yml](.github/workflows/cd.yml) and
[deploy-environment.yml](.github/workflows/deploy-environment.yml).

In `acc` and `prd`, bundle ACLs grant the configured owner `CAN_VIEW` on jobs and
`CAN_MANAGE_RUN` on the manual evaluation job. The dashboard grants `CAN_RUN`.
CD grants `CAN_READ` to the owner's deployed `files` directory, not bundle state
or artifacts. These ACLs do not replace Unity Catalog, volume, experiment, trace,
warehouse, model or Lakebase privileges. Verify each separately; Lakebase schemas
and snapshot tables can be created during publication and need suitable read grants.

## Data integrity and operations

- A new ingestion creates a distinct `run_id`; completed runs and graph, bibliography
  and embedding snapshots are not implicitly replaced by another run. Publication
  registries and explicit IDs protect readers from incomplete or mixed snapshots.
- The standalone ingestion job always starts a new run. Failed ingestion retries
  require the original ID and parameters via the separate notebook; forced
  interruption can leave a run marked `RUNNING` and requires careful reconciliation.
- The Lakebase index is an operational copy of Delta embeddings. Its publication
  is separate from the Delta registry; retries validate and reuse existing data.
  `embedding_revision` is a manually maintained routing revision, not a model pin.
- Provider outages, missing abstracts and partially indexed references are surfaced
  as statuses or warnings. An indexed bibliography is not proof of complete coverage.
- App setup binds a single approved collection until restart. SQL/Genie/Gateway
  calls use the authorized user; vector reads use the app identity. The assistant
  is read-only and has bounded tool calls, output and execution budgets.
- Bundle removal does not automatically clean up every setup-created Genie space,
  database role, view, snapshot or stored data. Inspect dependencies before cleanup.

## Tests

```powershell
uv run pytest
uv run pre-commit run --all-files
databricks bundle validate -t dev
```

Local tests do not establish remote ACLs, OAuth consent, service-principal network
access or model quality. Verify those in the target environment.
