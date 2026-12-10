# MLPilot architecture

This describes what is built and what is planned. Anything not covered by a test is marked `planned (#N)`, where N is the GitHub issue. The reasons behind the main choices are in [`docs/adr/`](adr/README.md); the product direction is in [`ROADMAP.md`](ROADMAP.md).

## Components

```mermaid
flowchart LR
    UI["Web UI<br/>React + Vite<br/>frontend/"] -->|"HTTP + local token<br/>/api/v1/projects/..."| API["API<br/>FastAPI<br/>backend/app/"]
    API --> Jobs["Job runner<br/>backend/app/jobs/"]
    API --> Meta[("Metadata DB<br/>SQLite or Postgres<br/>Alembic migrations")]
    Jobs --> Meta
    Jobs --> Agent["Experiment loop<br/>backend/ml/agents/"]
    Agent --> Exec["Executor<br/>splits, engines, metrics<br/>backend/ml/"]
    Agent --> GW["LLM gateway<br/>backend/ai/"]
    GW --> LLM["Providers<br/>offline stub, hosted, Ollama"]
    Exec --> Data["Data versions<br/>content-hashed CSV copies"]
    API --> Conn["Connection manager<br/>saved Postgres, SQLite, DuckDB<br/>backend/ml/data/sources/"]
    API --> SQLImport["SQL import<br/>connection string or saved connection"]
    Conn --> SQLGuard["SQL guard<br/>parse, read-only session, limits<br/>backend/ml/data/sql_guard.py"]
    SQLImport --> SQLGuard
    SQLGuard --> UserDB[("Your database<br/>read-only")]
    SQLImport --> Data

    Data --> DuckDB["Project DuckDB<br/>work.duckdb, one table per file<br/>backend/ml/data/"]

    classDef planned stroke-dasharray: 5 5
    Guard["Point-in-time guard<br/>planned (#51)"]:::planned
    DuckDB -.-> Guard
```

Solid boxes are built and covered by tests in CI. Dashed boxes are planned.

| Component | Where | What it does today |
|---|---|---|
| Web UI | `frontend/` | Loads a sample or a CSV, shows experiments and metrics, runs the agent loop. A separate "Connect a database" page (`#/connect`, `frontend/src/views/Connect.tsx`) saves and tests a connection, draws the schema graph (React Flow) and shows aggregate column statistics. All API calls go through `frontend/src/api/`, typed from the generated `schema.d.ts`. |
| API | `backend/app/api/v1/` | Resource routes under `/api/v1/projects/{id}/...` (datasets, experiments, agent, jobs, chat). Every route needs the local token ([ADR 0008](adr/0008-self-hosted-single-user-security.md)). |
| Data engine | `backend/ml/data/engine.py`, `workspace.py` | Every file becomes a table in the project's `work.duckdb`; profiling, the leakage scan and training read it through one `DataSource` interface ([ADR 0002](adr/0002-duckdb-internal-engine.md)). |
| Job runner | `backend/app/jobs/` | Training and the agent loop run as durable jobs: they survive restarts, report an ordered event log and can be cancelled. |
| Metadata DB | `backend/app/db/`, `backend/migrations/` | Projects, data versions, experiments, jobs and events. Alembic owns the schema ([ADR 0010](adr/0010-metadata-db-alembic-sqlite.md)). |
| LLM gateway | `backend/ai/` | One entry point for every model call, routing, cost tracking, fallback to an offline stub that is marked as a fallback. |
| Run loop | `backend/ml/agents/run_loop.py` | The one loop, for relational and single-table tasks: baseline, then one LLM-proposed feature at a time (SQL features, or formulas for a single table); each is kept or rejected by code with one paired rule (`ml/experiments/acceptance.py::decide`), and the test rows are scored once, at the end ([ADR 0001](adr/0001-llm-proposes-code-decides.md), [0006](adr/0006-temporal-validation-and-paired-acceptance.md)). The single-table job is `app/services/table_run_service.py`. |
| Executor | `backend/ml/experiments/` | Split, train, tune on validation, score test once, compute metrics, store a run manifest. |
| Safe evaluator | `backend/ml/features/safe_eval.py` | Parses and evaluates feature formulas against a whitelist. |
| Leakage scanner | `backend/ml/validation/leakage.py` | Flags columns that look like leaks (single-table). |
| Model audit engine | `backend/ml/audit/` (`types.py`, `registry.py`, `runner.py`, `checks/`) | Audits a model built anywhere ([ADR 0013](adr/0013-model-audit-engine.md)). `run_audit` takes an `AuditInput` (data with labels, optional predictions, model, training rows, time column, claimed metric) and runs registered checks; each result is an `AuditFinding` that is `found` (with severity, evidence and a `repro` snippet that shows it on the user's data), `clear`, or `not_available` with the reason when the input lacks what the check needs. The run records data hashes, check versions, seed, library versions and the LLM used, if any. The leakage scanner's checks are registered through thin wrappers (`checks/leakage.py`); `checks/evaluation.py` (#185) re-evaluates the claimed metric with bootstrap intervals and an honest split. Plain Python: no FastAPI, no metadata database. Input adapters (`adapters.py`, #183) build an `AuditInput` from predictions (DataFrame, CSV, Parquet or a guarded query), a model object, an HTTP endpoint, or an ONNX/skops file; pickle/joblib files load only in a sandboxed subprocess (`sandbox_worker.py`, [rules](safety.md#model-files-brought-to-an-audit)). `service.py` (#191) is the one entry point of `mlpilot audit`, `mlpilot.audit(...)` and the `%audit` notebook magic (`mlpilot/jupyter.py`): it picks the adapter, runs every registered check and builds the report; the CLI and the API hold no audit logic. Further checks and report sections are `planned (#184-#196)`. |
| Connection manager | `backend/ml/data/sources/`, `backend/app/services/connection_service.py` | Named connections to Postgres, SQLite and DuckDB. Passwords are an environment reference or Fernet-encrypted, never returned or logged; every query goes through the SQL guard; a test endpoint reports the server version and whether the role could write ([ADR 0011](adr/0011-connection-secrets-and-drivers.md)). |
| Schema graph | `backend/ml/data/schema_graph.py` | Reads tables, keys, row counts and time columns of a connected database through the SQL guard, infers missing foreign keys (names, types, value overlap of at least 95%), flags a table whose only time column is a last-modified time, and applies the user's overrides stored on the connection. Served by `GET` and `PATCH /connections/{id}/schema`. |
| Column statistics | `backend/ml/data/profiling/db_stats.py` | Aggregate SQL per table through the SQL guard (one row per query, top values at most `top_k` rows), sampled above a million rows (`TABLESAMPLE SYSTEM` on Postgres, `USING SAMPLE` on DuckDB, `rowid % k` on SQLite), cached per connection in `table_stats`. Served by `GET /connections/{id}/tables/{table}/stats`. |
| Context builder and prompt log | `backend/ai/context_builder.py`, `ai/context_inputs.py`, `app/services/prompt_log.py`, `app/services/privacy_service.py` | The one place a prompt about the data is built: it applies the project's privacy level and never-send columns and returns the prompt with a manifest of what it holds. `AIGateway` accepts nothing else. Each prompt is written to `llm_calls` and to a JSON file under the project directory before it is sent, and again with the answer. Served by `GET` and `PUT /privacy` and `GET /llm-calls` ([ADR 0009](adr/0009-privacy-by-default.md)). |
| Data versions of a database | `backend/ml/data/snapshot.py`, `app/services/snapshot_service.py`, `app/api/v1/snapshots.py` | What exactly a run reads from a connected database. **Snapshot** copies the chosen tables and columns, only rows with an event time up to `as_of`, through guarded read-only `SELECT`s into the project's DuckDB file (`snapshots` schema), as a job with progress; after loading, DuckDB checks that no copied row is later than `as_of` and a snapshot that fails that, or exceeds the row or size limit, is refused whole. The version id is the SHA-256 of table, columns, row count, latest event time and an order-independent MD5 checksum of the copied rows (and the project id), so the same data is the same version and one changed value is another. **Live** copies nothing: it records `as_of`, row counts and latest event times, says `reproducible: false`, and every live record is its own version. A run's manifest carries this description (`manifest.data`) when its data version is a database version. `POST /connections/{id}/snapshots`, `GET /db-versions`. |
| Task specs | `backend/ml/tasks/spec.py`, `ml/tasks/nl_to_spec.py` (question to draft spec), `ml/tasks/conditions.py`, `app/services/task_service.py`, `app/api/v1/tasks.py` | What to predict, as YAML ([reference](task_spec.md)): entity, eligibility, target, horizon, cutoffs, split. Parsed strictly, validated against the schema graph with a field path for every problem, stored as versions (drafts edit in place, confirmed specs never change; an edit saves the next version and runs keep the old one). Conditions are a whitelisted subset of SQL parsed with sqlglot. `ml/tasks/labels.py` compiles a spec into one label query (cutoffs, eligible, aggregate over the window `(cutoff, window_end]`) for DuckDB or Postgres and runs it on a snapshot or read-only through the SQL guard. `ml/tasks/pit_guard.py` decides whether a feature query can read rows from after the cutoff (accepted, rewritten or rejected, with reasons; [rules](pit_guard.md)) and `ml/tasks/pit_verify.py` recomputes a feature on data truncated at each cutoff and compares. `ml/validation/splits.py` splits label rows by cutoff date (train, validation, test, purged rows, expanding folds) and refuses a random split on a relational task. `ml/tasks/feasibility.py` checks the label counts (positives per split, base rate, eligible entities, imbalance, coverage, dropped cutoffs) and blocks a run that could not mean anything; an override is recorded in `runs.manifest`. `ml/tasks/nl_to_spec.py` drafts a spec from a question (the model's answer is validated like a hand-written spec, one repair round, a clarifying question for vague input, a rule-based `fallback` offline) and the origin is saved in `task_specs.draft_source`. |
| Feature IR | `backend/ml/features/ir.py`, `ml/features/compile.py` | A feature as typed data (aggregate x column x window x filter along schema-graph edges), validated against the schema graph with a field path for every problem, compiled to point-in-time-safe SQL for DuckDB and Postgres, and described in English. The compiled SQL is checked again by the point-in-time guard. `ml/features/dfs.py` writes the baseline feature specs for the tables around the entity and `ml/features/baseline.py` computes them, filters them (constant, near-constant, duplicate, cap, leakage scan of entity attributes) and trains LightGBM on the temporal split; `app/services/baseline_service.py` records the result as the run's first champion. `ml/features/llm_sql.py` asks an LLM for one more feature at a time and runs each answer through schema, guard, duplicate and execution checks; `app/services/feature_proposals.py` stores them. `ml/features/engine.py` runs feature queries over the whole label table with a Parquet cache, a time limit, entity sampling and run budgets. `ml/agents/run_loop.py` ties baseline, proposer, acceptance on temporal folds (`ml/features/gain.py`) and the single test scoring into one run; `app/services/run_service.py` runs it as a job and records it. [Reference](features.md). |
| Evidence report | `backend/ml/reports/` (`build.py` sections, `numbers.py` the number log, `markdown.py`, `html.py` + `templates/`, `svg.py`), `app/services/report_service.py`, `GET /runs/{id}/report` | What a run did, written from stored records only. A figure is written through `Numbers.num(key, fmt)` and logged; a missing record raises. Markdown and a one-file offline HTML (inline CSS and SVG) come from the same sections. [Reference](features.md#evidence-report-60). |
| Export bundle | `backend/ml/export/` (`bundle.py` pure builder, `artifacts.py` what a run leaves on disk, `templates/score.py` + `sqlcheck.py` copied into the zip), `app/services/bundle_service.py`, `GET /runs/{id}/export` | The run's features as SQL and dbt, the model and a scoring script that needs no MLPilot. The run service saves `model.txt`, `reference_validation.csv` and `categories.json` when a run ends. `sqlcheck.py` is a vendored copy of the layer-1 rules of `ml/data/sql_guard.py`, kept equal by a test. [Reference](export.md). |
| Explanations | `backend/ml/reports/explain.py` (TreeSHAP via `pred_contrib`, records, retrieval, the number/name check), `app/services/explain_service.py`, `GET /runs/{id}/explain`, `POST /runs/{id}/ask`, `GET /runs/{id}/debrief` | SHAP is computed once when a run ends (`shap.json` next to the model). Answers are retrieval-first: a deterministic lookup picks records; the prompt carries only those (names, statuses, numbers, no SQL or cell values) through the context builder; wording that uses a number or name outside them is replaced by the records. |
| Batch scoring | `backend/ml/scoring/score.py` (entity and feature queries for one cutoff, schema check, ranking with SHAP reasons, drift warnings), `app/services/score_service.py`, `POST /runs/{id}/score`, `GET /runs/{id}/scores/{stamp}.csv` | Features are the run's stored SQL; every statement goes through the SQL guard on the live source. `feature_stats.json` (saved with the model) is what drift warnings compare against; warnings never block, a missing column does (409). |
| MLflow logging (optional) | `backend/ml/export/mlflow_logger.py` (imports mlflow lazily, never raises), `app/services/mlflow_service.py` (collects params, metrics, champion SQL, model and report from what the run stored, via `ReportService.records` and `bundle_service.latest_features`), called at the end of `run_service._execute` | Only when `MLFLOW_TRACKING_URI` is set. Parameters, validation and test metrics, features as SQL, `model.txt`, manifest, task and report go to one MLflow run. Missing `mlflow` or any logging error is recorded as a `mlflow` job event with status `failed` and never changes the run; the URI is redacted. `mlflow` is only in `requirements-mlflow.txt`. |
| MCP server (optional) | `backend/mlpilot/mcp_server.py` (FastMCP; `mlpilot mcp` serves it on stdio), `mlpilot.cli` helpers (`session`, `pick_*`, `execute_run`) | Six tools (`describe_schema`, `draft_task`, `confirm_task`, `run_task`, `get_report`, `score`) over the same services as the CLI and the API, so every guard applies unchanged. No tool takes SQL or connection details; `confirm_task` needs `confirmed=true`; `run_task` has bounded `max_features` and `max_seconds`. `mcp` is only in `requirements-mcp.txt`. |
| SQL guard | `backend/ml/data/sql_guard.py` | The only code that executes SQL on a user database: parses and checks the query, runs it in a read-only session with row, size and time limits, and logs a hash of it ([ADR 0003](adr/0003-read-only-in-three-layers.md)). |
| SQL import | `backend/ml/data/ingestion/sql_loader.py` | Takes one read-only `SELECT` from a user database (saved connection or connection string) into a CSV data version, through the SQL guard. |

## Audit and red-team (v2)

```mermaid
flowchart LR
    In["Rows, predictions or a model<br/>ml/audit/adapters.py"] --> Run["Audit runner<br/>ml/audit/runner.py"]
    Run --> Checks["Registered checks<br/>leakage, evaluation, slices,<br/>challenger, robustness<br/>ml/audit/checks/"]
    Checks --> Rep["Findings + report<br/>ml/reports/audit.py"]
    Build["Builder<br/>mlpilot build"] --> Run
    Scope["Scope file + ownership proof<br/>ml/redteam/scope.py, guard.py"] --> Camp["Campaign<br/>targets, attacker, judges"]
    Camp --> Inj["Injection and model swap<br/>ml/redteam/injection.py, swap.py"]
```

An audit never trusts the owner's numbers: each check returns `found` (with a reproduction snippet), `clear` or `not_available` (with the reason). Model files from users are untrusted code: ONNX and skops load in-process, pickle and joblib only in a sandboxed process (AGENTS.md rule 11). A red-team run needs a scope file and target verification, and success is judged on planted canaries (rule 12). Reasons: ADR [0013](adr/0013-model-audit-engine.md) and [0014](adr/0014-red-team-authorisation.md).

## Data flow today (single CSV)

```mermaid
sequenceDiagram
    participant U as User (UI)
    participant A as API
    participant J as Job runner
    participant L as Run loop
    participant G as LLM gateway
    U->>A: upload CSV or load sample
    A->>A: store content-hashed data version
    U->>A: start auto-optimize (target column)
    A->>J: enqueue job
    J->>L: run baseline
    L->>L: random split, LightGBM, validation metrics
    loop each hypothesis
        L->>G: ask for one feature (structured output)
        G-->>L: name and formula (data, not code)
        L->>L: safe evaluator checks formula
        L->>L: paired folds of the training rows decide keep or reject
        L-->>J: event (proposal, decision)
    end
    L->>L: refit the champion, score the test rows once
    J-->>A: job result and events
    A-->>U: experiments, metrics, exportable script
```

## Data flow planned (relational database)

```mermaid
flowchart TD
    Q["Question in chat"] --> TS["Task spec<br/>entity, target, horizon, cutoffs<br/>done (#49), chat drafting planned (#53)"]
    TS -->|"user confirms"| LB["Labels at each cutoff<br/>planned (#50)"]
    DB[("User database<br/>read-only")] --> SN["Snapshot into DuckDB<br/>done (#97)"]
    SN --> LB
    LB --> BF["Baseline features<br/>planned (#55)"]
    BF --> LOOP["Agent loop<br/>planned (#58)"]
    LLM["LLM proposes a feature spec<br/>planned (#56, #100)"] --> PG["Point-in-time guard<br/>planned (#51)"]
    PG --> FX["Run feature over all cutoffs<br/>planned (#57)"]
    FX --> TV["Time-based validation and paired rule<br/>planned (#52)"]
    TV --> LOOP
    LOOP --> LLM
    LOOP --> RP["Evidence report<br/>planned (#60)"]
    LOOP --> EX["Export bundle: SQL, model, scoring script<br/>planned (#61)"]
```

## Guard layers

| Layer | Protects against | Status |
|---|---|---|
| Local token, CORS allowlist, localhost bind | Other sites or machines using the API | Implemented (#92) |
| SQL guard, layer 1: parser allowlist | Writes, DDL, side-effect functions, secret system tables, tables outside the schema | Implemented (#44): `ml/data/sql_guard.py`, hostile-query matrix in `tests/fixtures/hostile_sql.yaml` |
| SQL guard, layer 2: read-only session, row/size limit, timeout | A query that changes data or runs away, even if layer 1 missed it | Implemented for Postgres, SQLite and DuckDB (#44) |
| SQL guard, layer 3: database role check | A role that could write | Reported as `can_write` by the connection test (#43, #44); the UI warning is `planned (#46, #103)` |
| Opt-in write-back connection, fixed statements only | Writing anywhere but `mlpilot_predictions`, or writing without being asked | Implemented (#172): `ml/data/writeback.py`; a connection saved with `writeback` is never read from, every other one gets 403 |
| Project DuckDB without external file access, `SELECT`-only `DataSource.query` | A query reading or writing files outside the project's own tables | Implemented (#42) |
| Safe formula evaluator | Executing model output | Implemented (#37) |
| Acceptance rule in code | Keeping noise, or the LLM judging itself | Implemented (#35) |
| One split contract, test scored once | Tuning on the data we report | Implemented (#34) |
| Leakage scanner | Columns that leak the target | Implemented, single-table (#38) |
| Point-in-time guard | Features that use data after the cutoff | `planned (#51, #54)` |
| Prompt context builder and log | Raw values leaving the machine | `planned (#48)` |

## Domain model

The metadata database holds the tables below. `docs/experiment_schema.md` describes the experiment JSON and the run manifest, and the migrations are in `backend/migrations/`.

| Table | What it holds |
|---|---|
| `users`, `projects` | The local user and projects; `projects.settings` holds privacy level and budgets |
| `datasets` | Uploaded files with their profile (before the relational work) |
| `data_versions` | Immutable snapshots keyed by content hash |
| `connections` | Saved read-only connections (plus opt-in write-back ones, `writeback`, #172); only a `secret_ref`, never a password, and the `can_write` result of the last test |
| `task_specs` | Versioned prediction task specs. The table exists; the feature is `planned (#49)` |
| `runs` | One run of a task spec on a data version. `budget` holds the settings a person can change while it goes on (#59); relational runs are started by `POST /runs/{id}/start` (#58) |
| `run_checkpoints`, `run_suggestions` | A question the loop waits on (approve or veto a feature) and a feature idea from the user (#59) |
| `experiments` | One trained candidate with its metrics, decision and run manifest |
| `features` | Proposed features and their validated gain. The table exists; `planned (#56)` |
| `llm_calls` | Every LLM call (provider, model, tokens, cost, decision mode, prompt hash). The table exists; logging all calls to it is `planned (#48)` |
| `jobs`, `job_events` | Background jobs and their ordered event log |
| `hypotheses`, `model_artifacts` | Agent hypotheses and trained model files |

```mermaid
erDiagram
    users ||--o{ projects : owns
    projects ||--o{ datasets : has
    projects ||--o{ data_versions : has
    projects ||--o{ connections : has
    projects ||--o{ task_specs : has
    projects ||--o{ runs : has
    projects ||--o{ experiments : has
    projects ||--o{ jobs : has
    jobs ||--o{ job_events : logs
    task_specs ||--o{ runs : "run with"
    data_versions ||--o{ runs : "run on"
    runs ||--o{ experiments : contains
    data_versions ||--o{ experiments : "trained on"
    experiments ||--o{ experiments : parent
    runs ||--o{ features : proposes
    runs ||--o{ llm_calls : logs
    experiments ||--o{ hypotheses : has
    experiments ||--o{ model_artifacts : produces
```

## Where things live

| Path | What it is |
|---|---|
| `backend/app/` | FastAPI app, services, ORM models, schemas |
| `backend/ai/` | LLM gateway: providers, routing, cost tracking |
| `backend/ml/data/` | The DuckDB engine, live sources, the SQL guard, ingestion, profiling, preparation |
| `backend/ml/validation/` | Splits and the leakage scanner |
| `backend/ml/audit/` | The model audit engine: finding types, check registry, runner, checks |
| `backend/ml/experiments/` | Executor, acceptance rule, run manifest |
| `backend/ml/models/engines/` | Model engines behind one interface |
| `backend/ml/metrics/` | Classification, ranking and calibration metrics |
| `backend/ml/features/` | Safe formula evaluator |
| `backend/ml/agents/` | The experiment loop and the cleaning agent |
| `backend/mlpilot/` | The thin package `pip install mlpilot` is named after: the `mlpilot` command line (`cli.py`, calls the services of `app/` in-process), the Alembic migrations and the built web UI (`ui/`, a build product) ([ADR 0012](adr/0012-packaging-cli-and-docker.md)) |
| `frontend/` | The web UI |
| `docker/Dockerfile`, `docker/docker-compose.yml` | One image (API and built UI) and a compose file with the demo database |
| `docker/demo-db/` | Synthetic e-commerce demo database: seeded generator, schema, read-only and write roles, SQLite and DuckDB export |
| `docs/adr/` | Decision records |

Planned modules (created where the issues say): `ml/export/`, `benchmarks/`.
