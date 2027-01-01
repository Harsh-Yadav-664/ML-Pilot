# Feature IR

Most useful features of a relational database have one shape: take a column of a related table, aggregate it over a window before the cutoff, with a filter. The feature IR (`backend/ml/features/ir.py`) writes that sentence down as data, and `backend/ml/features/compile.py` turns it into SQL that is point-in-time safe by construction.

It exists because free SQL from a cheap model is messy and hard to prove safe (see [the guard](pit_guard.md)). The IR is small enough for a cheap model to fill in, and it reads back as an English sentence in the report.

The IR is data. Table and column names must exist in the schema graph, and filter values are typed literals that are quoted by sqlglot, so nothing a model writes in it reaches the SQL as text.

## The shape

```yaml
name: refund_count_90d
entity_table: customers
path:                            # edges of the schema graph, from the entity to the source table
  - {from_table: refunds, from_columns: [customer_id], to_table: customers, to_columns: [customer_id]}
source_table: refunds
agg: count                       # count, count_distinct, sum, mean, min, max, std,
                                 # days_since_last, days_since_first, share
column: null                     # null for count, share and days_since_*; required for the others
window_days: 90                  # null = all history before the cutoff
filter:                          # column op value; ops: = != < <= > >= in is_null is_not_null
  - {column: amount, op: ">", value: 20}
ratio_to: null                   # another IR (one level), e.g. 30-day count / 365-day count
transform: none                  # none | log1p
```

`describe(ir)` gives the sentence: *Number of refunds where amount is above 20 in the 90 days before the cutoff*.

## What the compiler emits

```sql
SELECT l.entity_id, l.cutoff_time, count(t1.customer_id) AS value
FROM __labels l
LEFT JOIN refunds t1
  ON t1.customer_id = l.entity_id
  AND t1.refunded_at < l.cutoff_time
  AND t1.refunded_at >= l.cutoff_time - INTERVAL '90 days'
  AND t1.amount > 20
GROUP BY l.entity_id, l.cutoff_time
```

* Every table on the path that has an event time is bounded by `< l.cutoff_time`. The window is a lower bound on the event time of the table nearest the source that has one.
* Filters sit in the join, so an entity with no matching rows still gets a row: `0` for counts and sums, `NULL` for the other aggregates.
* `share` is the share of the rows in the window that match the filter (`avg(CASE WHEN ... THEN 1.0 ELSE 0.0 END)`), `NULL` when there are none. `days_since_*` are fractional days between the cutoff and the latest or earliest event inside the window.
* The path may go from a parent to a child (customers → orders → order_items) or from a child to a parent (… → order_items → products). Rows are counted along the path, so an aggregate over a parent reached through a child counts one row per child row.
* SQL semantics apply to filters: `status != 'x'` does not match rows where `status` is NULL.
* DuckDB and Postgres are supported; `compile(ir, graph, dialect)`. The only differences are the `days_since_*` expression and schema-qualified table names.
* `compile` runs the point-in-time guard on its own output, with rewriting off, and raises if the SQL is not accepted as it is. The guard is a second check that does not trust the compiler.

## Errors

`validate(ir, graph)` returns every problem as `FieldError(field, message)`, with the field path (`column`, `path[1]`, `filter[0].value`, `ratio_to.column`), so a repair prompt can name what to fix. `compile` raises `FeatureIRError` carrying the same list. Checked:

* the column type fits the aggregation (`sum`, `mean`, `min`, `max`, `std` need a numeric column; `count`, `share` and `days_since_*` take no column);
* every path step is an edge of the schema graph, starts where the previous one ended, the first leaves the entity through its key, and the path ends at `source_table`;
* every table on the path has an event time or was confirmed as static (otherwise its rows cannot be placed before the cutoff);
* a window or `days_since_*` needs a table with an event time on the path;
* filter columns exist, operators fit the column type, values match it (numbers for numeric columns, `true`/`false` for booleans, ISO dates for date columns);
* `log1p` only with aggregates that cannot be negative (`count`, `count_distinct`, `std`, `days_since_*`), so it never fails or hides a negative value.

## Limits

* Edges on composite keys are not supported.
* A window is always "the N days before the cutoff"; "the 30 days before the previous 60" is not expressible yet.
* The IR is only compiled and checked here. Nothing fills it in yet (the LLM proposal step is #56) and no run uses it before the baseline features (#55).

## The baseline (DFS)

Before any model proposes a feature, MLPilot builds a baseline with no LLM: `ml/features/dfs.py` writes feature specs for every table one or two edges below the entity table (customers → orders → order_items), and `ml/features/baseline.py` computes them, filters them and trains LightGBM on the temporal split. Every candidate is compiled with the compiler above and checked by the guard, so there is no separate code path for the baseline. It is the bar that proposed features must beat.

Templates, in priority order (the cap keeps the first ones):

| priority | features |
|---|---|
| 0 | count over 7, 30, 90, 365 days and all history |
| 1 | days since the most recent and the first event |
| 2 | count per top-5 value of a low-cardinality text column (30, 90, 365 days); recent share: count in 7 days / count in 30 days, 30 / 90 |
| 3 | sum and mean of numeric columns (30, 90, 365 days); share of rows where a boolean column is true |
| 4 | min, max and standard deviation of numeric columns |
| 5 | columns of the entity row itself, and its age at the cutoff |

Filters, applied in this order to the training rows only (never validation or test):

1. constant, or one value in more than 99% of rows: dropped;
2. equal to, or correlated above 0.99 with, a feature already kept: dropped as a duplicate;
3. more than 300 kept (`max_features`): the rest are dropped as `over_cap`.

Every dropped feature is reported with its reason. A table with no event time that was not confirmed as static, or whose only time column is a last-modified time, is skipped and the reason is reported.

The attributes of the entity row are the one kind of feature the cutoff guard cannot vouch for: a column such as `customers.is_churned` is filled in after the event it describes, and the guard cannot see that (#139). They go through the leakage scan on the training rows (post-outcome names, a copy of the target, one column that predicts almost perfectly), and what it flags is dropped. Text columns with more than 50 distinct values (e-mail addresses, codes) are not used as categories.

LightGBM stops early on the validation rows, so the validation score is slightly optimistic. The test rows are not read; the test set is scored once per run, at its end.

`POST /projects/{id}/tasks/{task}/runs/{run}/baseline` runs it for a run started on a snapshot, and records an experiment (the run's first champion), one `features` row per kept feature (SQL, spec, sentence, gain share) and a summary in the run's manifest. The SQL is compiled for DuckDB and run on the snapshot's copies of the tables; tables are keyed by bare name there.

Limits: the "trend" feature is the recent share of a longer window (7 / 30 days, 30 / 90 days), not a ratio to the previous period, because a window is always measured back from the cutoff. Duplicate detection samples up to 5,000 training rows.

## LLM-proposed features

`ml/features/llm_sql.py` asks the model for one feature at a time. The prompt (built by the context builder, purpose `features.propose`) holds the task in words, the schema and column statistics, the strongest features already in use in plain English (per-category counts are described without their values), the names taken, the proposals rejected so far with the reason, and the JSON Schema of an answer. An answer is either an `ir` (the Feature IR above) or, if the project turned free SQL on, a `sql` string. No cell values are sent.

Every answer goes through the same chain, and the first failing check stops it:

1. **schema**: the answer parses, the name is new, the entity table is the task's, the IR validates against the schema graph (free SQL is refused unless enabled)
2. **guard**: the IR compiles, or the free SQL passes the point-in-time guard
3. **duplicate**: the same spec or the same normalised query is already in use
4. **execution**: the query runs on the snapshot, keeps the label row contract, and is not constant on the training rows
5. **duplicate_after_execution**: the values are not (almost) a copy of a feature in use (correlation above 0.98)

A rejected answer is sent back once, with the stage and reasons; a second rejection is final. There is no third attempt. A proposal that passes everything is `proposed`: whether it helps is decided later, by validated gain (#58), never by the model.

If no real model answers (the offline stub, or every provider failing), the result is `no_llm`: nothing is invented and the baseline stands. The tests use a scripted model (`tests/fixtures/stub_feature_proposals.yaml`) that stands for what a model might answer; it is a test double, not the stub provider.

`app/services/feature_proposals.py` stores each proposal as a `Feature` row (`kind: llm_sql`) with the stage, reasons and attempts in `guard_results`. How many proposals from a real model pass is measured by `python -m scripts.feature_proposal_rate` (CI job `feature-proposals`, runs only with an API key secret); that number has not been measured yet.

## Running features: `ml/features/engine.py`

`FeatureEngine` loads the tables of a data version (a snapshot) and the label rows into one in-memory DuckDB, then runs a feature as **one query over every label row**, not one per row. Its values are cached as Parquet under a key made of the normalised query (the same query in other words hits the cache), the data version id, the label table version and the entity sample. A second run on the same data and labels reads the values back instead of computing them; a new data version or label version computes them again. A failed feature is never cached.

- **Time limit:** each query has a limit (default 120 seconds). A query over it is interrupted and returned as `failed` with a reason starting `timeout:`; a result that breaks the `entity_id, cutoff_time, value` contract is `failed` with `contract:`. The engine stays usable and the caller goes on with the next feature. The proposer records such a feature as a rejected proposal with that reason.
- **Sampling:** if entities x cutoffs is above `max_rows` (default 2,000,000) a fixed-seed sample of entities is kept, stratified by whether the entity ever has a positive label, and every cutoff of a kept entity is kept. The fraction, the seed and the counts are in `engine.sampling` so they can be recorded and shown. The model can be refit on the full table afterwards; that refit is not built yet.
- **Budgets:** `Budget(max_cost_usd, max_seconds, max_proposals)` and `BudgetTracker`. `propose_within_budget` checks before each proposal and charges after it, so the step in progress always finishes and a run can go over a limit by at most one proposal. When a limit is reached the run is recorded as `stopped` (`runs.status`), with the limits and what was used in `runs.budget` / `runs.budget_used`, a message in `runs.error`, and the champion untouched. Progress and the stop are emitted as job events (`feature_proposal`, `budget_stop`).

The queries run in a DuckDB with no file or network access, but the engine does not read the SQL: it expects queries that already passed the point-in-time guard (the proposer and the baseline both do that first).

Not built yet: running against a live Postgres through the SQL guard (snapshots only), and the refit on the full table.

## The run loop: `ml/agents/run_loop.py`

`POST /projects/{id}/runs/{run}/start` queues a job (kind `relational_run`, cancellable, with events) for a run made on a snapshot. The job builds the baseline, records it as the first champion, then repeats up to `max_rounds` times:

1. stop if a budget is reached, or `patience` rounds in a row had no accepted feature
2. ask the proposer for one feature; it is checked, executed and de-duplicated as above
3. score the champion and the champion plus the feature on the **same time-ordered folds of the training rows** (`TemporalSplit.folds`: each fold trains on earlier cutoffs and validates on a later block, with the gap that keeps label windows from overlapping), fitting a smaller LightGBM per fold
4. accept in code if the mean paired PR-AUC gain is larger than `max(min_gain, std_multiplier x std of the paired gains)` (ADR 0006; defaults 0.002 and 1.0). The model is not asked. A rejected feature is remembered, with the reason, in the next prompt
5. an accepted feature becomes the new champion: LightGBM is fitted on the training rows with early stopping on the validation rows, and recorded as an experiment whose parent is the previous champion

At the end, the champion is refit on the training and validation rows and **the test rows are scored once**, by one function (`score_test`) that a test spies on. A run that is cancelled is never scored. A run stopped by a budget (`stopped`) is scored, since it has a champion. Without a real model nothing is proposed (`no_llm`) and the baseline is the result.

What is recorded: every proposal is a `Feature` row (`llm_sql`, with its SQL, the stage that stopped it or its paired gain, `accepted` or `rejected_gain`); each accepted feature and the final model are `Experiment` rows; `GET /runs/{run}` gives the status, stop reason, budget used, validation metrics of the champion and the test metrics; `GET /runs/{run}/features` lists the features.

Honest limits: the folds are the same for every candidate of a run and a run can make up to 20 proposals, so by chance alone a useless feature is sometimes accepted, and the fold scores of the champion drift upward (optimistic) as features are added; the test score is unaffected. The champion's validation metrics are optimistic too: the validation rows stop the training early, and the final refit on train and validation uses that stopping point as its number of trees. Two runs of the same task can each report test metrics; choosing between runs on them would be tuning on the test set.

Not built yet: several independent proposal histories (`rollouts`), resuming an interrupted run from its last champion (the champion is on record after every accepted feature, but nothing restarts from it), and a UI for a run (#101). (Single-table CSV tasks run on this loop since #151, see the next section.)

### Single-table tasks on the same loop (#151)

`POST /projects/{p}/agent/auto-optimize` (a data version and a target column) runs the same loop as a relational run; the older formula loop (`DecisionAgent`) is gone. The job is `app/services/table_run_service.py`:

* **Baseline** (`ml/features/table_baseline.py`): the existing preprocessing (id-like columns dropped, numbers stored as text converted, text columns as LightGBM categories), the split of the next bullet (train, validation, test; always a holdout, the loop needs validation rows to stop early), and LightGBM stopped early on the validation rows. The target must have two classes.
* **Split** (`ml/validation/splits.py::choose_table_split`, #198): chosen from the columns, in this order. *Time*: a column of times (a date or timestamp, or text that parses as one in every row, with at least 10 distinct values and a name that does not say it describes the entity, such as a birth date) orders the rows; the earliest 60% train, the next 20% validate, the latest 20% are the test set, and a boundary never cuts through rows with the same time. *Grouped*: an id column (named like one: `id`, `user_id`, `customerID`, ...) whose values repeat across rows; whole ids go to one part, so the test set holds ids the model never saw. *Stratified* (or *random* for a numeric target with more than 20 values): neither was found. The user can name the columns (`time`, `id`/`group`). The columns that decide the split are not features. The choice, its plain-words reason and the sizes are in the run manifest (`split_choice`) and in every experiment's `split`. If both a time and an id column exist the split is by time, and the report notes that the same ids appear on both sides.
* **Features** are formulas that the language model proposes and the safe evaluator checks (`ml/features/formula_proposer.py`): name, whitelist, duplicates, computes on the rows, not constant. A formula may use the columns and the features the champion already adopted.
* **Acceptance** is the loop's one paired rule (`acceptance.decide`) on folds of the train and validation rows that follow the split, scoring PR-AUC: repeated stratified 5 x 3 folds (`validation: random`), the same with whole ids kept together (`grouped`), or up to five expanding time windows that each validate on a later block than they train on (`temporal`). The test rows are not in any fold.
* **From Python or the command line** (#198): `mlpilot.build(df, "y")` and `mlpilot build --data file.csv --target y` store the data as a version of the project and call the same `table_run_service.run_table`; there is no second pipeline. The result holds the model (the champion's features refit on train and validation, as the test rows were scored with), the metrics (baseline and champion validation, test scored once), the split and its reason, and a report (`ml/reports/table.py`, built like the relational report: every figure is read from the run's records).
* **Test rows** are scored once, by `run_loop.score_test`, after the last round (a cancelled run is not scored). The classification metrics (accuracy, precision, recall, F1, ROC-AUC) come from the same predictions at the threshold that is best on the validation rows.
* **Recorded:** a `Run` without a task spec, a `Feature` row (kind `formula`) per proposal, and the experiment tree as before: the baseline, a `keep` child per accepted feature, a `reject` child per feature that did not help, `rejected_invalid` for a formula that failed a check. Only the last champion's row has test metrics; the other rows carry validation metrics. The events `proposal` and `decision` are unchanged, and the loop's own events (`feature_decision`, `run_finished`) are now in the job's event log too.

What changed for the person using it: a feature is judged on PR-AUC (it was ROC-AUC), the model is LightGBM with fixed parameters (no Optuna tuning, no probability calibration, no ensemble metrics in the rows of the loop), a table under 2,000 rows is split as a holdout (it used inner CV), and the rows of the loop have no replay (`ExperimentService.replay` refuses them, saying so). Multi-class targets are refused with a message (the old loop accepted them). Manual experiments (`POST /experiments`, `/experiments/baseline`) still use the executor, with all of the above, and score their own test rows.

### Steering a run (#59)

A person can steer a run while it goes on. Everything goes through plain endpoints and the database, and each step is an event of the run's job, so nothing depends on a chat window being open.

* **Approve each feature.** Start with `approval_mode: approve_each_feature`. After a proposal passed the checks, the loop writes a `run_checkpoints` row, emits a `checkpoint` event and waits. `POST /runs/{run}/checkpoints/{id}` with `approve` or `veto` answers it, once (a second answer is a 409). A veto means the feature is not tested and not in the model: its `Feature` row has the status `vetoed` and no gain, and the next prompt hears that it was vetoed. If nobody answers within `checkpoint_timeout_seconds` (default 300) the recommended action, `approve`, is taken and the checkpoint is recorded as `timeout`. The other modes (`confirm_task`, the default, and `auto`) never pause the run; the task spec was confirmed before it started. Most callers set the project's `mode` instead (auto, guided or manual; `ml/agents/modes.py`): guided is this with `veto` as the action when nobody answers, and manual is `suggest_only`, where the gain is measured and recorded as `suggested` but nothing joins the model.
* **Suggest a feature.** `POST /runs/{run}/suggestions` gives the model an idea in plain words. The next round's prompt carries it (as a labelled block of the user's own words). What the model proposes from it goes through the same schema, point-in-time, duplicate, execution and gain checks; a suggestion cannot skip any of them.
* **Change the settings.** `POST /runs/{run}/settings` with `{"message": "budget $1"}` says what the sentence would change and changes nothing. `POST /runs/{run}/settings/apply` with the same sentence writes it into the run (`budget` of `GET /runs/{run}`), and the loop reads its settings again before every round (a `settings_changed` event). The sentence is read by fixed patterns in `ml/agents/settings_nl.py`, not by a language model: dollars, durations, rounds, proposals, patience, and the approval modes. What it does not understand comes back as `unrecognised`; nothing is guessed. Only a queued or running run can be steered (409 otherwise).
* **Narration.** `GET /runs/{run}/narration` turns the run's events into sentences (`ml/agents/narration.py`). Each sentence is filled from its event's own fields, so every number in it is a number the run recorded; a test checks this for every sentence type and for the events of real runs. The event comes back with its sentence.

Not built: a chat panel in the UI (the run view, #101, is where it belongs), a language model that rephrases the narration or reads free-form settings, approving or vetoing something other than a feature, and answering a checkpoint after the run was restarted (a restarted job does not resume; the pending question stays on record).

### Evidence report (#60)

`GET /projects/{p}/runs/{run}/report?format=markdown|html|json` (add `download=true` to get a file). The run view has buttons for the HTML and Markdown versions.

* **Sections.** Summary (question, answer, metrics with base rate, test column apart from validation), Task (words, stored YAML, label SQL, label balance per cutoff, feasibility checks, confirmations), Data (version, tables, rows, rows left out for lack of an event time, static tables, privacy setting), Validation (split, acceptance rule, test scored once), Features (baseline, each kept feature with SQL, fold scores, gain and interval, the rest by reason, champion path), Leakage and safety (role check, snapshot-like tables, mutable columns), Limitations (from the run's facts, plus a fixed "what this model is not"), Cost and reproducibility (calls, tokens, cost, prompt log ids, what to reuse).
* **Where numbers come from.** `report_service.records` reads the stored rows into one JSON tree. `ml/reports/build.py` writes a figure only through `Numbers.num(key, format)`, which looks the value up by its key in that tree and logs it; stored strings go through `Numbers.text(key)`. A key that is missing raises, so there is no blank or invented value. `format=json` returns the records and the log. The test traces every numeral in the Markdown to the log and each logged value to the database row.
* **Parts recomputed or read at report time.** The label SQL and the label balance are rebuilt from the run's snapshot, the schema scan reads the connection now, and the privacy setting is the project's current one. If one of them cannot be read the section says so and why.
* **Offline.** The HTML has inline CSS and SVG and no script, link or image; a test checks every `src` and `href`.

Not built: SHAP importances (no source yet), PDF, a canary result per run (canaries run in CI), a per-run link to the prompt files (the report gives the prompt log id), confidence intervals for the test metrics.
