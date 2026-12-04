# 0013. A model audit engine: registered checks, findings with proof, no trust in claimed numbers

**Status:** Accepted. The types, the registry, the runner and the six leakage checks as audit checks are implemented (#182, `backend/tests/unit/test_audit_engine.py`). The input adapters are implemented (#183, `ml/audit/adapters.py`, `backend/tests/unit/test_audit_adapters.py`; model-file rules in [safety](../safety.md#model-files-brought-to-an-audit)); the other checks are `planned (#184-#188)`; the report is implemented (#189, `backend/ml/reports/audit.py`, `backend/tests/unit/test_audit_report.py`); LLM hypotheses `planned (#190)`; the CLI and Python API `planned (#191)`.

## Context

Phase 8 makes auditing models the headline: find what is wrong with a model someone else built (leakage, dishonest evaluation, weak groups, fragility) with proof for every finding. The leakage scanner (`ml/validation/leakage.py`) already finds several of these problems, but only inside MLPilot's own pipeline. Every later Phase 8 check, the report, the CLI, the API and the benchmarks need one shared contract for what an audit takes, what a finding is and how an audit is reproduced. Without it, each check would invent its own result shape, and "the check could not run" would be easy to confuse with "nothing was found".

## Decision

- **Input.** An audit takes an `AuditInput` (`ml/audit/types.py`): the evaluation rows `data` with the label column `target`, and optionally `predictions` aligned with `data`, a `model` (anything with `predict(X)`; adapters for real models are #183), the `train` rows, a `time_column` and a `claimed_metric` (name, value, how it was measured). Inconsistent input (target or time column missing, predictions of another length) is refused when the input is built.
- **Output.** Each check returns `AuditFinding`s (pydantic): `check_id`, `severity` (`critical|high|medium|low|info`), `title`, `explanation` in plain words, `evidence` (numbers, stored as plain JSON values), `repro`, `status` (`found|clear|not_available`), `not_available_reason`, and the `column` when there is one. The model enforces the rules: a `found` finding has a non-empty `repro`; a `not_available` one has a reason and nothing else does; `clear` and `not_available` results have severity `info`, so they never count as problems.
- **Repro.** `repro` is a short Python (or, for database checks, SQL) snippet that shows the finding on the user's own data, written by the check's code from the finding. A Python snippet expects the table in a variable `df` and ends in an `assert` that holds exactly when the finding reproduces; the tests run every snippet on the data the finding came from.
- **Registry.** A check is a class with an `id`, a `version`, a `title` and what it needs: `needs_predictions`, `needs_model`, `needs_time` (`ml/audit/registry.py`). The runner reports `not_available` with the reason for a check whose needs the input does not meet, and never runs it. A check that returns nothing is recorded as `clear`, so every selected check has at least one result.
- **Runner.** `run_audit(input, checks=None, seed=0, llm=None)` (`ml/audit/runner.py`) runs the selected checks in registry order and returns an `AuditRun`: the findings plus what is needed to reproduce them: the SHA-256 of `data`, `train` and `predictions` (column names, dtypes, index and values), each check's version, the seed, the Python, `mlpilot`, numpy, pandas, scikit-learn and pydantic versions, and the LLM provider and model when an LLM was used (#190). A check that crashes raises with the check id attached (rule 8): an audit with a missing result must not look clean.
- **Nothing trusts the owner or the LLM.** Findings are produced or confirmed by deterministic code; a claimed metric is input to be checked (#185), never evidence. An LLM may propose hypotheses later (#190), each of which a check must confirm ([ADR 0001](0001-llm-proposes-code-decides.md)).
- **The leakage checks are wrapped, not copied.** `ml/audit/checks/leakage.py` turns each `Check` of the scanner into an audit check (`leakage.<name>`): it runs the original check the way `scan()` does (row identifiers first), on the `train` table when there is one, otherwise on `data`, and converts the findings. Severities map `block` to `critical`, `warn` to `medium` (`high` for one feature alone predicting the target with AUC or R2 above 0.90), `info` to `info`. The repro re-runs the same check on the user's table; for a target copy it also shows the one-to-one mapping in plain pandas.
- **No server, no metadata database.** `ml.audit` is plain Python over pandas, numpy and pydantic. It imports neither FastAPI nor SQLAlchemy nor `app` (a test checks this), so the CLI, a notebook and the server run the same code. Reading files, models and endpoints belongs to the adapters (#183); storing audits to the API (#195).

## The report

`build_audit_report(run, sensitive_values=(), show_values=False)` (`ml/reports/audit.py`) turns an `AuditRun` into HTML, Markdown and JSON, reusing the evidence report's blocks, writers and `Numbers` log: every figure is read from the run by key. Choices:

- **Verdict.** `do not ship` when a critical finding was proven; `issues found` for any other non-`info` finding; `inconclusive` when no check could run (a report of nothing must not say `trustworthy`); otherwise `trustworthy`, with a note when some checks could not run.
- **Claimed vs honest.** The claim is shown as the owner's number. The honest value is read from a finding of an `evaluation.*` check whose evidence has `metric` and `honest_value` (the convention #185 writes); without one the report says `not available`.
- **Privacy.** Numbers and flags in evidence are aggregates and are shown. Evidence text is shown only under descriptive keys (`metric`, `model`, `category`, `table`, `leakage_severity`, `tokens`, `matched`, `filter`) unless the caller passes `show_values`; the rest reads `[withheld: may contain data values]`. Every value of a sensitive column (`sensitive_values_of(data, columns)`) is replaced by `[redacted]` in every text that comes from a finding. Numeric cells cannot be told from aggregates, so a check must not put raw numeric cells in its evidence.
- **JSON.** `AuditReportDoc` is versioned (`schema_version`, 1); the schema is committed at `docs/schemas/audit-report.v1.schema.json` (rewrite with `python -m ml.reports.audit` from `backend/`) and a test checks both that the file is current and that the report validates against it.
- **Impact and fix** are static text per check id (with a severity-based fallback), written by us, never by an LLM.

## Consequences

- Every later check plugs in by subclassing `AuditCheck` and registering it; the report (`ml/reports/audit.py`) lists "what we did not check" straight from the `not_available` results.
- MLPilot audits its own table runs with the same engine (#200, `ml.audit.runner.gate`, `backend/tests/integration/test_audit_gate.py`): the final model ends `ready`, or `blocked` when a check proved a critical problem or no check could run; a crashed audit fails the run. A blocked run is exported only with a recorded override note, which is written into the export's manifest. Relational runs are not gated yet.
- A check's `version` must be bumped when its results can change, or old runs stop being comparable.
- The leakage scanner's behaviour now has two consumers (MLPilot's own runs and audits). A change to `leakage.py` changes both, on purpose: one implementation. A test asserts that the audit wrappers report exactly what `scan()` reports on the planted-leak suite.
- The data hash uses pandas' own row hashing: it is stable for a given pandas version, which the run also records.
- Repro snippets of the wrapped checks import `ml.validation.leakage`, so they need MLPilot installed; checks written later should prefer plain pandas or SQL where that is short.

## Alternatives considered

- **Extend `leakage.Finding` with the audit fields.** It would mix MLPilot's pipeline report (`block|warn|info`, no repro) with the audit contract, and every report reading it would change. Rejected for a thin conversion.
- **One audit check that wraps the whole `scan()`.** Simpler, but then a dataset is "clear" or "found" only as a whole and a single slow or failing sub-check hides the others. Rejected for one audit check per leakage check.
- **Let a check fail softly with a `failed` status.** A crashed check would then sit in a report next to real results; it is too easy to read as "nothing found". Rejected: input a check cannot use is `not_available` with a reason, and a bug raises.
- **Dataclasses instead of pydantic for findings.** Findings are serialised for the report, the API and CI; pydantic validates the rules above at creation and gives the JSON schema for free. `AuditInput` stays a dataclass because it holds data frames and a model.

## Evidence and issues

`backend/tests/unit/test_audit_engine.py`. Issue: #182. Builds on #38 (leakage scanner). Part of #181.
