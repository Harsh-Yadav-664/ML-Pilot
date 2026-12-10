# Quick start: your own PostgreSQL

This takes about ten minutes and ends with an evidence report for one prediction question on your database. Nothing is written to your database at any step.

You need: Python 3.13 or newer, a PostgreSQL database you can reach, and someone who may create a login role on it (your DBA, or you).

## 1. Create a read-only login role

MLPilot should read through a role that can `SELECT` the tables you choose and nothing else. The pilot kit has a script for that:

```bash
psql "postgresql://dba@db.example.com:5432/shop" \
     -v pilot_password='choose-a-long-random-password' \
     -v pilot_tables='public.customers, public.orders, public.order_items' \
     -f docs/pilot/readonly_role.sql
```

The script's header lists every option, and how to lock or drop the role afterwards. [What MLPilot reads, stores and shows a language model](pilot/data_handling.md) is the page to give your security team.

## 2. Install and connect

```bash
git clone https://github.com/Harsh-Yadav-664/ML-Pilot && cd ML-Pilot
python scripts/build_ui.py && python -m pip install build && python -m build --wheel --outdir dist backend
pip install dist/mlpilot-*.whl      # once a release is on PyPI: pip install mlpilot
export DB_PW='the password from step 1'
mlpilot connect --name shop --dialect postgres --host db.example.com --port 5432 \
  --database shop --user mlpilot_pilot --password-env DB_PW
mlpilot schema
```

`connect` tests the login and warns if the role could write. `schema` lists the tables, the event-time column MLPilot found in each, and the relationships (declared foreign keys plus inferred ones). If a time column is wrong, fix it in the web UI (`mlpilot ui`, Connect page) before going on: every feature is cut off by it.

## 3. Ask a question and read the task

```bash
mlpilot task draft --question "Which customers will stop ordering in the next 30 days?"
mlpilot task confirm
```

`draft` prints the task as sentences: who is predicted (the entity), what counts as a positive (the target), the horizon, and the cutoff dates, with the number of positives and the base rate per cutoff and the feasibility checks. Read it. If it is not the question you meant, change it in the task editor of the web UI, or write the YAML by hand ([task spec reference](task_spec.md)). `confirm` locks it.

## 4. Run, then read the report

```bash
mlpilot run
mlpilot report --out report.md
```

`run` builds the training table (each row only sees data from before its cutoff), trains a baseline, then tries features one at a time and keeps one only if it helps on later time periods. The test period is scored once, at the end. Without a language-model key the offline stub answers and the run says so: you then get the automatic baseline features only. To use a model, set one provider key (for example `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`; the list is in `backend/.env.example`), or point at a local model as described in [data handling](pilot/data_handling.md#3-what-a-language-model-is-shown). At the default privacy level the model sees table and column names and aggregate statistics, never cell values.

`mlpilot run --max-rounds 5 --max-seconds 600 --max-cost-usd 1` caps the search.

## 5. Take the result with you

```bash
mlpilot export          # a zip: features as SQL and dbt, the model, task, report, score.py
mlpilot score -o ranked.csv   # rank the entities eligible now, with reasons
```

`score.py` in the bundle scores from your database without MLPilot installed; `python score.py --verify` recomputes the validation metric as a check.

## Audit a model you already have

You do not need a database for this. Point MLPilot at a model you or someone else built and it checks the model, on your machine, without trusting the numbers its owner reports. Every finding has a severity and a short snippet that reproduces it; a check that cannot run on your input says "not available" and why. In Python (a notebook, say), with `train.csv` and `test.csv` holding a `y` column:

```python audit-example
import mlpilot, pandas as pd
from sklearn.linear_model import LogisticRegression
train, test = pd.read_csv("train.csv"), pd.read_csv("test.csv")
model = LogisticRegression().fit(train.drop(columns="y"), train["y"])
print(mlpilot.audit(model, test.drop(columns="y"), test["y"], train.drop(columns="y"), train["y"]))
```

`mlpilot.audit(...)` returns an object with `.findings`, `.to_html()` and `.show()` (the report, in a notebook). In a notebook you can also write `%load_ext mlpilot` and then `%audit model X_test y_test X_train y_train --claim auc=0.91`. From the command line, with a file of test rows that has the model's predictions in a column `p` (or `--model model.onnx`, `.skops`, `.joblib`, or `--endpoint URL`):

```bash audit-example
mlpilot audit --data scored.csv --target y --pred-col p --train train.csv --out audit.html --out audit.json
```

Add `--time-col` (the column of event times), `--claim auc=0.91` (the number its owner reports, which is checked, not believed) and `--json` (the report on stdout). The command exits with 0 when no finding is at or above `--fail-on` (default `high`; `critical`, `high`, `medium`, `low`, `info` or `none`), with 4 when one is, and with 1 when the audit could not run, so it can gate a CI job. Pickle and joblib files can run code when loaded: they are loaded only in a locked-down child process, and a model server refuses them; prefer ONNX or skops.

### Audit in CI, or from an AI assistant

The repository's Action (`action/action.yml`) installs MLPilot, runs `mlpilot audit`, uploads the HTML, Markdown and JSON reports as an artifact, writes the report to the job summary and fails the step when a finding is at or above `fail-on`:

```yaml
- uses: Harsh-Yadav-664/ML-Pilot/action@main   # pin a release tag once one exists
  with:
    data: reports/test_rows.csv
    target: churned
    pred-col: score
    claim: auc=0.91
    fail-on: high
```

The repo's own CI runs it on `action/fixtures/clean.csv` (passes) and `action/fixtures/planted.csv`, which holds a copy of the label (the step must fail; the job checks that it did). With `mlpilot mcp` running, an assistant can call the `audit_model` tool with the same arguments and gets the verdict, the findings with their reproduction snippets and a report path.

## No LLM, your own key, or a local model

Auditing a model needs no LLM: every check is deterministic code, and `tests/unit/test_no_llm_needed.py` runs a full audit with no provider configured and network sockets blocked. An LLM is only used where a step says so (proposing features when you build a model). With no key set, MLPilot uses its offline stub provider and marks those results as a fallback. To use a model, set one provider variable before starting (`GROQ_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ..., or `OLLAMA_BASE_URL` for a local model) in `backend/.env` or the environment; keys are read from the environment only and are never returned by the API or written to logs.

## If something fails

Every failure is recorded with a message: `mlpilot run` prints the error and the run is stored as `failed`, and the web UI shows the run's event log. A blocked feasibility check (too few positives, a base rate near 0 or 1) stops the run with the numbers; `--override` runs anyway and records that you did. How the safeguards work: [safety model](safety.md).
