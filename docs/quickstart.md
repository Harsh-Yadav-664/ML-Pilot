# Try a score review without a database

## From your ML-Pilot folder

After [first-time setup](../README.md#quick-start-from-a-clone), activate the same Python environment and run the following command from the repository root.

```sh
python start.py
```

Open [localhost:5173](http://localhost:5173) and leave the terminal open. Choose **Try an example** to follow the walkthrough below. Use **Start an audit** for your own rows or **Quick guide** for an example CSV. Press Ctrl+C to stop both servers.

## Optional Docker setup

With Docker running, start in the repository root.

```sh
docker build -t mlpilot -f docker/Dockerfile .
docker run --rm -p 127.0.0.1:8000:8000 -v mlpilot-data:/data mlpilot
```

Open the private sign-in link in the terminal. Keep it out of shared logs.

## Compare two bank models

Choose **Check a model**. **Try with sample** runs a synthetic copied-label
case. For a public example, enable **Show investigation steps** and
choose **Review bank model**.

1. A campaign manager must decide whom to call. Check the reported and
   measured ROC AUC, a measure of how well a model ranks positive cases
   above negative ones. Both are about 0.773. Agreement alone cannot tell
   us whether the inputs were available.
2. Find the critical timing result for call duration. Choose **Show proof**.
   It relies on an explicit declaration about when the call ends.
3. Open **Preview decision brief** to read the release recommendation.
   **Save brief (TXT)** saves the preview without row values, column names
   or code. Review the aggregate numbers and get permission before sharing.
   The detailed HTML report and **Save steps (JSON)** are separate private
   records. The steps show how the checks were repeated locally.
4. Choose **Review pre-call model**. The second model uses only age and
   previous campaign information. Its ranking score is about 0.475. Check
   the remaining warnings. Removing a late field does not guarantee a useful model.
5. Download each HTML report from **Earlier audits**. The general comparison
   tool withholds a numerical difference because feature tables and timing
   declarations differ. Review the common split and model recipe below.

The browser sends frozen predictions to the same local audit as an upload.
No AI service or serialized user model is required. Both logistic models
standardize using only the first 36,168 contacts in source order and score
the remaining 9,043. The historical diagnostic includes call length.
The second assumes the three remaining inputs were known. Exact decision
timestamps and independent customers were unavailable. Results illustrate
a historical workflow. Do not use them to select a production model.

Derived from [Bank Marketing](https://doi.org/10.24432/C5K306) by Moro,
Cortez and Rita, UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The bundled file includes selected numeric fields, binary labels and
probabilities rounded to ten decimal places. This is the 45,211-row
bank-full edition. The [separate walkthrough](prediction-time.md) uses the
41,188-row edition with different scores. To regenerate the browser data
with the backend environment and the SHA-checked bank-full.csv, run

```sh
cd backend
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.bank_sample /path/to/bank-full.csv ../frontend/src/views/bank-sample.json
```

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

Add `--time-col` (the column of event times), `--id` (the person, account or device of a row, so one in both training and test rows is found), `--claim auc=0.91` (the number its owner reports, which is checked, not believed) and `--json` (the report on stdout). The command exits with 0 when no finding is at or above `--fail-on` (default `high`; `critical`, `high`, `medium`, `low`, `info` or `none`), with 4 when one is, and with 1 when the audit could not run, so it can gate a CI job. Pickle and joblib files can run code when loaded: they are loaded only in a locked-down child process, and a model server refuses them; prefer ONNX or skops.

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

## Fix what the audit found

`mlpilot fix` audits a scikit-learn model, applies fixes from a fixed menu, refits the model and audits it again. It prints each fix and the score before and after. Your files and your model are not changed; `--out-model` writes the refitted one.

```bash
mlpilot fix --data test.csv --train train.csv --target y --model model.skops --mode guided --out-model fixed.skops
```

On the audit page, tick the suggested fixes you agree with and press **Approve and retrain**. It needs the training rows and a `.skops` model. The result is a new audit with the scores before and after; the original stays as it was. An audit of a refitted model cannot be fixed again on the same rows, and the page says when evaluation rows have already scored a retrained model. To keep the refitted model as a file, use the command.

In Python: `mlpilot.fix(model, X_test, y_test, X_train, y_train, time="signup_date")`. It takes the model object, so a pickle you loaded yourself is fine there.

| The audit found | The fix | In auto mode |
|---|---|---|
| A copy of the target, or an input declared as known too late | Drop the column | Applied |
| A random split on rows that have a time | Same sizes, newest rows for evaluation | Applied |
| A column scaled with statistics of all rows | Scale it with the training rows only | Applied |
| A metric that hides the rare class | Equal class weights | Kept if it wins on training folds |
| A group the model fails on | An input that marks the group | Kept if it wins on training folds |
| Probabilities that are off | Recalibrate them | Kept if it wins on training folds |
| A suspicious name, an ID, one very strong column | Drop the column | Never: you decide |
| Duplicate rows, or rows shared with training | Drop them | Never: you decide |

"Wins on training folds" means a paired comparison over five folds of the training rows whose 95% interval is above zero. The evaluation rows take no part in that choice, and the refitted model is scored on them once. When a fix changes which rows are evaluated (a new time split, dropped duplicates or shared rows), the output says the two scores are not directly comparable. Running `fix` again and again on the same evaluation rows and keeping the best result would tune against them: keep later rows aside for a final check.

## Auto, Guided or Manual

Each project has a mode, set in Settings or where you start a run. `--mode` on `mlpilot run`, `build` and `fix` overrides it once, and the run records which one was used.

- **Auto** (default) tests each idea and keeps those that pass the validation rule.
- **Guided** asks you before each one. No answer means no.
- **Manual** measures each idea and only suggests it. Nothing is added to the model or changed.

## No LLM, your own key, or a local model

Auditing a model needs no LLM: every check is deterministic code, and `tests/unit/test_no_llm_needed.py` runs a full audit with no provider configured and network sockets blocked. An LLM is only used where a step says so (proposing features when you build a model). With no key set, MLPilot uses its offline stub provider and marks those results as a fallback. To use a model, open Settings and choose one:

- **Local model.** Install [Ollama](https://ollama.com), run `ollama pull llama3.1:8b` and choose "Local model". It costs nothing and the prompts stay on your network.
- **Your own API key.** Pick the provider and paste the key. It is encrypted under `MLPILOT_SECRET_KEY`; without that variable it is kept in memory until the server stops. It is never returned by the API or written to logs (`tests/integration/test_llm_setup.py`). The provider bills you, and each run's report shows the calls and the estimated cost.

Environment variables still work (`OPENAI_API_KEY`, `OLLAMA_BASE_URL` and the others in `backend/.env.example`); a choice made in Settings replaces them. Red-team attacks never use a hosted key, only a local model.

## If something fails

Every failure is recorded with a message: `mlpilot run` prints the error and the run is stored as `failed`, and the web UI shows the run's event log. A blocked feasibility check (too few positives, a base rate near 0 or 1) stops the run with the numbers; `--override` runs anyway and records that you did. How the safeguards work: [safety model](safety.md).
