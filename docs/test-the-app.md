# Set up and test MLPilot

Run the commands from the ML-Pilot folder. The browser app is designed for one trusted user on a local machine. Use the public examples before trying private files.

## Update an existing installation

Save any changes you are working on. Stop the previous servers with Ctrl+C. Use the same Python environment as before.

```sh
git switch main
git pull --ff-only origin main
python start.py
```

Open [localhost:5173](http://localhost:5173). Keep the terminal open. The launcher starts the API on 127.0.0.1 port 8000 and creates the local access token. Leave the token and `frontend/.env.local` private. Use Ctrl+C to stop both servers. Docker and an AI key are optional.

## First installation

Install Git, Python 3.13 and Node.js 22.12+ (Node 24 works). Clone once if needed.

```sh
git clone https://github.com/Harsh-Yadav-664/ML-Pilot.git
cd ML-Pilot
```

### Windows PowerShell

```powershell
py -3.13 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
npm.cmd ci --prefix frontend
backend\.venv\Scripts\python.exe start.py
```

### macOS or Linux

```sh
python3.13 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
npm ci --prefix frontend
backend/.venv/bin/python start.py
```

For later launches, use the last command for your OS or activate the virtual environment and run `python start.py`. Use that same Python interpreter for the commands below. If dependencies have changed, repeat the pip and npm steps with the app stopped.

## 1. Understand the audit

1. On Home, choose **Quick guide**. Close it with Escape. Select **Try an example**, enable **Show investigation steps**, then select **Review bank model**.
2. Look for **9,043 rows**, **0.7728** reported and measured ROC AUC, and **Do not ship**. The bank wants to decide whom to call. The score can be reproduced, but the timing rule says the model used call duration before the call. Follow **See evidence** and expand **Show proof**. Verify any declared timing rules with the data owner.
3. Check the investigation for two steps and four executions. **Save steps (JSON)** includes technical details. **Download report (HTML)** includes full evidence. Keep both private. **Preview decision brief** shows what **Save brief (TXT)** will contain. Review even aggregate counts before sharing.
4. Clear the investigation checkbox. Choose **Review pre-call model**. Expect **0.4751** and no late inputs under the supplied rules. Removing leakage can expose weak performance. In **Compare with a saved report**, select the first run. The app withholds a score difference because inputs and timing rules changed.
5. Refresh and reopen a report under **Earlier audits**. **Try with sample** runs a separate synthetic copied-label case. To test cancellation, start another investigation and choose **Cancel audit** while the job is pending.

## 2. Check your own predictions

Choose **Start an audit**. Use evaluation rows held out of training, with one row per prediction. Try the historical CSV in the test kit with these fields.

| Field | Value |
|---|---|
| Label column | y |
| Prediction column(s) | score |
| Claimed metric | auc=0.77275893 |
| Check when inputs became available | On |
| Model input columns | age,pdays,previous,duration |
| Timing | Only known later for duration, Known by decision for the others |
| Investigation budget | Up to 4 verified steps |

Choose **Run audit**. Repeat without the timing rules to see which conclusions depend on them. For your own files, enter the headers exactly. A label is what actually happened. The prediction is what the model estimated. Training rows enable overlap checks. Time-sensitive checks require suitable dates. Missing evidence limits what the verdict can tell you.

Other inputs include a saved read-only connection, compatible ONNX or skops models, and authorized prediction endpoints. Use only services you control. An endpoint receives records. Keep private data local unless you have permission to send it. The server refuses pickle and joblib files.

## 3. Build from a table

1. Choose **Build a model → Try the sample table**. The telecom sample contains 7,043 rows and 21 columns. Prediction target **Churn**. Wait for the Random Forest baseline to finish.
2. Review F1, precision, recall and lift. Check **Columns**, search for Churn and confirm its role is target. Review warnings with the person who knows how the data was collected.
3. Open **Experiments**. Filter completed runs, select a run and open its script. Try **Show lineage**. On the dashboard choose **Training script** to download the Python recipe. Inspect scripts before running them.
4. Open **Assistant** to review feature formulas and ask about recorded runs. With a configured provider, check the reason and risk before running one experiment. Automated searches can consume time and provider credit. **Apply AI auto-clean** requests a cleaning recipe and can queue a separate run. Compare results with the baseline. An offline fallback is not an independent expert judgment.
5. Choose **Upload a CSV**. Use a classification dataset with one header row, multiple examples per class and no post-outcome inputs. Choose the outcome column and **Open and train baseline**. Change **Predict** and choose **Load or train** to switch prediction questions. Confirm the experiments change with the outcome and the original runs reappear when you switch back. A scored evaluation file is for the audit workflow. Remove old predictions and any answer copies before training.

## 4. Build from a test database

Use a second terminal in the same folder and Python environment. The following Python script creates 800 synthetic customers. It replaces its output file, so choose a new filename if it already exists. The docker directory name is just the script location.

```sh
python docker/demo-db/generate.py --customers 800 --duckdb mlpilot-test.duckdb
python -c "from pathlib import Path; print(Path('mlpilot-test.duckdb').resolve())"
```

1. Choose **Build a model → Connect a database → DuckDB**. Give it a name, paste the absolute path and select **Save & test**. Check the table relationships and column statistics.
2. Ask “Which customers will stop ordering in the next 30 days?” Choose **Draft the task → Check the labels**. Confirm there are multiple cutoff dates and inspect the class balance. Use **Task editor** to inspect or change entity, eligibility, dates and horizon. A rule-based fallback is expected without a provider.
3. **Confirm** saves the definition. **Start a run** begins training. Watch the log. Test metrics should appear only after training ends. Without a language model you may get only the baseline.
4. Open **Evidence report (HTML)** or Markdown, then **Export bundle (zip)**. In **Score**, select a date with activity in the synthetic data, such as 2024-07-01. Choose **Score** and **Download the full list (CSV)**. Verify that ranked entities and warnings are present where applicable.
5. For a real database use a read-only role. For Postgres credentials prefer the password environment variable option. See [database setup](quickstart.md) and [safety](safety.md).

## 5. Settings and AI app testing

In **Settings**, keep schema and aggregate statistics as the default. Add a column to the never-send list, reload and check persistence. Generate a cleaning request and inspect the prompt log. Remove the test restriction when finished. Treat prompts as private. For AI features set a supported provider variable on the backend, restart the app, then verify the provider and fallback status in the log. Paid providers can incur charges.

Open **Test an AI app** only for a system you own. Review scope, request limits and ownership verification. Use synthetic test data. Inspect the report for what actually ran and what was skipped. The offline provider cannot establish that an app is safe. The browser suite below exercises the local flow and refusal paths without a paid model.

## Automated checks for developers

Stop the app first. Use an activated Python 3.13 environment from the repository root. The backend suite can take tens of minutes. Some integrations require separate services. Use a disposable development environment for browser tests because the launcher writes a test token into the ignored frontend environment file. Restart normally afterward.

```sh
python -m pip install -r backend/requirements-dev.txt
cd backend
python -m pytest -q
cd ../frontend
npm run build
npx tsc --noEmit
npx playwright install chromium
npm run test:smoke -- --workers=1
```

Use an unused SQLite file with the SMOKE_DB environment variable when repeating browser tests. Four Postgres connection tests skip without the dedicated demo service. A clean local run does not certify a public deployment.
