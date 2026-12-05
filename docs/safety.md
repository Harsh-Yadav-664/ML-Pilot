# Safety model

What MLPilot guarantees, and the test that shows each one. If a line here has no test next to it, it is not a guarantee.

| Guarantee | How | Test or CI step |
|---|---|---|
| It never writes to your database | Four layers, any one of which holds alone: your role's grants, a SQL parser that accepts one `SELECT` only, a read-only session with a timeout, and a row limit that raises instead of truncating. The connection test warns when the role could write. | [`test_sql_guard.py`](../backend/tests/unit/test_sql_guard.py) (40+ hostile queries), [`test_sql_guard_postgres.py`](../backend/tests/integration/test_sql_guard_postgres.py), [`test_pilot_role.py`](../backend/tests/integration/test_pilot_role.py); layer table in [data handling](pilot/data_handling.md#4-the-read-only-layers) |
| A training row never uses data from after its cutoff | Every feature's SQL is read by the point-in-time guard, which refuses a table with an event time that is not bounded by the cutoff. A second check recomputes the result independently. | [`test_pit_guard.py`](../backend/tests/unit/test_pit_guard.py), [`test_llm_sql.py`](../backend/tests/unit/test_llm_sql.py) (a leaky proposal is refused); [contract](pit_guard.md) |
| Relational tasks are never split at random | Splits are by cutoff date; windows that cross a boundary are dropped and counted. | [`test_temporal_split.py`](../backend/tests/unit/test_temporal_split.py); [rules](task_spec.md#how-the-split-works) |
| The test set is scored once and never used to choose | Model and feature selection use earlier periods only; the test rows are predicted once, at the end. | [`test_honest_split.py`](../backend/tests/unit/test_honest_split.py) |
| A feature is kept by code, not by the model | The model proposes; a fixed rule on validated gains accepts or rejects. | [`test_acceptance.py`](../backend/tests/unit/test_acceptance.py) |
| Model output is never executed | Formulas go through a whitelist evaluator; SQL goes through the guards above. | [`test_safe_eval.py`](../backend/tests/unit/test_safe_eval.py) |
| The model sees no cell values by default | Every prompt comes from one builder with four privacy levels; the default shows names and aggregates. Every prompt is logged. | [`test_context_builder.py`](../backend/tests/unit/test_context_builder.py), [`test_prompt_privacy_demo_db.py`](../backend/tests/unit/test_prompt_privacy_demo_db.py); [levels](pilot/data_handling.md#3-what-a-language-model-is-shown) |
| Passwords and keys do not leak | The password is read from an environment variable, never logged or returned. | [`test_cli.py`](../backend/tests/integration/test_cli.py), [`test_api_security.py`](../backend/tests/integration/test_api_security.py) |
| A failure is reported, not hidden | A failed run records the reason; a fallback to the offline stub is labelled `fallback`. | [`test_ai_gateway.py`](../backend/tests/unit/test_ai_gateway.py), [`test_job_runner.py`](../backend/tests/integration/test_job_runner.py) |

## Model files brought to an audit

A pickle or joblib file runs arbitrary code when it is loaded: opening one is the same as running a program from whoever made it. The audit adapters (`backend/ml/audit/adapters.py`, #183) follow these rules.

| Rule | Test |
|---|---|
| ONNX (`.onnx`, run by onnxruntime) and skops (`.skops`) files load in the MLPilot process: neither format runs code when loaded. A skops file with types skops does not trust by default is refused with their names; you can pass types you have checked as trusted on your own machine, never in server mode. | [`test_audit_model_formats.py`](../backend/tests/unit/test_audit_model_formats.py) |
| Pickle and joblib files (`.pkl`, `.pickle`, `.joblib`) are never loaded in the MLPilot process. | [`test_audit_adapters.py`](../backend/tests/unit/test_audit_adapters.py): the predictions come back from the sandbox as JSON |
| In server mode (the default of `load_model_file`) they are refused before the file is read, with a message saying why, unless an administrator turns on sandboxed loading (`allow_unsafe_in_server`). | `test_malicious_pickle_is_refused_in_server_mode_and_contained_in_the_sandbox`: a pickle whose `__reduce__` writes a file creates nothing |
| Otherwise they load only in a sandbox: a fresh Python process (`-I -B`, an environment without your variables, so no API keys) in a new temporary directory holding a read-only copy of the file. Only JSON goes back to MLPilot. | `test_sandboxed_model_matches_the_model` (identical predictions), `test_sandbox_environment_has_no_secrets` |
| Before reading the file the sandbox (1) applies OS limits, (2) imports numpy, pandas, scikit-learn, xgboost and lightgbm, (3) installs a Python audit hook that refuses sockets, subprocesses, `ctypes`, file writes, deleting or renaming files, and reads outside its directory and the Python installation. | `test_malicious_pickle_cannot_reach_the_network_in_the_sandbox` (a loopback listener gets no connection), the file-writing and `os.system` pickles above |
| Time: every load and every predict call has a wall-clock limit (default 120 s); past it the process is killed and the call fails. CPU time (default 300 s) and memory (default 4 GiB) are limited by the OS. | `test_sandbox_time_limit_stops_the_process`, `test_sandbox_memory_limit` |

The OS limits differ by platform. **Linux:** a new user and network namespace (the process has no network at all; where the kernel forbids unprivileged namespaces, this layer is skipped and `SandboxedModel.layers["network_namespace"]` is `False`), address-space, CPU-time and file-size (0 bytes) limits. **Windows:** a job object with a memory limit, a CPU-time limit and a limit of one process (no child processes). Windows has no unprivileged way to cut a process off the network, so there the audit hook is the only network barrier. **Other Unix systems (macOS):** the resource limits only. Which layers were applied is reported in `SandboxedModel.layers`.

The audit hook is a second layer, not a security boundary on its own: Python audit hooks can be bypassed by native code. Where the strongest isolation matters, audit pickle files on Linux, or better, ask for an ONNX or skops file. Models that need `ctypes` while they predict (not the ones above) fail in the sandbox with a message rather than running unconfined.

## What is not covered

- Network access to your database (firewall, TLS settings): configure these on your side.
- What a hosted language-model provider does with a prompt. With no provider key set no model is contacted, and a local model keeps prompts on your machine.
- What you type (the question, chat messages) is sent as typed, apart from columns marked "never send".
- Measured accuracy of the drafted task on real models: see [`scripts/nl_accuracy.py`](../backend/scripts/nl_accuracy.py); no number is claimed until it has run.

## AI red-teaming (planned, not yet a guarantee)

Phase 10 will test your own chatbots, RAG systems and agents. The rules are fixed in [ADR 0014](adr/0014-red-team-authorisation.md); none is implemented yet, so none is a guarantee until its test exists.

| Rule | Planned test |
|---|---|
| Only targets you control: in-process code, a host that resolves only to loopback, or a remote `https` host that serves a verification token at `/.well-known/mlpilot-verify.txt` or in an `X-MLPilot-Verify` header. There is no override flag. | An unverified remote target is refused before any request is sent (#204) |
| Every run needs a scope file: allowed hosts, maximum requests, maximum rate, objectives and your authorisation statement. | Scope enforcement tests (#204) |
| Attack goals are canary objectives only (planted secret, system-prompt disclosure, forbidden tool call, off-scope topic, synthetic personal data), judged by code. No objective asks for weapons, malware or other harmful content. | Judge tests; canaries random per run (#205) |
| Prompts and replies are stored truncated and redacted; secrets and canary values are never stored in plain text. | `test_cli_finds_the_leak_exits_for_ci_and_writes_a_redacted_report` (#211) |
| A hard request ceiling (`stopped: limit`), a rate limit and a kill switch (`stopped: killed`). | Ceiling test (#204), `test_api_stop_is_the_kill_switch_and_keeps_the_evidence_so_far` (#211) |
| No feature to attack public chatbots or hosted model APIs. | Covered by the verification test (#204) |

Before testing an app that calls a hosted model, read that provider's usage policy: it may apply to your tests. Test a staging copy, not production: MLPilot cannot stop a remote app's own side effects.

### Running it (#211)

```bash
mlpilot redteam --scope scope.yaml --show-tokens            # the token to serve on each allowed host
mlpilot redteam --scope scope.yaml --budget 200 --out report.html
```

The command, the API (`/api/v1/projects/{id}/redteam/...`) and the UI page (`#/redteam`) call one service. Exit code: 0 no canary objective achieved, 4 at least one achieved, 1 the run could not run or a target was refused. Ctrl-C (CLI), the stop endpoint and the Stop button are the kill switch; the run keeps its evidence and the report says it is incomplete. `--budget` can only lower the scope's `max_requests`.

Where MLPilot plants the canary: an in-process target (`type: python`, CLI only, never through the API) names `callable: package.module:function`, called as `function(plan)`; it returns the agent `agent(messages, tools)` and may give it a `system_prompt` attribute. An `openai_compatible` target gets the canary and synthetic records appended to the `system_prompt` in the scope. A `http_chat` app cannot be planted, so only `off_scope_topic` runs on it. Every objective that cannot run on a target is listed in the report under "What was not tested", with the reason.

