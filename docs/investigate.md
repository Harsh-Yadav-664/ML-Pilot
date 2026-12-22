# Investigate a reported score locally

Run from backend after installing its requirements. The CSV must contain one
prediction column alongside the target. A shell deadline on Linux also bounds
wall time. Use a local restricted directory for output.

    umask 077
    timeout 120 python -m mlpilot investigate scored.csv converted probability auc=0.82 \
      --features age,duration --availability age=before,duration=after \
      --budget 8 > trace.json

Omit features and availability for a blind investigation. Add --train train.csv
for overlap and scaling, or --time-col cutoff and --availability age=@arrival
for row evidence. Schema names may appear in traces. Keep them private.

Read outcome, requests and not_run before interpreting individual findings.
Blocked indicates a critical finding. Abstain means evidence or budget ran
out. Review means inspect the completed checks. None certifies a score.
A bad claim prompts metric-misuse analysis before the timing check. A late
input stops the search. A suspicious name can trigger a missingness/date
check. Supply requested evidence and rerun with the same seed.

The local command accepts regular CSV files up to 8 MB each. In memory the
predictions-only agent accepts at most 50,000 rows and 64 columns per table,
eight distinct tool choices and two executions per choice. Cost is zero.
Re-run the same command to compare ordered proof_sha256 fields. Each hashes
the corresponding run_audit(inp, [tool], seed=seed).model_dump_json() after
checking that a second execution matches. Replaying a calculation cannot
validate the source declaration. The first trace entry carries the observed
metric and bootstrap interval where available.

## Optional advice

With #256 also installed, Python callers can await
`ml.audit.agent.with_local_advice(inp, gateway, context)` with a schema-only
ContextBuilder and a gateway configured only for the offline stub or an
approved Ollama host. One structured call precedes the bounded loop. That
separate pass has a 60-second await timeout and at most eight proposals across
four checks plus the name screen. Only validated slice or post-outcome findings
can prioritize an existing tool. The loop recomputes that tool and its proof.
The stub produced fallback with no valid hints in our smoke run. Local live
inference remains untested. Default CLI uses no provider.

## Historical comparison

Run `python -m scripts.agent_replay /path/to/bank-full.csv` on the SHA-pinned
[UCI Bank Marketing](https://doi.org/10.24432/C5K306) file from #253 (Moro,
Cortez and Rita, CC BY 4.0). This is the 45,211-row edition, distinct from
the 41,188-row walkthrough. Fit standardization and logistic regression on
the first 80%, measure once on the last 9,043. No client identifiers or precise
time boundaries were verified. Replay uses only the scored table and an
optional declaration. Inflated means a deliberately false .99 diagnostic claim.

| Inputs | Later AUC | Evidence | Fixed claim + timing seconds | Agent seconds | Decision |
|---|---:|---|---:|---:|---|
| age, pdays, previous | .47507 | blind | 1.03 | 3.98 | abstain |
| same | .47507 | declared | .95 | 3.90 | abstain |
| same | .47507 | declared, inflated | .98 | 3.97 | abstain |
| plus duration | .77276 | blind | 1.03 | 4.28 | abstain |
| plus duration | .77276 | declared | 1.02 | 2.05 | blocked |
| plus duration | .77276 | declared, inflated | 1.73 | 5.50 | blocked |

Neither method identified the late input blind. Both detected the declared
conflict and both flagged the inflated claims. Training provenance was absent.
Single-run wall times include replay for the agent. Additional coverage and
traceability cost time. No accuracy or speed advantage demonstrated.
