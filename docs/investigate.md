# Investigate a reported score locally

## In the browser

In **Check a model**, enable **Show investigation steps** and choose **Review
bank model**. The first step reproduces the score. The next checks whether
the inputs are available before a call, using the example’s timing rules.
Expand **Replay matched** for each step’s proof. Verify the timing rules
with the data owner before drawing conclusions.

For your own scored CSV, enter the label, a single prediction column and a
claimed metric such as `auc=0.82`. Choose an **Investigation budget** of
1, 2, 4 or 8 steps and **Run audit**. You can add a training CSV. Each file
must fit within 8 MB, 50,000 rows and 64 columns. The default is off.
**Cancel audit** requests cancellation. A running calculation can take time
to finish. The full audit determines the verdict even if the investigation
stops early. An exhausted budget can leave unanswered questions.

Reopen an earlier audit to see its steps. **Save steps (JSON)** downloads a
separate summary with hashes, replay counts and requests. It omits the
underlying observations. Keep it private along with the full HTML report,
which can include feature names and values. No provider is called for
these steps. Use the CLI below for the detailed observations.

## From the command line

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

## Check membership against the fitting logs

When an owner claims an independent score, supply a dedicated, unique text
key in the scored CSV and a local use.csv with exactly two columns. The
first contains opaque, consistently generated row keys and the second labels
a fitting operation. List each participating key once per stage.

    row_id,stage
    r001,preprocessing
    r002,threshold

    python -m mlpilot investigate scored.csv converted decision accuracy=0.82 \
      --row-id review_key --row-use use.csv > trace.json

Use a private directory and protect both files. Each CSV is limited to 8 MB
and 50,000 rows. Use short nonempty keys (up to 128 characters), avoiding
CSV missing-value markers. The score key is removed before ordinary checks.
No row keys appear in the trace. The log fingerprint is still sensitive.
The preprocessing stage records fitting a transform, including a scaler or
selector. Threshold means using labels to optimize a decision cutoff.
Transform-only application and scoring with a frozen cutoff do not belong
in those sets. A missing stage is unavailable. A disjoint stage is clear
only for the supplied identifiers. Changed identifiers, incomplete logs,
incorrect declarations or linked entities can hide reuse.

The opt-in tool runs after claim verification within the same eight-choice
limit. Overlap blocks an independent-score claim. In Python attach
`ml.audit.types.RowUse` to AuditInput with evaluation keys in score order.
Use `run_audit(inp, ["evaluation.row_use"], registry=ROW_CHECKS)` with
ROW_CHECKS from ml.audit.checks.row_use to replay just this private check.
The ordinary audit registry is unchanged.

### Paired historical replay

Run `python -m scripts.row_use_replay` in backend. The script verifies the
scikit-learn 1.9.1 bundled arrays for [Iris](https://doi.org/10.24432/C56C76)
(Fisher) and [Wisconsin Diagnostic](https://doi.org/10.24432/C5DW2B)
(Wolberg et al.), UCI CC BY 4.0. These static tasks have no verified clock
or grouping. Class 1 versus the rest, stratified 40/30/30 partitions, seed
269. Fit scaling and logistic regression on training, choose among 41
thresholds on validation and freeze the result. Score the independent
partition once. Reuse the identical hard predictions in each pair of reviews.
The fit and selection scores are deliberately submitted for an independence
check. They are ineligible as holdout performance.

| Task | Rows in fit / selection / independent | Cutoff | Fit accuracy | Selection accuracy | Independent accuracy |
|---|---|---:|---:|---:|---:|
| Iris | 60 / 45 / 45 | .48 | .76667 | .75556 | .64444 |
| Wisconsin | 227 / 171 / 171 | .26 | .97797 | .98246 | .96491 |

Blind reviews abstained on all six. None identified the four reused cohorts.
With the known stage logs, both fit and both threshold overlaps blocked the
claims. Neither independent cohort triggered a reuse alert. Both independent
reviews still abstained for other missing evidence. One Wisconsin subgroup
finding remained visible. Median seconds per investigation across six cases
were .528 blind and .096 with logs, including replay. Four logged cases
stopped early. These timings depend on the task mix. The experiment tests
membership on complete logs generated by the same script. It provides no
estimate of blind detection gains, log reliability or clinical suitability.
