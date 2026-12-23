# Could the model know that yet?

A team wants to choose whom to call before a marketing campaign. A model includes the length of the call it is about to make. Its evaluation score is reproducible. Its input requirements are impossible at that decision point.

## A two-minute walkthrough

1. Start with the decision. Ask whether the team is choosing whom to call or summarising a completed call. The very same column can be legitimate for the second use.
2. Open the historical report. The claimed ROC-AUC recomputes on the supplied predictions. Scroll to the critical finding. The input list includes `duration`, which the data documentation puts after the decision.
3. Open the pre-call report. The same field is still in the review table. The second estimator excludes it. This isolates the difference between an available column and a model input.
4. Ask for the feature pipeline and arrival logs. An owner can be mistaken. Where timestamps are available, verify the actual rows rather than relying on a declaration alone.

| Locked comparison | Training inputs | Later ROC-AUC | Timing review |
| --- | --- | ---: | --- |
| Historical diagnostic | age, pdays, previous, duration | 0.820844 | Blocked under the stated rules |
| Pre-call | age, pdays, previous | 0.623909 | No conflict under the stated rules |

These are two fixed logistic regressions with training-only standardisation. Each fits the first 32,950 records in source order and scores the same last 8,238 records once. We used the source's date ordering. Exact customer-level separation and same-day boundaries are unknown. The time split alone does not remove within-row leakage. We assumed age and the two previous-campaign fields were available. Check that assumption in a real system.

The difference of 0.197 ROC-AUC describes this historical exercise. It gives no estimate of how often the auditor will detect leakage. The audit runs only score reproduction and availability. A clear result here says nothing about other failure modes. No AI provider participates.

## Reproduce locally

Download the [UCI archive](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip). With backend dependencies installed, run from `backend/` and adjust the path to the zip.

```sh
python -m scripts.bank_timing ../bank+marketing.zip ../bank-reports
```

The script checks the archive digest, reads the nested CSV in memory and writes HTML and JSON for each variant. It does not persist raw records. Source credit goes to Moro, Rita and Cortez, [Bank Marketing](https://doi.org/10.24432/C5K306), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These data cover 2008–2010. They illustrate a failure mode and cannot establish current commercial demand.

## Review an actual export

In **Check a model**, upload scored rows and name the label and prediction columns. Enable **Check when inputs became available**. List only the features used to produce the score. Choose timing for each input. For a row-level check, set **Time column** to the decision timestamp and supply the column that records when each feature first became usable.

```sh
mlpilot audit --data scored.csv --target y --pred-col score --features age,balance \
  --time-col decided_at --availability "age=before,balance=@posted_at" --out review.html
```

```python
from ml.audit.service import audit

review = audit(
    "scored.csv", "y", predictions="score", feature_columns=["age", "balance"],
    time_column="decided_at", availability="age=before,balance=@posted_at",
)
print(review.summary())
```

- `before` means known by decision time. `after` means explicitly unavailable then. These assertions come from the workflow owner or data dictionary. A contradiction blocks release under those assumptions. A file of predictions alone cannot prove what the original estimator used.
- `@posted_at` compares each populated value's recorded arrival with the decision time. ISO timestamps are converted to UTC, with naive values interpreted as UTC. Equal instants count as available. Use explicit offsets and enough precision to distinguish the two events.
- Unspecified features, missing values and invalid timestamps leave gaps. A partial result can report both a verified late row and incomplete coverage. Check the missing evidence section even when other tests pass.
- Use simple column names without commas or equals signs. A rules list may include unused columns in the evaluation file. The timing check considers only listed model inputs. Other statistical checks can still inspect the full table.
- The check covers evaluation rows. It cannot detect backfilled timestamps or infer unseen training transformations. It does not estimate the score impact or remove any feature automatically.

## Where the agent fits

The [builder loop](../backend/ml/agents/run_loop.py) can request candidate features, evaluate them on validation folds, feed back rejection or acceptance and stop at budget or patience limits. A model can earn a large statistical gain from a feature that arrives too late. The availability check gives a reviewer a separate way to challenge that gain. The builder does not automatically acquire these timing rules.
