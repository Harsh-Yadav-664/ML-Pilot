# Can we rely on this model score?

[Sample report](sample-audit.md) · [Data handling](data_handling.md)

For a separate review of an owned AI application, use the
[authorisation form and operator checklist](authorisation.md).
Keep the two scopes separate.

**Example decision — hold the claim.** The reported 96% accuracy reproduces
on the submitted rows. Yet the proxy model's ROC AUC falls from 0.9761 to
0.5791 without signal. Those are different metrics. The ablation is a warning.
Corrected accuracy remains unknown. In this demonstration signal is deliberately derived
from the outcome. In a review, ask for its source, timestamp and availability
at inference. Conversely, event_history is legitimate pre-cutoff history.
Preserve it when lineage confirms this. A shared name alone cannot prove leakage.

Refit without unavailable inputs. Freeze preprocessing, model and threshold,
then score once on later, untouched entities after labels mature. Report the
denominator and uncertainty by independent entity. If no such data exist,
mark the prospective score unavailable and agree on a collection window.

## Intake · model owner and reviewer

- [ ] Record decision, accountable owner, approval date, intended population,
      cost of errors, target definition, horizon, label maturity and acceptance rule.
- [ ] Identify one version, training dates, group boundaries, metric, split,
      tuning history and threshold selection rows. Reserve an untouched cohort.
- [ ] Client runs locally. Prepare a CSV or Parquet file with labels and aligned
      probabilities, positive class and cutoff. Add training rows, pseudonymous
      entity keys and feature availability records locally where permitted.
      Predictions alone cannot establish how transformations were fitted.
- [ ] Confirm authority to process the data, permitted operators, access window,
      deletion date, incident contact and who can approve any report release.
      Keep raw rows, identifiers, credentials, models, logs and unredacted
      reports inside the client network. Use offline checks. No external LLM.
- [ ] Before sharing, review even aggregate tables, column names, small groups
      and repro snippets. Suppress identifying details. Release only approved
      summaries, record recipients and confirm deletion of working copies.

## Offer · copy and complete

For [client], we will review [model/version] against [reported metric and
population] for [decision]. Scope covers one frozen submission and a readout.
Day 1 after intake we agree on scope and gaps. Days 2–3 we reproduce the
claim and inspect split integrity, feature provenance and subgroup performance.
Day 4 we review disputed findings with the owner. Day 5 we deliver a decision
memo, evidence with reproduction steps, unavailable checks and an owner and
deadline for each follow-up. Missing access pauses this schedule.

Choose accept for the specified use, hold pending named evidence, or reject
the submitted estimate. Record residual risk and sign-off by [decision maker]
on [date]. Training a replacement, production changes and external system
testing are outside this offer. Agree commercial terms separately.

## Release meeting

Ask the person who can stop the release to complete this record. Include the
approved summary only. Keep the reproduction details with the model owner.

| Decision record | Entry |
|---|---|
| Intended decision, population and frozen model | |
| Claimed score, measured score, metric and evaluation window | |
| Information that exists at the actual decision time | |
| Blocking evidence, uncertain findings and checks that could not run | |
| Decision and residual risk accepted by the owner | |
| One next test, owner, due date and independent evaluation cohort | |
| Reviewer, approver and review date | |

## Rebuild the public sample

From the repository root after installing backend/requirements-dev.txt using
Python 3.13, run `bash docs/pilot/sample.sh`. The script reads the pinned #192
generator from Git (fetching the commit if absent) and replaces only the sample.
Benchmark A adapts [UCI digits](https://doi.org/10.24432/C50P49) by Alpaydin
and Kaynak (CC BY 4.0) with synthetic labels, metadata and a noisy copy.
Seed 102, 16 selected checks. This panel omits challenger, independent refitting
and sensitive-group checks. Rebuild to reproduce the ablation. Individual
snippets check the underlying signal. Library versions can change scores.
