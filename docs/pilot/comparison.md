# What would an independent score review add?

Research snapshot, 22 December 2026. The decision is whether to pilot a
second review of a tabular score before release. A team with good experiment
tracking may already have most of the parts. First compare against its actual
workflow and a configured combination of Deepchecks and MLflow.

## Alternatives and buying boundaries

Sources are first-party documentation, code and example repositories pinned
below. This is a desk review. No vendor product was benchmarked. Free refers
to software or a stated allowance. Hosting, storage, inference and staff
still cost money. A question mark means the cited evidence leaves a buying
question open. Some live pricing sites refused requests, so verify current
terms before budgeting. Licenses apply to the specified artifacts.

| Tool | What the team can already do | Free or private operation | Paid or managed boundary |
|---|---|---|---|
| [Deepchecks][deepchecks] | Compare [dates][dtime], find [weak tree leaves][weak] and score a [simple baseline][simple]. Package checks into suites. | Python library, AGPL-3.0-or-later. Review license obligations before integration. | README describes managed monitoring and labels managed CI a closed preview. Current plans and price ? |
| [Evidently][evcloud] | Reports, suites, custom metrics, monitoring dashboards, tracing and datasets. | Apache-2.0 library and a basic self-hosted platform. The edition table excludes built-in authentication and role controls from OSS. | Commercial matrix lists alerts, scheduling, comparisons, authentication and enterprise self-hosting. [Cloud setup][evsetup] says SaaS ended. Current commercial availability and price ? |
| [MLflow][mlflow] | Track runs and artifacts, [evaluate classic models and enforce metric thresholds][eval], trace agents and evaluate outputs. | Apache-2.0, local or self-hosted platform. | Managed offerings exist. Provider-specific retention, access controls and total price ? |
| [Fiddler][fiddler] | Examples cover class-imbalance drift, monitoring and custom judges. A separate [agent experiment][jev] measures disagreement between judges. | MIT examples. The linked client example requires a platform endpoint and credentials. | Cloud endpoint shown. A free platform tier, private-server terms and price ? |
| [whylogs / WhyLabs][whylogs] | Profile distributions, inspect drift and compare training and serving statistics. | Apache-2.0 library and local visualizations. | A 2025 repository snapshot describes a free Starter service. Current signup, paid plans and private platform availability ? |
| [AutoGluon][autogluon] | Train competing tabular models and ensembles. [Predictor code][agfit] documents validation splits and threshold calibration. | Apache-2.0 library, local fitting. Check optional model licenses separately. | Cloud and SageMaker options are linked. Compute and storage depend on configuration. Bundled service price ? |
| [Giskard][giskard] | v3 supports multi-turn evaluations, judges and scanning. A model can be wrapped as a target. The README assigns the automatic classic ML examples to unmaintained v2. | Apache-2.0 library. Check provider access before sending examples. | Commercial features, price and private server terms ? |
| [Arize Phoenix][phoenix] | OpenTelemetry traces, datasets, experiments and evaluations. | [Self-hosting][pxlicense] is free, including Docker and Kubernetes deployment. [Elastic License 2.0][pxlegal] restricts offering substantial functionality as a managed service. | Arize AX is the separate managed option. Feature parity, allowance and price ? |
| [Langfuse][langfuse] | Trace tool calls, version prompts, curate datasets and evaluate runs. | [Self-hosted core][self] under MIT, including SSO and RBAC. Enterprise directories have separate terms. | [Cloud][cloud] lists Hobby at 50k units/month, two users and 30 days of access. Core starts at USD 29/month and Pro at USD 199/month. Self-hosted enterprise adds audit logs, retention policies and project roles under custom pricing plus ClickHouse costs. |
| [Promptfoo][promptfoo] | Run repeatable LLM evaluations and compare outputs in CI. | MIT CLI and library. Check model and service dependencies per test. | [Enterprise][pfenterprise] lists hosted and on-premises deployments with a dedicated runner for the latter. Price ? |
| [OpenAI Evals][evals] | Reuse an evaluation registry or define custom tests of an LLM system. | MIT framework. The documented setup requires an API key. | Dashboard available. Model usage, data handling and hosted evaluation costs require separate review. |

**Availability conflicts matter.** The prominent discontinuation notices in
both Evidently docs take precedence here over signup instructions lower on
the same pages and the [library README][evidently]. Exclude hosted Evidently
from the default procurement plan pending verification. Keep local whylogs as
the baseline for profiling until a current managed offer can be established.
Do not infer an enterprise platform license from example code or equate
an open client with an installable server.

## What to compare in a pilot

1. **Reconstruct the claim.** Give both reviewers the same predictions, labels,
   model-input list, cohort definition and reported metric. First withhold
   timing, then provide a separately recorded decision timestamp and per-input
   arrival evidence. A train/test date check can catch interleaved splits.
   A column that arrives after every decision can still pass that split check.
   Measure whether each workflow asks for the missing evidence and updates its
   verdict when it arrives.
2. **Repeat a subgroup finding.** Ask a Deepchecks user to export a weak
   segment, freeze the rule and check it on later independent entities.
   Compare this with the [replication draft][confirmation]. Keep downgraded
   findings visible. Count real gaps lost to low power alongside avoided alerts.
3. **Separate selection from verification.** Use explicit validation data
   for threshold selection, a matched low-complexity challenger and an
   MLflow validation gate. Compare the manual steps with the [repair draft][repair].
   Log fit rows, selection rows, transformations and threshold trials. A score
   table alone cannot establish how many thresholds were tried.
4. **Test the agent as a decision process.** Compare a fixed check list with
   the [bounded investigator][agent]. Save admissible tool names, order,
   missing inputs, proof digests, calls, latency and costs. An existing trace
   platform could store redacted events. Keep the local trace as the baseline.
   Replay a changed claim and a missing timing declaration. Score the next
   action and the resulting evidence separately.

The pilot hypothesis is that a reviewer can reach a reproducible decision with
fewer manual handoffs. None of the source comparisons establishes uniqueness.
The draft Bank Marketing replay missed late duration in blind mode, and its
additional verification took longer. The draft panel caught one of six
threshold-selection cases. Four externally supported subgroup gaps were
downgraded. These are reasons to measure abstentions and missed escalations.

## Prospective scorecard

Use the [intake checklist](checklist.md) and [data handling notes](data_handling.md).
Start with approved public data. Freeze the case list, entity partitions,
thresholds and compute budget before any reviewer sees labels. Assign separate
reviewers or counterbalance order on different cases to avoid recall. Include
an untouched later cohort per task and rotate reviewers across tools. Grade
blind and metadata-assisted runs separately. A reviewer independent of the tool
author adjudicates disputed cases from provenance records.

| Measure | Record for each workflow | Proposed decision rule |
|---|---|---|
| Safety | Unauthorized egress, retained private files, unsafe loads, repeated final reads | Stop on any occurrence. Keep the pilot single-operator until tenant isolation is separately proven. |
| Evidence | Case ID, data and environment hashes, tool versions, independent rerun verdict | Require every blocking verdict to reproduce or send it to manual review. |
| Detection | Confirmed defects caught / known defects, clean cases escalated / controls, unknown and abstained counts | Preserve paired recall and reduce severe control alerts. Separately inspect every lost severe finding. If the cohort is too small, report uncertainty and extend the trial. |
| Repair | Same validation rows, challenger delta, paired interval by entity or time block, final read count | Approve explicitly. Require the prespecified floor and positive lower bound before one final read. Quarantine a final failure and obtain fresh data before retuning. |
| Operator effort | Minutes to verified decision, handoffs, proof replay failures, p50/p95 wall time, CPU, peak memory and external spend | Agree on a time and cost ceiling at intake. Continue only if reviewer time improves within budget and evidence quality holds. |

Report paired counts, intervals and the number of independent datasets.
Repeated seeds on the same rows are sensitivity checks. Publish unresolved
cases and failure reasons alongside wins. Keep deployment decisions separate
from acceptance of the experiment.

[agent]: https://github.com/Harsh-Yadav-664/ML-Pilot/blob/f3b5fb86691144f80b2bb9de4a001452b4b9fced/docs/investigate.md
[agfit]: https://github.com/autogluon/autogluon/blob/077daa65e5da73b69166ce459c5be3da8d7f0355/tabular/src/autogluon/tabular/predictor/predictor.py
[autogluon]: https://github.com/autogluon/autogluon/tree/077daa65e5da73b69166ce459c5be3da8d7f0355#readme
[cloud]: https://github.com/langfuse/langfuse-docs/blob/c73e3e7ecb5b95165726b015068561cb9225c40b/md-override/pricing.md
[confirmation]: https://github.com/Harsh-Yadav-664/ML-Pilot/blob/9c7ea6e95ae34fb7d0913eb7cc296d94015b5457/benchmarks/audit/CONFIRMATION.md
[deepchecks]: https://github.com/deepchecks/deepchecks/tree/98475d17b08a21fca29d533b94b8ec3c70544a85#readme
[dtime]: https://github.com/deepchecks/deepchecks/blob/98475d17b08a21fca29d533b94b8ec3c70544a85/deepchecks/tabular/checks/train_test_validation/date_train_test_leakage_overlap.py
[eval]: https://github.com/mlflow/mlflow/blob/8e0d554d32b4bdaaffcfd534daf1c6dbea09546c/docs/docs/classic-ml/evaluation/index.mdx
[evals]: https://github.com/openai/evals/tree/8eac7a7de5215c907fbddc30efdaf316913eccdd#readme
[evcloud]: https://github.com/evidentlyai/docs/blob/5739be57fcd7916042489be1dd9e5671ab9fa831/faq/oss_vs_cloud.mdx
[evidently]: https://github.com/evidentlyai/evidently/tree/34771fe41c08ca074d96a52aaf4a45cd640cbaf5#readme
[evsetup]: https://github.com/evidentlyai/docs/blob/5739be57fcd7916042489be1dd9e5671ab9fa831/docs/setup/cloud.mdx
[fiddler]: https://github.com/fiddler-labs/fiddler-examples/tree/011da21352ade69795a9c11ac225fc443caa07a3#readme
[giskard]: https://github.com/Giskard-AI/giskard-oss/tree/fc4dc6a9177ebf51e079ad592d808e0967312a0a#readme
[jev]: https://github.com/fiddler-labs/fiddler-examples/blob/011da21352ade69795a9c11ac225fc443caa07a3/experiments/jev-evals/README.md
[langfuse]: https://github.com/langfuse/langfuse/tree/78f34cd461d75d3acb47afbffda27637a67f8755#readme
[mlflow]: https://github.com/mlflow/mlflow/tree/8e0d554d32b4bdaaffcfd534daf1c6dbea09546c#readme
[pfenterprise]: https://github.com/promptfoo/promptfoo/blob/f248b59b641d350a86b1776a40d4e01a9b8ec395/site/docs/enterprise/index.md
[phoenix]: https://github.com/Arize-ai/phoenix/tree/bdfc96cedbacfb9c162dabd2731e3d5ffd0b2a12#readme
[promptfoo]: https://github.com/promptfoo/promptfoo/tree/f248b59b641d350a86b1776a40d4e01a9b8ec395#readme
[pxlegal]: https://github.com/Arize-ai/phoenix/blob/bdfc96cedbacfb9c162dabd2731e3d5ffd0b2a12/LICENSE
[pxlicense]: https://github.com/Arize-ai/phoenix/blob/bdfc96cedbacfb9c162dabd2731e3d5ffd0b2a12/docs/phoenix/self-hosting/license.mdx
[repair]: https://github.com/Harsh-Yadav-664/ML-Pilot/blob/c5b8e64df18ec34573bf908f470f5313c571c533/docs/locked-repair.md
[self]: https://github.com/langfuse/langfuse-docs/blob/c73e3e7ecb5b95165726b015068561cb9225c40b/md-override/pricing-self-host.md
[simple]: https://github.com/deepchecks/deepchecks/blob/98475d17b08a21fca29d533b94b8ec3c70544a85/deepchecks/tabular/checks/model_evaluation/simple_model_comparison.py
[weak]: https://github.com/deepchecks/deepchecks/blob/98475d17b08a21fca29d533b94b8ec3c70544a85/deepchecks/tabular/checks/model_evaluation/weak_segments_performance.py
[whylogs]: https://github.com/whylabs/whylogs/tree/976bc4c15ca1d4a0199360b8d7708b63e4adaa6d#readme
