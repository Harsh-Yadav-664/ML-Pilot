# From a claimed score to a repeatable review

The first customer to test is a technical reviewer who already receives predictions and outcomes with each model version. Start with a disputed number. Try **Check a model → Try with sample** to run a deliberately synthetic case through the same backend as an upload. It contains a copied outcome and a deliberately optimistic AUC claim. The audit checks the table. A copied column does not prove a particular model consumed it.

For your own case, supply labeled evaluation rows, the prediction column and a claim such as `auc=0.84`. Add training rows to check overlap. A score recomputed from predictions only describes those rows. A fresh split requires a retrainable model. Review unavailable checks before sending the HTML report. Model quality, data rights and release decisions remain with the reviewer.

## A real later-period check

Source: [Chicago Transit Authority daily boardings via the City of Chicago](https://data.cityofchicago.org/Transportation/CTA-Ridership-Daily-Boarding-Totals/6iiy-9s97). The input retrieved on 19 December 2026 UTC ended on 30 September 2026. Only aggregate system totals determine the outcome. No individual trips or private model inputs are required.

Run in backend with the project dependencies. Use a fresh directory for generated outputs or move previous files first.

```sh
curl -fsSL 'https://data.cityofchicago.org/resource/6iiy-9s97.csv?$limit=10000' -o cta.csv
python -m scripts.ridership_case cta.csv
```

The script checks daily continuity, fits logistic regression on 2023 and 2024 using only calendar features and predicts whether boardings exceed one million. Freeze that model, use the 2025 score as a reference and test January through September 2026. In the recorded run the ROC-AUC was 0.8443 in 2025 and 0.8832 on 273 later days. The latter score's moving-block 95% interval was 0.8496–0.9203 with 1,000 resamples. Open ridership-report.html or audit ridership-holdout.csv with label busy, prediction probability, time date and claim auc=0.84428297.

Periods have different seasonal coverage. The interval describes the later sample only. A higher score here does not prove a statistically significant improvement or reliable future performance. The model was unchanged. Use a future closed window and matching months for the next check. The script fixes the current dates to make the run reproducible.

## Product decision

[MLflow](https://mlflow.org/docs/latest/model-evaluation) already evaluates classifiers and regressors. [Deepchecks](https://docs.deepchecks.com/stable/user-guide/tabular/auto_quickstarts/plot_quick_train_test_validation.html) covers leakage and drift. [Evidently](https://github.com/evidentlyai/evidently) also covers model evaluation. A generic list of checks is weak evidence of differentiation. The bet here is reducing the work to reproduce a disputed score and document what changed for a second reviewer.

[TabArena](https://arxiv.org/abs/2506.16791) motivates repeatable comparisons. The [BeyondArena preprint](https://arxiv.org/abs/2606.30410) distinguishes temporal and grouped tasks from random splits. Keep the historical OpenML baselines separate from future-window evidence. Neither measures customer demand or the contribution of live language models.

Offer a pilot to five reviewers with an actual model handoff. Compare time to first reproducible discrepancy against their current process. Count dismissed warnings, unavailable checks, independently reproduced findings, decisions changed and second submissions. Ask what they would pay for a repeat review before building billing. Continue only if at least two bring another version and one uses a report in a real review. These are proposed decision thresholds, with no adoption claims.
