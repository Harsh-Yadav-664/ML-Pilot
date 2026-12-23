import { type AuditReport, SEVERITIES } from '../api/audits';
import { Btn } from '../ui';

// Only static labels and aggregate numbers may enter the brief. Check titles,
// reasons, metric names, snippets and file or column names can contain user data.
const metrics = new Map<string, string>([
  ['accuracy', 'accuracy'], ['acc', 'accuracy'], ['balanced_accuracy', 'balanced accuracy'],
  ['precision', 'precision'], ['recall', 'recall'], ['f1', 'F1'],
  ['auc', 'ROC AUC'], ['roc_auc', 'ROC AUC'], ['auroc', 'ROC AUC'],
  ['pr_auc', 'average precision'], ['average_precision', 'average precision'],
  ['log_loss', 'log loss'], ['r2', 'R²'], ['rmse', 'RMSE'], ['mse', 'MSE'], ['mae', 'MAE'],
]);
const actions = new Map<string, string>([
  ['leakage.availability', 'Confirm when inputs arrive and remove any that arrive after the decision.'],
  ['leakage.target_copy', 'Check for a copy of the outcome in the inputs.'],
  ['leakage.id_column', 'Check whether identifiers let the model recognise individual records.'],
  ['leakage.name_tokens', 'Confirm the meaning of suspicious field names with the owner.'],
  ['leakage.single_feature_predictiveness', 'Verify unusually strong predictors against their source records.'],
  ['leakage.duplicate_rows', 'Inspect repeated records and how they were counted.'],
  ['leakage.global_normalisation', 'Verify which records were used to scale inputs.'],
  ['leakage.train_test_overlap', 'Separate training and evaluation records and entities.'],
  ['leakage.preprocessing_fit_on_all', 'Fit transformations on training rows alone.'],
  ['leakage.random_split_time_order', 'Evaluate on a later period using a frozen model.'],
  ['leakage.post_outcome_features', 'Verify that fields existed before the outcome.'],
  ['evaluation.honest_split', 'Review performance after refitting on a new split.'],
  ['evaluation.claimed_metric', 'Reconcile the metric definition, population and reported score.'],
  ['evaluation.metric_misuse', 'Review the choice of metric and decision threshold.'],
  ['evaluation.row_use', 'Check fitting and threshold selection logs for reused records.'],
  ['slices.discovery', 'Confirm subgroup results on independent records.'],
  ['slices.sensitive_groups', 'Review group performance and sample sizes with the owner.'],
  ['robustness.calibration', 'Compare predicted probabilities with observed rates.'],
  ['robustness.perturbation', 'Test how changes to inputs affect decisions.'],
  ['robustness.drift', 'Check for changes between training and evaluation data.'],
  ['challenger.baselines', 'Compare the model with a simple baseline.'],
]);
const verdicts: Record<AuditReport['verdict'], string> = {
  'do not ship': 'Do not ship',
  'issues found': 'Issues found',
  inconclusive: 'Insufficient evidence',
  trustworthy: 'No blocking findings in the checks performed',
};

function score(metric: AuditReport['claimed_metric'] | AuditReport['honest_metric']) {
  if (!metric) return 'score unavailable';
  const label = metrics.get(metric.name.toLowerCase().trim());
  return label ? label + ' ' + metric.value.toFixed(4) : 'metric omitted. See private report.';
}

function makeBrief(report: AuditReport, demo: boolean): string {
  const measured = report.honest_metric;
  const method = measured?.source_check === 'evaluation.honest_split' ? 'Refitted on a new split.'
    : measured?.source_check === 'evaluation.claimed_metric' ? 'Recomputed on supplied rows.'
    : 'See private report for the evaluation method.';
  const missing = new Set(report.not_checked.map(check => check.check_id));
  const followUps = new Set<string>();
  for (const severity of SEVERITIES) {
    for (const finding of report.findings) {
      if (finding.severity === severity) {
        followUps.add(actions.get(finding.check_id) ?? 'Review additional findings in the private report.');
      }
    }
  }
  return [
    demo ? 'SYNTHETIC DEMO · MODEL REVIEW' : 'MODEL REVIEW',
    verdicts[report.verdict],
    report.run.rows + ' evaluation rows',
    '',
    'Reported ' + score(report.claimed_metric),
    'Measured ' + score(measured),
    ...(measured ? [method] : []),
    report.run.data_hashes.availability ? 'Timing relies on supplied evidence.' : 'Input timing rules absent.',
    '',
    'Findings by severity',
    SEVERITIES.map(s => (report.severity_counts[s] ?? 0) + ' ' + s).join(' · '),
    ...Array.from(followUps, action => '• ' + action),
    '',
    'Unavailable checks (' + missing.size + ')',
    ...Array.from(new Set(Array.from(missing, id => actions.get(id) ?? 'See private report for other gaps.')),
      action => '• ' + action),
    '',
    'Historical results cannot establish future performance. Confirm any missing evidence before release.',
    'Record the intended use, decision owner and next review date with the approved copy.',
  ].join('\n');
}

export function DecisionBrief({report, demo}: {report: AuditReport; demo: boolean}) {
  const text = makeBrief(report, demo);
  function download() {
    const url = URL.createObjectURL(new Blob([text], {type:'text/plain;charset=utf-8'}));
    const link = document.createElement('a');
    link.download = 'model-review.txt';
    link.href = url;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return <details className="border border-line bg-panel/80 p-4 text-sm">
    <summary className="cursor-pointer font-medium text-copper">Preview decision brief</summary>
    <p className="my-3 text-bone-dim">This text omits names, row values and proof snippets. Counts and scores can still be sensitive. Get approval before sharing.</p>
    <pre data-testid="decision-brief" className="mb-4 whitespace-pre-wrap rounded-lg bg-panel-2 p-4 font-sans leading-relaxed">{text}</pre>
    <Btn onClick={download} size="sm">Save brief (TXT)</Btn>
  </details>;
}
