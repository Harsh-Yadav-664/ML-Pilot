import { useEffect, useState } from 'react';
import { type AuditRead, type AuditReport, type AuditForm, type AuditSummary, getAudit } from '../api/audits';
import { describeError } from '../api';
import { Panel, fieldCls } from '../ui';

export function demoAudit(): AuditForm {
  const rows = ['signal,copied_outcome,outcome,score'];
  for (let i = 0; i < 320; i++) {
    const x = Math.sin(i * 7.173);
    const label = Number(x + Math.cos(i * 3.51) > 0);
    rows.push([x, label, label, 0.5 + 0.4 * x].join(','));
  }
  return {
    data: new File([rows.join('\n')], 'synthetic-demo.csv', { type: 'text/csv' }),
    target: 'outcome', predictions: 'score', claim: 'auc=0.99',
  };
}

function Difference({current, other}: {current: AuditReport; other: AuditReport}) {
  const a = current.run, b = other.run;
  const left = current.honest_metric, right = other.honest_metric;
  const same = a.data_hashes.data && a.data_hashes.data === b.data_hashes.data && a.target === b.target
    && a.data_hashes.availability === b.data_hashes.availability
    && a.time_column === b.time_column && a.data_hashes.train === b.data_hashes.train;
  const comparable = same && left && right && left.name === right.name && left.source_check === right.source_check &&
    a.check_versions[left.source_check] === b.check_versions[right.source_check] && a.seed === b.seed
    && a.check_versions[left.source_check] !== undefined
    && Object.entries({...a.library_versions, ...b.library_versions}).every(([key]) => a.library_versions[key] === b.library_versions[key]);
  const changed = (x: AuditReport, y: AuditReport) => {
    const ids = new Set(y.findings.map(f => f.check_id));
    const unavailable = new Set(y.not_checked.map(f => f.check_id));
    return [...new Set(x.findings.map(f => f.check_id))].filter(id =>
      !ids.has(id) && !unavailable.has(id) && y.clear_checks.includes(id) && x.run.check_versions[id] === y.run.check_versions[id]);
  };
  return <div className="mt-3 space-y-2 text-sm" data-testid="comparison">
    {comparable && left && right ? <p>Measured {left.name} · selected {right.value.toFixed(4)} → current {left.value.toFixed(4)} · difference {(left.value-right.value).toFixed(4)}</p>
      : <p className="text-copper">{same ? 'Metric, method or run settings differ or are unavailable.' : 'The evaluation rows, training inputs, timing rules or target differ.'} Score difference withheld.</p>}
    {same && <>
      <p>Now flagged · {changed(current,other).join(', ') || 'None'}</p>
      <p>Now clear · {changed(other,current).join(', ') || 'None'}</p>
      <p className="text-mute">Only checks run in both reports with the same version are compared. A change alone cannot establish a model improvement.</p>
    </>}
  </div>;
}

export function Evidence({audit, past}: {audit: AuditRead; past: AuditSummary[]}) {
  const [choice,setChoice] = useState('');
  const [other,setOther] = useState<AuditRead | null>(null);
  const [error,setError] = useState('');
  useEffect(() => {
    if (!choice) return;
    let active = true;
    getAudit(choice).then(result => { if (active) setOther(result); })
      .catch(err => { if (active) setError(describeError(err)); });
    return () => { active = false; };
  }, [choice]);
  const report = audit.report;
  if (!report) return null;
  const skipped = new Set(report.not_checked.map(n => n.check_id)).size;
  const total = Object.keys(report.run.check_versions).length;
  const metric = report.honest_metric;
  const alternatives = past.filter(a => a.id !== audit.id && a.status === 'succeeded');
  return <Panel className="space-y-4 p-5">
    <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
      {[
        ['Claimed', report.claimed_metric?.value.toFixed(4) ?? '—'],
        ['Measured',metric?.value.toFixed(4) ?? '—'],
        ['Checks run', (total-skipped)+' / '+total],
        ['Unavailable', skipped],
      ].map(([name, value]) => <div key={name}><div className="text-xs text-mute">{name}</div><strong className="text-2xl font-medium tabular-nums">{value}</strong></div>)}
    </div>
    <p className="text-bone-dim">{metric ? metric.name+' · '+(metric.source_check === 'evaluation.honest_split' ? 'Retrained on a new split.' : 'Recomputed on supplied rows.') : 'No comparable score recorded.'} {report.run.time_column ? 'Time field supplied: '+report.run.time_column+'.' : 'No time field supplied.'} Historical evidence cannot guarantee future accuracy.</p>
    {metric && ['auc','roc_auc','auroc'].includes(metric.name.toLowerCase()) &&
      <p className="text-sm text-mute">ROC AUC measures how well the model ranks positive cases above negative ones. A score of 0.5 is chance level and 1 is perfect ranking. It does not tell you whether the inputs were available in time.</p>}
    {report.run.data_hashes.availability && <div className="rounded-lg border border-line p-3 text-sm">
      <div className="font-medium">When inputs became available</div>
      <p className="mt-1 text-bone-dim break-words">{String(audit.input.availability ?? '')}</p>
      <p className="mt-1 text-mute">{report.clear_checks.includes('leakage.availability')
        ? 'No late inputs under the supplied rules.'
        : 'Review the timing evidence under Findings.'} Verify declarations with the data owner.</p>
    </div>}
    {alternatives.length > 0 && <label className="block">Compare with a saved report
      <select className={fieldCls+' mt-2'} value={choice} onChange={e=>{
        const id=e.target.value;
        setChoice(id);setOther(null);setError('');

      }}>
        <option value="">Select a report</option>
        {alternatives.map(a=><option key={a.id} value={a.id}>{String(a.input.data ?? 'Audit')} · {new Date(a.created_at).toLocaleString()}</option>)}
      </select>
    </label>}
    {choice && !other && !error && <p role="status">Loading comparison…</p>}
    {error && <p role="alert">{error}</p>}
    {other?.id===choice && other.report && <Difference current={report} other={other.report}/>}
  </Panel>;
}
