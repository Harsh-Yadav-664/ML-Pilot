import { useState } from 'react';
import { ArrowRight, Download, TriangleAlert } from 'lucide-react';
import { describeError, exportExperiment } from '../api';
import { useStore } from '../store';
import { algoLabel, downloadText, f3, pct } from '../lib';
import { MiniHist } from '../ui';
import type { Experiment } from '../types';

function Performance({ model }: { model: Experiment }) {
  const { metrics } = model;
  const scores = [
    ['Precision', metrics.precision, 'Of the cases flagged, how many were positive?'],
    ['Recall', metrics.recall, 'Of all positive cases, how many did the model find?'],
    ['Accuracy', metrics.accuracy, 'How often was the prediction correct overall?'],
  ] as const;
  return <>
    <div className="score-pair">
      <div><span>F1 score</span><b>{f3(metrics.f1)}</b><small>Balance of precision and recall</small></div>
      <div><span>Lift in top 10%</span><b>{metrics.lift_at_10pct == null ? '—' : metrics.lift_at_10pct.toFixed(2) + '×'}</b>
        <small>Positive rate vs. all cases</small></div>
    </div>
    <dl className="score-bars">
      {scores.map(([name, value, help]) => <div key={name}>
        <dt>{name}</dt>
        <dd>{value != null && <span style={{width: pct(value)}}/>}</dd>
        <dd>{pct(value)}</dd>
        <dd>{help}</dd>
      </div>)}
    </dl>
    <p className="note">Scores describe held-out rows. Check for data leakage before relying on them. A dash means the run did not report that metric.</p>
  </>;
}

export function Dashboard() {
  const { experiments, champion, baseline, metrics, warnings, target, demo, select, setView,
    setAgentOpen, cleaning, autoClean, toast, feed } = useStore();
  const [saving, setSaving] = useState(false);
  const failure = feed.find(f => f.id === 'baseline-error');
  const running = experiments.find(e => e.status === 'running' || e.status === 'queued');
  const failed = experiments.find(e => e.status === 'failed' || e.status === 'rejected_invalid');
  const ideas = feed.filter(f => f.kind === 'suggestion' && !f.expId);
  const risk = warnings.filter(w => w.severity === 'high').length;
  async function save() {
    if (!champion) return;
    setSaving(true);
    try {
      const { filename, script } = await exportExperiment(champion.id);
      downloadText(filename, script);
    } catch (err) {
      toast(describeError(err), 'err');
    } finally {
      setSaving(false);
    }
  }
  return <div className="result-grid">
    <section>
      <div className="section-heading">
        <h2>Model performance</h2>
        {champion && !demo && <button className="tool" disabled={saving} onClick={save}><Download size={15}/> Training script</button>}
      </div>
      {failure?.kind === 'text' && !champion && !running ? <p role="alert" className="mt-4 text-clay">{failure.text}</p> :
      <p role="status" className="model-state">
        {champion ? `${algoLabel(champion.model_name)} holds the lead${champion.id === baseline?.id ? ' · Baseline' : ''}`
          : failed && !running ? 'Training did not finish' : 'Training a baseline to predict ' + target + '…'}
      </p>}
      {running && champion && <p role="status">Another run is {running.status}. Scores below are from the current best model.</p>}
      {champion ? <Performance model={champion}/> : !failure &&
        <p className="note">{failed && !running ? failed.error || 'Open Experiments to inspect the failed run.' : 'Your baseline is the first model. Results appear here automatically when training finishes.'}</p>}
      <button className="text-link" onClick={() => { select(champion?.id ?? failed?.id ?? null); setView('experiments'); }}>
        Inspect experiments ({experiments.length}) <ArrowRight size={15}/>
      </button>
    </section>
    <aside>
      <h2>Data quality</h2>
      <dl className="quality">
        <div><dt>Missing values</dt><dd>{pct(metrics?.missing_data_percent, 2)}</dd></div>
        <div><dt>Duplicate rows</dt><dd>{metrics?.duplicate_rows.toLocaleString() ?? '—'}</dd></div>
        <div><dt>Possible leaks</dt><dd>{warnings.length}{risk > 0 && <span className="text-clay"> · {risk} high risk</span>}</dd></div>
      </dl>
      <p className="note">{warnings.length ? 'Check flagged columns for clues that would be unavailable at prediction time.' : 'No leakage warnings from this scan. Confirm when the inputs became available.'}</p>
      <button className="text-link" onClick={() => setView('columns')}>Review columns <ArrowRight size={15}/></button>
      <h2 className="mt-6">Improve the model</h2>
      <p className="note">Try a cleaning recipe in a separate run, or inspect proposed formulas before testing them. Your original file stays unchanged.</p>
      <div className="tools">
        {!demo && <button className="tool" onClick={autoClean} disabled={cleaning}>{cleaning ? 'Preparing…' : 'Apply AI auto-clean'}</button>}
        <button className="tool" onClick={() => setAgentOpen(true)}>Feature ideas ({ideas.length})</button>
      </div>
    </aside>
  </div>;
}

export function Columns() {
  const { columns, warnings, target } = useStore();
  const [filter, setFilter] = useState('');
  const rows = columns.filter(c => c.name.toLowerCase().includes(filter.trim().toLowerCase()));
  return <section>
    <div className="section-heading">
      <h2>Columns and warnings</h2>
      <input type="search" placeholder="Filter by name" aria-label="Filter columns" value={filter} onChange={e => setFilter(e.target.value)}/>
    </div>
    <p className="note">The outcome is <b>{target}</b>. Check each input against what you would know at the moment of prediction.</p>
    {warnings.map(w => <div className="warning-line" key={w.id}>
      <TriangleAlert size={16}/><span><b>{w.column} · {w.severity}</b> {w.message}</span>
    </div>)}
    <div className="column-scroll" tabIndex={0} role="region" aria-label="Columns table, scrolls sideways on small screens">
      <table>
        <thead><tr>{['Column','Role','Type','Unique values','Missing','Distribution'].map(h => <th key={h}>{h}</th>)}</tr></thead>
        <tbody>{rows.map(c => <tr key={c.name}><th>{c.name}</th><td>{c.role}</td><td>{c.dtype}</td>
          <td>{c.unique.toLocaleString()}</td><td>{c.missing_pct.toFixed(1)}%</td>
          <td>{c.dist.length ? <MiniHist data={c.dist}/> : '—'}</td></tr>)}</tbody>
      </table>
    </div>
    {!rows.length && <p role="status">No matching columns.</p>}
  </section>;
}
