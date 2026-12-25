import { useState } from 'react';
import { useStore } from '../store';
import type { Experiment, ExperimentStatus } from '../types';
import { algoLabel, downloadText, f3, pct, shortId } from '../lib';
import { describeError, exportExperiment } from '../api';
import { STATUS } from '../ui';
import { ExperimentGraph } from '../components/ExperimentGraph';
import { Inspector } from '../components/Inspector';

const sorts = {
  'Newest first': (e: Experiment) => Date.parse(e.created_at),
  'Highest F1': (e: Experiment) => e.metrics.f1 ?? -1,
  'Highest accuracy': (e: Experiment) => e.metrics.accuracy ?? -1,
  'Longest training': (e: Experiment) => e.runtime_seconds,
  'Run ID': (e: Experiment) => e.id,
};

export function ExperimentsView() {
  const { experiments, champion, baseline, selectedId, select, compareBaseline, setCompareBaseline, deploy, demo, toast } = useStore();
  const [graph, showGraph] = useState(false);
  const [status, setStatus] = useState<ExperimentStatus | 'all'>('all');
  const [sort, setSort] = useState<keyof typeof sorts>('Newest first');
  const [reverse, flip] = useState(false);
  const rows = experiments.filter(e => status === 'all' || e.status === status)
    .sort((a,b) => {
      const left = sorts[sort](a);
      const right = sorts[sort](b);
      return left === right ? 0 : (left > right ? -1 : 1) * (reverse ? -1 : 1);
    });
  async function download(id: string) {
    try {
      const r = await exportExperiment(id);
      downloadText(r.filename, r.script);
    } catch (e) {
      toast(describeError(e), 'warn');
    }
  }
  return <section className="runs">
    <div className="section-heading">
      <h2>Compare training runs</h2>
      {champion && <button className="tool" onClick={() => demo ? deploy(champion.id) : void download(champion.id)}>
        {demo ? 'Deploy in demo' : 'Download training script'}
      </button>}
    </div>
    <p className="note">Select a run to inspect the model, its scores and its training script. Lineage shows which experiments built on earlier runs.</p>
    <div className="tools">
      <button className="tool" onClick={() => showGraph(!graph)}>{graph ? 'Show results' : 'Show lineage'}</button>
      {!graph && <>
        <select aria-label="Filter by status" value={status} onChange={e => setStatus(e.target.value as typeof status)}>
          <option value="all">All runs ({experiments.length})</option>
          {Object.entries(STATUS).map(([key,s]) => <option key={key} value={key}>{s.label} ({experiments.filter(e => e.status === key).length})</option>)}
        </select>
        <select aria-label="Sort runs" value={sort} onChange={e => {setSort(e.target.value as typeof sort); flip(false);}}>
          {Object.keys(sorts).map(key => <option key={key}>{key}</option>)}
        </select>
        <button className="tool" aria-label="Reverse sort" aria-pressed={reverse} onClick={() => flip(!reverse)}>{reverse ? '↑' : '↓'}</button>
      </>}
      <label><input type="checkbox" checked={compareBaseline} onChange={e => setCompareBaseline(e.target.checked)}/> Compare to baseline</label>
    </div>
    {graph ? <div className="bg-grid h-[420px] my-5 border border-line"><ExperimentGraph/></div> :
      <div className="run-list">
        <div aria-hidden="true"><span>Model</span><span>Status</span><span>F1</span><span>Accuracy</span><span>F1 change</span><span>Time</span></div>
        {rows.map(e => {
          const ref = compareBaseline ? baseline : experiments.find(p => p.id === e.parent_id);
          const delta = e.metrics.f1 != null && ref?.metrics.f1 != null && e.id !== ref.id ? e.metrics.f1 - ref.metrics.f1 : null;
          return <button key={e.id} aria-pressed={selectedId === e.id} onClick={() => select(selectedId === e.id ? null : e.id)}>
            <span>{algoLabel(e.model_name)} <small>{shortId(e.id)} · {e.feature ?? e.title ?? 'Training run'}</small></span>
            <span>{STATUS[e.status].label}<small>{champion?.id === e.id ? 'Current model' : e.decision !== 'none' && e.decision}</small></span>
            <span><em>F1</em>{f3(e.metrics.f1)}</span>
            <span><em>Accuracy</em>{pct(e.metrics.accuracy)}</span>
            <span><em>F1 change</em>{delta == null ? '—' : (delta > 0 ? '+' : '') + f3(delta)}</span>
            <span><em>Time</em>{e.runtime_seconds.toFixed(1)}s</span>
          </button>;
        })}
        {!rows.length && <p className="note">No runs match this filter.</p>}
      </div>}
    {selectedId && <Inspector key={selectedId}/>}
  </section>;
}
