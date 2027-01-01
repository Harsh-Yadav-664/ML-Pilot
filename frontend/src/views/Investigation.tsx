import {useEffect,useState} from 'react';
import type {AuditRead} from '../api/audits';
import {cancelJob, describeError, getJob} from '../api';
import {Btn, Panel} from '../ui';

const steps: Record<string,string> = {
  'evaluation.claimed_metric':'Recompute the score',
  'evaluation.metric_misuse':'Check how the score was chosen',
  'leakage.availability':'Check when inputs arrived',
  'leakage.target_copy':'Look for copies of the answer',
  'leakage.train_test_overlap':'Compare training and review rows',
  'leakage.preprocessing_fit_on_all':'Check how inputs were scaled',
  'leakage.name_tokens':'Review column names',
  'leakage.post_outcome_features':'Look for information recorded after the outcome',
  'slices.discovery':'Check groups with higher error',
  'evaluation.row_use':'Compare fitting logs with evaluation rows',
};
const decision = {
  blocked:'Stopped at a critical finding',
  abstain:'More evidence needed',
  review:'Ready for human review',
};

export function PendingAudit({audit}: {audit:AuditRead}) {
  const [cancelled,setCancelled]=useState(false);
  const [error,setError]=useState('');
  const [job,setJob]=useState<{step:string|null;progress:number}|null>(null);
  // The audit's own job already reports its step and progress: read it, nothing is computed here.
  useEffect(()=>{
    if (!audit.job_id) return;
    let alive=true;
    const tick=()=>getJob(audit.job_id as string).then(j=>{ if (alive) setJob({step:j.current_step,progress:j.progress}); }).catch(()=>{});
    void tick();
    const t=setInterval(tick,1500);
    return ()=>{ alive=false; clearInterval(t); };
  },[audit.job_id]);
  async function stop() {
    if (!audit.job_id) return;
    setCancelled(true);
    setError('');
    try {await cancelJob(audit.job_id);}
    catch (err) { setError(describeError(err)); setCancelled(false); }
  }
  return <Panel className="mt-3 flex flex-wrap items-center justify-between gap-3 p-4">
    <p role="status" className="text-sm text-bone-dim">{cancelled ? 'Cancellation requested. The current calculation may finish first.' : audit.status==='queued' ? 'Waiting to start…' : 'Running the checks…'}</p>
    {audit.job_id && <Btn size="sm" onClick={stop} disabled={cancelled}>Cancel audit</Btn>}
    {job && audit.status==='running' && <div className="w-full" data-testid="audit-progress">
      <div className="flex justify-between font-mono text-[10px] uppercase tracking-[0.1em] text-mute"><span>{job.step ?? 'Working'}</span><span>{Math.round(job.progress*100)}%</span></div>
      <div className="mt-1 h-1.5 bg-line" role="progressbar" aria-label="Audit progress" aria-valuenow={Math.round(job.progress*100)} aria-valuemin={0} aria-valuemax={100}><div className="h-full bg-copper transition-all duration-700" style={{width:`${Math.min(100,job.progress*100)}%`}}/></div>
    </div>}
    {error && <p role="alert">{error}</p>}
  </Panel>;
}

export function Investigation({audit}: {audit:AuditRead}) {
  const result=audit.investigation;
  if (!result) return null;
  const save=()=>{
    const link=document.createElement('a');
    const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));
    link.href=url;
    link.download='review-steps-'+audit.id+'.json';
    link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  return <section className="space-y-3 border border-line bg-panel/80 p-5 text-sm [overflow-wrap:anywhere]" aria-label="Investigation steps" data-testid="investigation">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div>
        <div className="eyeline">Investigation steps</div>
        <h2 className="mt-2 text-xl font-semibold">{decision[result.outcome]}</h2>
      </div>
      <Btn size="sm" onClick={save}>Save steps (JSON)</Btn>
    </div>
    <p className="text-bone-dim">{result.trace.length} of {result.budget} steps · {result.executions} executions · {result.seconds.toFixed(2)} s · ${result.cost_usd.toFixed(2)} in provider fees</p>
    <p className="text-mute">Each step ran twice locally. Matching results show repeatability. Verify input declarations separately. The verdict above comes from the full audit.</p>
    <ol className="divide-y divide-line">
      {result.trace.map((s,i)=><li key={s.tool} className="py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <strong>{i+1}. {steps[s.tool] ?? s.tool}</strong>
          <span className="text-xs text-bone-dim">{s.found} flagged · {s.unavailable} unavailable</span>
        </div>
        <p className="mt-1 text-bone-dim">{s.why}</p>
        <details className="mt-2 text-xs text-mute">
          <summary className="cursor-pointer text-copper">{s.verified ? 'Replay matched' : 'Unverified'} · {s.seconds.toFixed(2)} s</summary>
          <p className="my-2">{s.tool} · version {s.version} · seed {result.seed}</p>
          <code>SHA-256 {s.proof_sha256}</code>
        </details>
      </li>)}
    </ol>
    {result.requests.length>0 && <div className="space-y-2 rounded-lg bg-panel-2 p-4">
      <strong>What to verify next</strong>
      <ul className="ml-4 list-disc space-y-1 text-bone-dim">{result.requests.map((msg,i)=><li key={i}>{msg}</li>)}</ul>
    </div>}
    <details><summary className="cursor-pointer text-mute">Outside this investigation ({result.not_run.length})</summary>
      <ul className="mt-2 text-bone-dim">{result.not_run.map(name=><li key={name}>{steps[name] ?? name}</li>)}</ul>
    </details>
  </section>;
}
