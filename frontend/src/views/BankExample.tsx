import {useState} from 'react';
import { type AuditForm } from '../api/audits';
import { Btn } from '../ui';
import samples from './bank-sample.json';

// UCI Bank Marketing, CC BY 4.0. Regenerate with backend/scripts/bank_sample.py.
function bankForm(name: keyof typeof samples): AuditForm {
  const {csv, features, claim} = samples[name];
  return {
    data: new File([csv], 'bank-' + name + '.csv', {type: 'text/csv'}),
    target: 'y', predictions: 'score', claim,
    featureColumns: features.join(','),
    availability: features.map(f => f + (f === 'duration' ? '=after' : '=before')).join(','),
  };
}

export function BankExample({busy, run}: {busy:boolean; run:(f:AuditForm)=>void}) {
  const [trace, setTrace] = useState(false);
  const review = (name: keyof typeof samples) => run({...bankForm(name),traceBudget:trace ? 4 : 0});
  return <section aria-label="Bank marketing case" className="bank-case mb-5 grid gap-4 rounded-xl border border-line bg-panel/80 p-5 lg:grid-cols-[1fr_auto] lg:items-center">
    <div className="space-y-2">
      <div className="eyeline">Public example · 9,043 later calls</div>
      <h2 className="text-xl font-semibold">Which customers should the bank call?</h2>
      <p className="max-w-xl text-sm leading-relaxed text-bone-dim">Run the bank model first. It uses the length of a call before anyone picks up. Then review the pre-call model to see what changes without that information.</p>
      <p className="text-xs text-mute leading-relaxed">Predictions from two logistic models · Timing supplied by the example · Adapted from <a className="underline" href="https://doi.org/10.24432/C5K306" target="_blank" rel="noreferrer">UCI Bank Marketing</a> by Moro, Cortez and Rita · <a className="underline" href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a></p>
    </div>
    <div className="flex flex-wrap gap-2 lg:flex-col">
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={trace} onChange={e=>setTrace(e.target.checked)} disabled={busy}/>Show investigation steps</label>
      <Btn variant="primary" onClick={()=>review('historical')} disabled={busy}>Review bank model</Btn>
      <Btn onClick={()=>review('precall')} disabled={busy}>Review pre-call model</Btn>
    </div>
  </section>;
}
