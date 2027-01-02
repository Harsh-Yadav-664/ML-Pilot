import { useState } from 'react';
import { describeError } from '../api';
import { retrain, type AuditFiles, type AuditRead } from '../api/audits';
import { Btn, CardHeader, Panel, fieldCls } from '../ui';

const FILES = [
  ['data', 'Evaluation rows', '.csv,.tsv,.parquet'],
  ['train', 'Training rows', '.csv,.tsv,.parquet'],
  ['model', 'Model', '.skops'],
] as const;

/** The suggested fixes: tick the ones you agree with, then retrain. The result is a new audit. */
export function Fixes({ audit, files, onStarted }: { audit: AuditRead; files: AuditFiles; onStarted: (a: AuditRead) => void }) {
  const [ticked, setTicked] = useState<number[]>([]);
  const [chosen, setChosen] = useState<AuditFiles>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fixes = audit.fixes ?? [];
  if (fixes.length === 0) return null;
  const blocked = audit.fix_blocked;
  const ready = { ...files, ...chosen };
  const needed = FILES.filter(([role]) => !files[role]);
  const earlier = audit.earlier_retrains ?? 0;

  const approve = () => {
    setBusy(true);
    setError(null);
    retrain(audit.id, ticked, ready)
      .then(onStarted)
      .catch((e) => {
        setError(describeError(e));
        setBusy(false);
      });
  };

  return (
    <Panel>
      <CardHeader title="Suggested fixes" sub="Nothing here has changed your data or your model" />
      <ul data-testid="suggested-fixes" className="divide-y divide-line [overflow-wrap:anywhere]">
        {fixes.map((f, i) => (
          <li key={f.code} className="p-4">
            <label className="flex items-start gap-2 text-[13px] text-bone">
              {!blocked && (
                <input type="checkbox" className="mt-1" checked={ticked.includes(i)} disabled={busy} onChange={(e) => setTicked((t) => (e.target.checked ? [...t, i] : t.filter((n) => n !== i)))} />
              )}
              {f.description}
            </label>
            <pre className="mt-2 overflow-auto whitespace-pre-wrap border border-line bg-ink p-3 font-mono text-[11px] text-bone">{f.code}</pre>
            {!f.safe && <p className="mt-1 text-[12px] text-mute">Check this one yourself first: the data alone does not prove it is wrong.</p>}
          </li>
        ))}
      </ul>
      <div className="space-y-3 border-t border-line p-4 text-[12.5px] text-bone-dim">
        {blocked ? (
          <p data-testid="fix-blocked">{blocked}</p>
        ) : (
          <>
            <p>Tick the fixes you agree with. MLPilot refits a copy of the model with them and audits it again. This audit stays as it is.</p>
            {earlier > 0 && (
              <p role="note" data-testid="fix-reuse" className="text-copper">
                These evaluation rows have already scored {earlier} retrained {earlier === 1 ? 'model' : 'models'}. Picking the best of several tunes against them, so confirm the one you keep on newer rows.
              </p>
            )}
            {needed.length > 0 && (
              <div className="grid gap-3 md:grid-cols-3">
                <p className="md:col-span-3">Uploads are deleted after each audit. Choose the same files again.</p>
                {needed.map(([role, label, accept]) => (
                  <label key={role}>
                    {label}
                    <input type="file" aria-label={`${label} for retraining`} accept={accept} className={fieldCls} onChange={(e) => setChosen((c) => ({ ...c, [role]: e.target.files?.[0] }))} />
                  </label>
                ))}
              </div>
            )}
            <Btn variant="primary" disabled={busy || ticked.length === 0 || FILES.some(([role]) => !ready[role])} onClick={approve}>
              {busy ? 'Starting…' : 'Approve and retrain'}
            </Btn>
          </>
        )}
        {error && <p role="alert" className="text-clay">{error}</p>}
      </div>
    </Panel>
  );
}

const show = (v: number | null | undefined) => (v == null ? 'not available' : v.toFixed(4));

/** On the audit of a refitted model: what was applied, and before against after. */
export function Outcome({ audit, onOpen }: { audit: AuditRead; onOpen: (id: string) => void }) {
  const o = audit.outcome;
  if (!o) return null;
  const changed = o.problems_after != null;
  return (
    <Panel>
      <CardHeader title={changed ? 'After retraining' : 'Nothing changed'} sub="The original audit and model are unchanged" right={<Btn size="sm" onClick={() => onOpen(o.fix_of)}>Open the original audit</Btn>} />
      <div data-testid="fix-outcome" className="space-y-3 p-4 text-[13px] text-bone-dim [overflow-wrap:anywhere]">
        {changed && (
          <table className="w-full max-w-md text-left">
            <thead>
              <tr className="text-mute"><th scope="col"><span className="sr-only">Measure</span></th><th scope="col">Before</th><th scope="col">After</th></tr>
            </thead>
            <tbody className="tabular-nums text-bone">
              {o.metric && <tr><th scope="row" className="font-normal">{o.metric}</th><td>{show(o.before)}</td><td>{show(o.after)}</td></tr>}
              <tr><th scope="row" className="font-normal">Problems found</th><td>{o.problems_before}</td><td>{o.problems_after}</td></tr>
            </tbody>
          </table>
        )}
        <p>{o.note}</p>
        {o.earlier_retrains > 0 && <p className="text-copper">These evaluation rows had already scored {o.earlier_retrains} earlier {o.earlier_retrains === 1 ? 'retrain' : 'retrains'}. Confirm this score on newer rows.</p>}
        {o.applied.length > 0 && <div><p className="text-bone">Applied</p><ul className="list-disc pl-5">{o.applied.map((d) => <li key={d}>{d}</li>)}</ul></div>}
        {o.not_applied.length > 0 && <div><p className="text-bone">Approved, not applied</p><ul className="list-disc pl-5">{o.not_applied.map((d) => <li key={d}>{d}</li>)}</ul></div>}
        {o.trials.length > 0 && (
          <div>
            <p className="text-bone">Tests on folds of the training rows</p>
            <ul className="list-disc pl-5">
              {o.trials.map((t) => (
                <li key={t.description}>{t.description}: {t.metric} falls by {t.gain.toFixed(4)} a row (95% interval {t.low.toFixed(4)} to {t.high.toFixed(4)})</li>
              ))}
            </ul>
          </div>
        )}
        {changed && <p className="text-mute">To keep the refitted model as a file, run <code className="font-mono">mlpilot fix --mode guided --out-model fixed.skops</code> on the same files.</p>}
      </div>
    </Panel>
  );
}
