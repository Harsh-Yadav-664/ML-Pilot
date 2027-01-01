import { useEffect, useState } from 'react';
import { describeError } from '../api';
import { listRuns, type RunState } from '../api/runs';
import { goRun } from '../route';
import { Led } from '../ui';

const COLOR: Record<string, string> = { completed: '#72dfc1', running: '#b4a4ff', queued: '#b4a4ff', failed: '#ff978e', cancelled: '#ff978e' };

/** Past and running relational runs, newest first; a live one refreshes itself. Values are the API's. */
export function RunHistory() {
  const [runs, setRuns] = useState<RunState[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const liveNow = runs?.some((r) => r.status === 'queued' || r.status === 'running') ?? true;
  useEffect(() => {
    let stop = false;
    const load = () =>
      listRuns()
        .then((r) => !stop && (setRuns(r), setError(null)))
        .catch((e) => !stop && setError(describeError(e)));
    void load();
    const t = liveNow ? setInterval(load, 3000) : undefined;
    return () => {
      stop = true;
      clearInterval(t);
    };
  }, [liveNow]);
  if (error) return <p className="text-[12px] text-clay">{error}</p>;
  if (!runs?.length) return null;
  return (
    <section data-testid="run-history" aria-label="Recent runs" className="mt-8">
      <h2 className="mb-3">Recent runs</h2>
      <ul className="divide-y divide-line border border-line">
        {runs.map((r) => {
          const m = r.champion_val_metrics;
          const key = m && 'pr_auc' in m ? 'pr_auc' : m ? Object.keys(m)[0] : null;
          return (
            <li key={r.id}>
              <button onClick={() => goRun(r.id)} className="grid w-full grid-cols-[1fr_auto] items-center gap-x-4 px-4 py-2.5 text-left hover:bg-panel-2">
                <span className="min-w-0">
                  <span className="block truncate text-[13.5px] font-semibold text-bone">{r.task_name ?? 'Run'}</span>
                  <span className="block font-mono text-[10.5px] text-mute">
                    {(r.started_at ?? r.finished_at)?.slice(0, 16).replace('T', ' ') ?? 'not started'} · {r.rounds} tried · {r.accepted} kept
                    {key && m ? ` · val ${key} ${m[key].toFixed(3)}` : ''}
                  </span>
                </span>
                <span className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-[0.1em]" style={{ color: COLOR[r.status] ?? '#a8acbf' }}>
                  <Led color={COLOR[r.status] ?? '#a8acbf'} pulse={r.status === 'running'} />
                  {r.status}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
