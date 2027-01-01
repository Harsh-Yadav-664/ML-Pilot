import type { NarrationItem, RunState } from '../api/runs';
import { Led } from '../ui';
import { cn } from '../utils/cn';

type Stage = 'done' | 'active' | 'waiting' | 'failed';
type Round = {
  n: number;
  name: string | null;
  accepted: boolean;
  vetoed: boolean;
  rejected: string | null;
  gain: { mean: number; ci95: [number, number] } | null;
};

/** One entry per feature round, read from the run's own `feature_decision` events. */
export function roundsOf(items: NarrationItem[]): Round[] {
  return items
    .filter((i) => i.type === 'feature_decision' && (i.payload as { status?: string }).status !== 'no_llm')
    .map((i) => {
      const p = i.payload as Record<string, unknown>;
      const g = p.gain as { mean?: number; ci95?: [number, number] } | undefined;
      return {
        n: Number(p.round),
        name: (p.name as string | null) ?? null,
        accepted: p.accepted === true,
        vetoed: p.vetoed === true,
        rejected: p.status !== 'proposed' ? String(p.stage ?? p.status) : null,
        gain: g && g.mean != null && g.ci95 ? { mean: g.mean, ci95: g.ci95 } : null,
      };
    });
}

const fmt = (s: number) => (s >= 90 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${Math.round(s)}s`);

function Meter({ label, used, limit, text }: { label: string; used: number; limit: number | null; text: string }) {
  const pct = limit ? Math.min(100, (used / limit) * 100) : null;
  return (
    <div className="min-w-40 flex-1">
      <div className="flex justify-between font-mono text-[10px] uppercase tracking-[0.1em] text-mute">
        <span>{label}</span>
        <span className="text-bone-dim">{text}</span>
      </div>
      <div className="mt-1 h-1.5 bg-line" role="meter" aria-label={label} aria-valuenow={Math.round(pct ?? 0)} aria-valuemin={0} aria-valuemax={100}>
        {pct != null && <div className={cn('h-full transition-all duration-700', pct > 85 ? 'bg-clay' : 'bg-copper')} style={{ width: `${pct}%` }} />}
      </div>
    </div>
  );
}

/** Diverging bars: each tested feature's paired gain with its 95% interval, on one shared axis. */
function GainBars({ rounds }: { rounds: Round[] }) {
  const tested = rounds.filter((r) => r.gain);
  if (tested.length === 0) return null;
  const ext = Math.max(...tested.flatMap((r) => r.gain!.ci95.map(Math.abs)), 1e-9);
  const pos = (v: number) => 50 + (v / ext) * 48;
  return (
    <div data-testid="gain-bars" className="space-y-1">
      <div className="font-mono text-[10px] uppercase tracking-[0.1em] text-mute">Gain of each tested feature, with its 95% interval</div>
      {tested.map((r) => {
        const g = r.gain!;
        const [a, b] = [pos(Math.min(0, g.mean)), pos(Math.max(0, g.mean))];
        return (
          <div key={r.n} className="grid grid-cols-[minmax(0,7rem)_1fr_4.5rem] sm:grid-cols-[minmax(0,9rem)_1fr_4.5rem] items-center gap-2 font-mono text-[11px]">
            <span className="truncate text-bone-dim" title={r.name ?? ''}>
              {r.name}
            </span>
            <svg viewBox="0 0 100 10" preserveAspectRatio="none" className="h-3 w-full" aria-hidden>
              <line x1="50" x2="50" y1="0" y2="10" stroke="#45485e" strokeWidth="0.5" vectorEffect="non-scaling-stroke" />
              <rect x={a} y="2" width={Math.max(b - a, 0.6)} height="6" fill={r.accepted ? '#72dfc1' : '#ff978e'} />
              <line x1={pos(g.ci95[0])} x2={pos(g.ci95[1])} y1="5" y2="5" stroke="#f6f6fc" strokeWidth="1" vectorEffect="non-scaling-stroke" />
            </svg>
            <span className={cn('text-right tabular-nums', r.accepted ? 'text-sage' : 'text-mute')}>
              {g.mean >= 0 ? '+' : '−'}
              {Math.abs(g.mean).toFixed(4)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

/**
 * The run at a glance, live while it goes: the pipeline, one square per feature round, the model-cost and time meters,
 * the gain of each tested feature, and the latest event in words. Everything here is read from the run state and its
 * events that the page already fetches: no extra request, no model call, nothing computed that the API did not give.
 */
export function RunMonitor({
  run,
  narration,
  trainingReady,
  trainingFailed,
}: {
  run: RunState;
  narration: NarrationItem[];
  trainingReady: boolean;
  trainingFailed: boolean;
}) {
  const live = run.status === 'queued' || run.status === 'running';
  const ended = !live && run.status !== 'created';
  const failed = run.status === 'failed' || run.status === 'cancelled';
  const rounds = roundsOf(narration);
  const hasBaseline = narration.some((n) => n.type === 'baseline');
  const kept = rounds.filter((r) => r.accepted).length;
  const limits = run.budget as Record<string, number | null>;
  const used = (Object.keys(run.budget_used).length ? run.budget_used : (narration.filter((n) => n.type === 'feature_decision').at(-1)?.payload as { budget_used?: Record<string, number> } | undefined)?.budget_used ?? {}) as Record<string, number>;
  const last = narration.at(-1);

  const stages: { key: string; label: string; note: string; state: Stage }[] = [
    { key: 'data', label: 'Data snapshot', note: run.data_version_id ? run.data_version_id.slice(0, 8) : 'none', state: run.data_version_id ? 'done' : 'waiting' },
    { key: 'table', label: 'Training table', note: trainingFailed ? 'failed' : trainingReady ? 'time-split' : 'building', state: trainingFailed ? 'failed' : trainingReady ? 'done' : 'active' },
    { key: 'base', label: 'Baseline', note: hasBaseline ? 'trained' : 'pending', state: hasBaseline ? 'done' : live ? 'active' : failed ? 'failed' : 'waiting' },
    {
      key: 'rounds',
      label: 'Feature rounds',
      note: `${rounds.length}${limits.max_proposals ? ` of ${limits.max_proposals}` : ''} tried · ${kept} kept`,
      state: !hasBaseline ? 'waiting' : live ? 'active' : failed ? 'failed' : 'done',
    },
    { key: 'test', label: 'Test score', note: run.test_metrics ? 'scored once' : ended ? 'not scored' : 'held back', state: run.test_metrics ? 'done' : ended ? 'failed' : 'waiting' },
  ];
  const COLOR: Record<Stage, string> = { done: '#72dfc1', active: '#b4a4ff', waiting: '#45485e', failed: '#ff978e' };

  return (
    <section data-testid="run-monitor" aria-label="Run monitor" className="space-y-5 border border-line bg-panel p-4">
      <ol className="grid grid-cols-2 gap-3 md:grid-cols-5">
        {stages.map((s) => (
          <li key={s.key} data-stage={s.key} data-state={s.state} className={cn('border-t-2 pt-2', s.state === 'waiting' && 'opacity-60')} style={{ borderColor: COLOR[s.state] }}>
            <div className="flex items-center gap-1.5 text-[12px] font-semibold text-bone">
              <Led color={COLOR[s.state]} pulse={s.state === 'active'} />
              {s.label}
            </div>
            <div className="mt-0.5 font-mono text-[10.5px] text-mute">{s.note}</div>
          </li>
        ))}
      </ol>

      {rounds.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5" data-testid="round-strip" aria-label="Feature rounds">
          {rounds.map((r) => (
            <span
              key={r.n}
              title={`Round ${r.n}: ${r.name ?? 'no usable answer'}${r.accepted ? ' (kept)' : r.vetoed ? ' (vetoed)' : r.rejected ? ` (rejected at ${r.rejected})` : ' (no gain)'}`}
              className={cn('grid h-6 w-6 place-items-center font-mono text-[10px] text-ink', r.accepted ? 'bg-sage' : r.vetoed ? 'bg-copper' : 'bg-clay')}
            >
              {r.n}
            </span>
          ))}
          {live && hasBaseline && <span className="grid h-6 w-6 animate-pulse place-items-center border border-copper font-mono text-[10px] text-copper">…</span>}
          <span className="ml-2 font-mono text-[10px] uppercase tracking-[0.1em] text-mute">green kept · red rejected · violet vetoed</span>
        </div>
      )}

      <div className="flex flex-wrap gap-6">
        <Meter label="Model cost" used={used.cost_usd ?? 0} limit={limits.max_cost_usd ?? null} text={`$${(used.cost_usd ?? 0).toFixed(4)}${limits.max_cost_usd ? ` / $${Number(limits.max_cost_usd).toFixed(2)}` : ''}`} />
        <Meter label="Time" used={used.seconds ?? 0} limit={limits.max_seconds ?? null} text={`${fmt(used.seconds ?? 0)}${limits.max_seconds ? ` / ${fmt(limits.max_seconds)}` : ''}`} />
      </div>

      <GainBars rounds={rounds} />

      {last && (
        <p data-testid="run-now" className="flex items-start gap-2 border-t border-line pt-3 text-[12.5px] text-bone-dim" aria-live="polite">
          <Led color={live ? '#b4a4ff' : '#a8acbf'} pulse={live} className="mt-1.5" />
          <span>{last.text}</span>
        </p>
      )}
    </section>
  );
}
