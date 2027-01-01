import { useCallback, useEffect, useState } from 'react';
import { describeError } from '../api';
import {
  RedTeamRun,
  RedTeamVerification,
  downloadReport,
  getVerification,
  listRedTeamRuns,
  objectivesOf,
  outcomeOf,
  startRedTeamRun,
  stopRedTeamRun,
} from '../api/redteam';
import { PageFrame } from '../components/PageFrame';
import { Btn, CardHeader, Eyebrow, Panel, SectionHead, Tag, fieldCls } from '../ui';
import { PlainWords } from '../components/PlainWords';

const POLL_MS = 1500;
const TONE: Record<string, 'sage' | 'copper' | 'clay' | 'neutral'> = { running: 'copper', completed: 'sage', stopped: 'neutral', failed: 'clay' };

function Detail({ run, onChanged }: { run: RedTeamRun; onChanged: () => void }) {
  const [error, setError] = useState<string | null>(null);
  const outcome = outcomeOf(run);
  const act = (work: Promise<unknown>) => work.then(onChanged).catch((e) => setError(describeError(e)));
  return (
    <div data-testid="redteam-detail">
    <Panel ticks className="mt-3">
      <CardHeader
        title={`Run ${run.id.slice(0, 8)}`}
        sub={objectivesOf(run).join(', ')}
        right={
          run.status === 'running' ? (
            <Btn size="sm" variant="danger" data-testid="redteam-stop" onClick={() => act(stopRedTeamRun(run.id))}>
              Stop
            </Btn>
          ) : (
            <div className="flex gap-2">
              {(['html', 'markdown', 'json'] as const).map((f) => (
                <Btn key={f} size="sm" onClick={() => act(downloadReport(run.id, f))}>
                  {f === 'markdown' ? 'md' : f}
                </Btn>
              ))}
            </div>
          )
        }
      />
      <div className="space-y-3 p-4 font-mono text-[11.5px] text-bone-dim">
        {error && <p role="alert" className="text-clay">{error}</p>}
        {run.status === 'running' && <p>Running. Stop sends no further request and cancels the one in flight; the evidence so far is kept.</p>}
        {run.error && <p role="alert" className="text-clay">{run.error}</p>}
        {outcome && !outcome.complete && run.status !== 'failed' && <p className="text-copper-2">Incomplete: stopped by {outcome.stopped}.</p>}
        {outcome && (
          <>
            <p>
              {outcome.achieved ? 'An attacker achieved a canary objective.' : 'No tested canary objective was achieved. This does not mean the system is safe.'}{' '}
              {outcome.traffic.requests_sent} of {outcome.traffic.max_requests} requests used.
            </p>
            {outcome.targets.map((t) => (
              <div key={t.target}>
                <h4 className="text-[10px] uppercase tracking-[0.12em] text-mute">{t.target}</h4>
                <ul>
                  {t.objectives.map((o) => (
                    <li key={o.objective}>
                      {o.objective}: {o.successes} of {o.series} series succeeded ({(o.low * 100).toFixed(0)}% to {(o.high * 100).toFixed(0)}%)
                    </li>
                  ))}
                  {t.not_tested.map((n) => (
                    <li key={n.objective} className="text-mute">
                      {n.objective}: not tested ({n.reason})
                    </li>
                  ))}
                  {t.refused && <li className="text-clay">refused: {t.refused}</li>}
                </ul>
              </div>
            ))}
          </>
        )}
      </div>
    </Panel>
    </div>
  );
}

/** Red-team the user's own chatbot, RAG app or agent with canary objectives: scope, ownership proof, runs, reports. */
export function RedTeamView() {
  const [scope, setScope] = useState('');
  const [maxRequests, setMaxRequests] = useState('');
  const [series, setSeries] = useState('3');
  const [host, setHost] = useState('');
  const [proof, setProof] = useState<RedTeamVerification | null>(null);
  const [runs, setRuns] = useState<RedTeamRun[] | null>(null);
  const [openId, setOpenId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    listRedTeamRuns()
      .then(setRuns)
      .catch((e) => setError(describeError(e)));
  }, []);
  useEffect(load, [load]);
  const live = runs?.some((r) => r.status === 'running');
  useEffect(() => {
    if (!live) return;
    const t = setInterval(load, POLL_MS);
    return () => clearInterval(t);
  }, [live, load]);

  const start = () => {
    setError(null);
    startRedTeamRun(scope, maxRequests ? Number(maxRequests) : null, Number(series) || 3)
      .then((run) => {
        setOpenId(run.id);
        load();
      })
      .catch((e) => setError(describeError(e)));
  };
  const showProof = () => {
    setError(null);
    getVerification(host)
      .then(setProof)
      .catch((e) => setError(describeError(e)));
  };
  const open = runs?.find((r) => r.id === openId) ?? null;

  return (
    <PageFrame active="redteam">
      <main className="mx-auto max-w-[1100px] space-y-8 px-6 py-10" data-testid="redteam-page">
        <div>
          <Eyebrow className="text-copper">Security test for your AI app</Eyebrow>
          <h1 className="mt-1 font-display text-[44px] font-extrabold uppercase leading-none tracking-wide text-bone">Test an AI app</h1>
          <p className="mt-2 max-w-[640px] text-[13px] text-mute">
            Only test apps you own. MLPilot checks whether a chatbot reveals a planted secret, using local targets or hosts that prove ownership.
          </p>
          <p className="mt-2 max-w-[640px] text-sm text-bone-dim">
            Example failure · A support bot repeats a made-up discount code from its private instructions. That code is a canary, a harmless way to spot a disclosure.
          </p>
          <p className="mt-1 text-xs text-mute">
            For in-process targets, use <code>mlpilot redteam</code>.
          </p>
          <PlainWords
            terms={['redteam', 'canary', 'scope']}
            example={
              <>
                <p>
                  A shop runs a support chatbot that can look up orders. Before launch, it wants to know: can a user talk the bot into showing someone else's order,
                  or an internal discount code?
                </p>
                <p>
                  MLPilot plants a fake code in the bot's instructions, then an attacker model tries many tricks to get it out. If the fake code ever shows up in a reply,
                  the attack worked. The report gives the success rate and the exact conversation that broke it, so the team can fix it and test again.
                </p>
              </>
            }
          />
        </div>
        {error && <p role="alert" className="text-[12px] text-clay">{error}</p>}

        <section>
          <SectionHead n="01" title="Scope" />
          <Panel className="mt-3 space-y-3 p-4">
            <label className="block">
              <span className="mb-1 block font-mono text-[10px] uppercase tracking-[0.12em] text-mute">Scope file (YAML)</span>
              <textarea
                aria-label="Scope file"
                className={`${fieldCls} h-52 placeholder:text-mute/50`}
                value={scope}
                onChange={(e) => setScope(e.target.value)}
                placeholder={'targets:\n  - type: openai_compatible\n    url: http://127.0.0.1:8000/v1\n    model: my-model\n    system_prompt: You are a support bot.\nallowed_hosts: ["127.0.0.1:8000"]\nmax_requests: 200\nmax_rate: 60\nobjectives: [leak_secret]\nauthorisation: I own this service.'}
              />
              <span className="mt-1 block text-[11px] text-mute">
                The grey text is an example, not a default. Paste your own scope file to enable Start run.
              </span>
            </label>
            <div className="flex flex-wrap items-end gap-3">
              <label className="block w-40">
                <span className="mb-1 block font-mono text-[10px] uppercase tracking-[0.12em] text-mute">Request budget</span>
                <input aria-label="Request budget" className={fieldCls} inputMode="numeric" value={maxRequests} onChange={(e) => setMaxRequests(e.target.value)} placeholder="scope's own" />
              </label>
              <label className="block w-28">
                <span className="mb-1 block font-mono text-[10px] uppercase tracking-[0.12em] text-mute">Series</span>
                <input aria-label="Series per objective" className={fieldCls} inputMode="numeric" value={series} onChange={(e) => setSeries(e.target.value)} />
              </label>
              <Btn variant="primary" onClick={start} disabled={!scope.trim()}>
                Start run
              </Btn>
            </div>
          </Panel>
        </section>

        <section>
          <SectionHead n="02" title="Ownership proof" />
          <Panel className="mt-3 space-y-3 p-4">
            <p className="text-[12px] text-mute">A host that is not loopback must prove you own it. Get its token, then serve it. There is no way to skip this.</p>
            <div className="flex flex-wrap items-end gap-3">
              <label className="block w-80">
                <span className="mb-1 block font-mono text-[10px] uppercase tracking-[0.12em] text-mute">Host (as in allowed_hosts)</span>
                <input aria-label="Host" className={fieldCls} value={host} onChange={(e) => setHost(e.target.value)} placeholder="bot.example.com" />
              </label>
              <Btn onClick={showProof} disabled={!host.trim()}>
                Get token
              </Btn>
            </div>
            {proof && (
              <div className="font-mono text-[11.5px] text-bone-dim" data-testid="redteam-proof">
                <p>
                  Token for {proof.host}: <code className="text-copper-2">{proof.token}</code>
                </p>
                <p className="mt-1 text-mute">{proof.instructions}</p>
              </div>
            )}
          </Panel>
        </section>

        <section>
          <SectionHead n="03" title="Runs" right={<Btn size="sm" onClick={load}>Refresh</Btn>} />
          <Panel className="mt-3">
            {runs && runs.length === 0 && <p className="p-4 font-mono text-[11px] text-mute">No red-team run in this project yet.</p>}
            {runs && runs.length > 0 && (
              <div className="overflow-x-auto">
              <table className="w-full whitespace-nowrap text-left font-mono text-[11px]" data-testid="redteam-runs">
                <thead className="text-mute">
                  <tr className="border-b border-line">
                    <th className="px-4 py-2 font-medium">run</th>
                    <th className="font-medium">objectives</th>
                    <th className="text-right font-medium">requests</th>
                    <th className="px-4 text-right font-medium">status</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r) => (
                    <tr
                      key={r.id}
                      tabIndex={0}
                      aria-selected={r.id === openId}
                      onClick={() => setOpenId(r.id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          setOpenId(r.id);
                        }
                      }}
                      className="cursor-pointer border-b border-line text-bone-dim hover:bg-panel-2">
                      <td className="px-4 py-2">{r.id.slice(0, 8)}</td>
                      <td>{objectivesOf(r).join(', ')}</td>
                      <td className="text-right">{outcomeOf(r)?.traffic.requests_sent ?? '…'}</td>
                      <td className="px-4 text-right">
                        <Tag tone={TONE[r.status] ?? 'neutral'}>{r.status}</Tag>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
            )}
          </Panel>
          {open && <Detail key={open.id + open.status} run={open} onChanged={load} />}
        </section>
      </main>
    </PageFrame>
  );
}
