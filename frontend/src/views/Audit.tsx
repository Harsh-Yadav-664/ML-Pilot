import { useCallback, useEffect, useRef, useState } from 'react';
import { describeError } from '../api';
import { listConnections, type ConnectionRead } from '../api/connections';
import { SEVERITIES, downloadReport, getAudit, listAudits, startAudit, type AuditForm, type AuditRead, type AuditSummary, type ReportFinding } from '../api/audits';
import { PageFrame } from '../components/PageFrame';
import { Btn, CardHeader, Eyebrow, Panel, Tag, fieldCls } from '../ui';
import { DecisionBrief } from './DecisionBrief';
import { Investigation, PendingAudit } from './Investigation';
import { BankExample } from './BankExample';
import { Evidence, demoAudit } from './Evidence';

const VERDICT_TONE = { trustworthy: 'sage', 'issues found': 'copper', 'do not ship': 'clay', inconclusive: 'neutral' } as const;
const SEVERITY_TONE = { critical: 'clay', high: 'clay', medium: 'copper', low: 'neutral', info: 'neutral' } as const;

type RowsFrom = 'file' | 'database';
type Bring = 'predictions' | 'model' | 'endpoint';

function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: string }) {
  return (
    <label className="block space-y-1">
      <Eyebrow>{label}</Eyebrow>
      {children}
      {hint && <span className="block text-[10.5px] text-mute">{hint}</span>}
    </label>
  );
}

function FileInput({ label, accept, onFile, hint }: { label: string; accept: string; onFile: (f: File | undefined) => void; hint?: string }) {
  return (
    <Field label={label} hint={hint}>
      <input type="file" aria-label={label} accept={accept} className={fieldCls} onChange={(e) => onFile(e.target.files?.[0])} />
    </Field>
  );
}

function Form({ busy, onRun }: { busy: boolean; onRun: (f: AuditForm) => void }) {
  const [rowsFrom, setRowsFrom] = useState<RowsFrom>('file');
  const [bring, setBring] = useState<Bring>('predictions');
  const [connectionError, setConnectionError] = useState('');
  const [connections, setConnections] = useState<ConnectionRead[]>([]);
  const [f, setF] = useState<AuditForm>({ target: '' });
  const set = (patch: Partial<AuditForm>) => setF((cur) => ({ ...cur, ...patch }));
  useEffect(() => {
    listConnections()
      .then(setConnections)
      .catch(err => setConnectionError(describeError(err)));
  }, []);

  const rowsOk = rowsFrom === 'file' ? !!f.data : !!f.connectionId && !!f.query?.trim();
  const bringOk = bring === 'predictions' ? !!f.predictions?.trim() : bring === 'model' ? !!f.model && !!f.featureColumns?.trim() : !!f.endpoint?.trim() && !!f.featureColumns?.trim();
  const [timing, setTiming] = useState(false);
  const [rules, setRules] = useState<Record<string, string>>({});
  const inputs = (f.featureColumns ?? '').split(',').map(c => c.trim()).filter(Boolean);
  const entries = [...new Set(inputs)];
  const ruleFor = (name: string) => Object.prototype.hasOwnProperty.call(rules, name) ? rules[name] : '';
  const arrivals = entries.filter(c => ruleFor(c).startsWith('@'));
  const timingOk = entries.length > 0 && entries.length === inputs.length
    && entries.some(c => ruleFor(c)) && !entries.some(c => c.includes('='))
    && (!arrivals.length || (!!f.timeColumn?.trim() && arrivals.every(c => /^@[^,]+$/.test(ruleFor(c).trim()))));
  const canTrace = rowsFrom === 'file' && bring === 'predictions';
  const traceBudget = canTrace ? f.traceBudget ?? 0 : 0;
  const traceReady = !traceBudget || (!!f.claim?.trim() && !f.predictions?.includes(',') &&
    [f.data,f.train].every(file => !file || (/\.csv$/i.test(file.name) && file.size<=8000000)));
  const missing = [
    !rowsOk && (rowsFrom === 'file' ? 'data file' : 'connection and query'),
    !f.target.trim() && 'label column',
    !bringOk && (bring === 'predictions' ? 'prediction column' : bring === 'model' ? 'model file and input columns' : 'endpoint and input columns'),
    timing && !timingOk && 'distinct inputs with at least one timing rule and any required timestamps',
    !traceReady && 'investigation requirements above',
  ].filter(Boolean);
  const ready = missing.length === 0;
  const setRule = (name: string, value: string) => setRules(prev => ({ ...prev, [name]: value }));

  const submit = () =>
    onRun({
      traceBudget,
      target: f.target.trim(),
      data: rowsFrom === 'file' ? f.data : undefined,
      connectionId: rowsFrom === 'database' ? f.connectionId : undefined,
      query: rowsFrom === 'database' ? f.query : undefined,
      predictions: bring === 'predictions' ? f.predictions : undefined,
      model: bring === 'model' ? f.model : undefined,
      endpoint: bring === 'endpoint' ? f.endpoint : undefined,
      featureColumns: bring === 'predictions' && !timing ? undefined : f.featureColumns,
      availability: timing ? entries.filter(c => ruleFor(c)).map(c => c + '=' + ruleFor(c).trim()).join(',') : undefined,
      train: f.train,
      timeColumn: f.timeColumn,
      idColumn: f.idColumn,
      claim: f.claim,
    });

  return (
    <Panel className="mt-3">
      <form
        className="grid gap-4 p-4 md:grid-cols-2"
        onSubmit={(e) => {
          e.preventDefault();
          if (ready) submit();
        }}
      >
        <div className="space-y-3">
          <h3 className="text-lg font-semibold">Data and predictions</h3>
          <Field label="Rows come from">
            <select aria-label="Rows come from" className={fieldCls} value={rowsFrom} onChange={(e) => setRowsFrom(e.target.value as RowsFrom)}>
              <option value="file">A file (CSV, TSV or Parquet)</option>
              <option value="database">A saved database connection (one read-only SELECT)</option>
            </select>
          </Field>
          {rowsFrom === 'file' ? (
            <FileInput label="Data file" accept=".csv,.tsv,.parquet" onFile={(data) => set({ data })} hint="Use CSV, TSV or Parquet with one row per prediction." />
          ) : connectionError ? (
            <p role="alert" className="text-clay">Couldn’t load connections. {connectionError}</p>
          ) : connections.length === 0 ? (
            <p role="status" className="text-[11px] text-mute">No saved connection in this project.  <a href="#/connect" className="underline text-copper">Connect a database</a></p>
          ) : (
            <>
              <Field label="Connection">
                <select aria-label="Connection" className={fieldCls} value={f.connectionId ?? ''} onChange={(e) => set({ connectionId: e.target.value || undefined })}>
                  <option value="">Choose…</option>
                  {connections.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Query">
                <textarea aria-label="Query" rows={3} className={fieldCls} placeholder="SELECT * FROM scored_orders" value={f.query ?? ''} onChange={(e) => set({ query: e.target.value })} />
              </Field>
            </>
          )}
          <Field label="Label column" hint="The column with the actual outcome. For example, 1 if the customer left and 0 if they stayed.">
            <input aria-label="Label column" className={fieldCls} placeholder="churned" value={f.target} onChange={(e) => set({ target: e.target.value })} />
          </Field>
          <Field label="What the audit looks at">
            <select aria-label="What the audit looks at" className={fieldCls} value={bring} onChange={(e) => setBring(e.target.value as Bring)}>
              <option value="predictions">Prediction column(s) in the data</option>
              <option value="model">A model file (.onnx or .skops)</option>
              <option value="endpoint">A model behind an HTTP endpoint</option>
            </select>
          </Field>
          {bring === 'predictions' && (
            <Field label="Prediction column(s)" hint="Enter the column name for the predicted value or a comma-separated list of class probabilities.">
              <input aria-label="Prediction column(s)" className={fieldCls} placeholder="score" value={f.predictions ?? ''} onChange={(e) => set({ predictions: e.target.value })} />
            </Field>
          )}
          {bring === 'model' && <FileInput label="Model file" accept=".onnx,.skops" onFile={(model) => set({ model })} hint="Pickle and joblib files are refused: they run code when loaded. Save with skops or export to ONNX." />}
          {bring === 'endpoint' && (
            <Field label="Endpoint URL" hint="Takes POST {rows: [...]} and returns the predictions.">
              <input aria-label="Endpoint URL" className={fieldCls} placeholder="https://models.example.com/predict" value={f.endpoint ?? ''} onChange={(e) => set({ endpoint: e.target.value })} />
            </Field>
          )}
          <div className="space-y-3 rounded-lg border border-line p-3 text-sm">
            <label className="flex items-center gap-2 font-medium">
              <input type="checkbox" checked={timing} onChange={e => setTiming(e.target.checked)} />
              Check when inputs became available
            </label>
            {timing && <p className="text-xs text-mute">Could the model know each input at decision time? For example, the length of a call is only known after it ends.</p>}
          {(bring !== 'predictions' || timing) && (
            <Field label="Model input columns" hint="List only the features the model used, separated by commas.">
              <input aria-label="Model input columns" className={fieldCls} placeholder="age, plan, tenure" value={f.featureColumns ?? ''} onChange={(e) => set({ featureColumns: e.target.value })} />
            </Field>
          )}
            {timing && entries.map(name => {
              const rule = ruleFor(name);
              const measured = rule.startsWith('@');
              return <div key={name} className="space-y-1 border-t border-line pt-2">
                <label className="grid gap-1 sm:grid-cols-2 sm:items-center">
                  <span className="break-all font-mono text-xs">{name}</span>
                  <select aria-label={'Timing for ' + name} className={fieldCls} value={measured ? '@' : rule}
                    onChange={e => setRule(name, e.target.value)}>
                    <option value="">Unknown</option>
                    <option value="before">Known by decision</option>
                    <option value="after">Only known later</option>
                    <option value="@">Compare timestamps</option>
                  </select>
                </label>
                {measured && <input aria-label={'Arrival column for ' + name} className={fieldCls}
                  placeholder="Arrival time column" value={rule.slice(1)} onChange={e => setRule(name, '@' + e.target.value.trimStart())} />}
              </div>;
            })}
            {timing && <p className="text-xs text-mute">{arrivals.length > 0
              ? 'Enter the arrival column for each timestamp check and the prediction time in Time column. Use ISO dates with time zones.'
              : 'Select timing for at least one input. Unknown inputs stay unverified.'}</p>}
            {timing && (inputs.length !== entries.length || entries.some(c => c.includes('='))) &&
              <p role="alert">Use distinct column names without equals signs.</p>}
          </div>
        </div>
        <div className="space-y-3">
          <h3 className="text-lg font-semibold">Extra checks <span className="text-sm font-normal text-mute">Optional</span></h3>
          <p className="rounded-lg bg-panel-2 p-3 text-sm text-bone-dim">{bring === 'predictions' ? 'Enter the reported score below to check it against your predictions.' : 'Only compatible retrainable models can be evaluated on a new split.'} Add dates to check timing or training rows to look for overlap.</p>

          <FileInput label="Training data file" accept=".csv,.tsv,.parquet" onFile={(train) => set({ train })} hint="Use the rows the model learned from." />
          <Field label="Time column" hint="The date or time of each prediction.">
            <input aria-label="Time column" className={fieldCls} value={f.timeColumn ?? ''} onChange={(e) => set({ timeColumn: e.target.value })} />
          </Field>
          <Field label="ID column" hint="The person, account or device of each row. Finds the same one in training and test rows.">
            <input aria-label="ID column" className={fieldCls} value={f.idColumn ?? ''} onChange={(e) => set({ idColumn: e.target.value })} />
          </Field>
          <Field label="Claimed metric" hint="Use the metric name and value, for example auc=0.91.">
            <input aria-label="Claimed metric" className={fieldCls} placeholder="auc=0.91" value={f.claim ?? ''} onChange={(e) => set({ claim: e.target.value })} />
          </Field>
          {canTrace && <div className="space-y-2 rounded-lg border border-line p-3">
            <label className="block text-sm">Investigation budget
              <select className={fieldCls+' mt-2'} value={traceBudget} onChange={e=>set({traceBudget:Number(e.target.value)})}>
                <option value="0">Off · full audit only</option>
                {[1,2,4,8].map(n=><option key={n} value={n}>Up to {n} verified {n===1?'step':'steps'}</option>)}
              </select>
            </label>
            <p className="text-xs text-mute">Add a local investigation that chooses the next check from earlier results. Each step runs twice and can add time.</p>
            {!!traceBudget && <p className="text-xs text-bone-dim">Requires one prediction column, a claimed metric and CSV files up to 8 MB, 50,000 rows and 64 columns each.</p>}
          </div>}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line pt-4 md:col-span-2">
          <p id="requirements" role="status" data-testid="audit-required" className="text-sm text-bone-dim">
            {ready ? 'Ready to run the audit.' : 'Still needed — ' + missing.join(', ')}
          </p>
          <Btn type="submit" aria-describedby="requirements" variant="primary" disabled={!ready || busy}>
            {busy ? 'Running…' : 'Run audit'}
          </Btn>
        </div>
      </form>
    </Panel>
  );
}

/** What each check means in one plain line, by check id prefix. */
const GLOSS: [string, string][] = [
  ['leakage.', 'Leakage can occur when a feature contains information unavailable at prediction time. Verify when it was recorded.'],
  ['slices.', 'Failing group: the model may be fine on average but wrong for one group of people.'],
  ['robustness.', 'A small change to an input can change the decision. Test the kinds of mistakes people make when entering data.'],
  ['challenger.', 'A simpler model may perform as well. Check whether the added operating cost buys a useful gain.'],
  ['evaluation.', 'Evaluation: how the score was measured may make it look better than it is.'],
];
const gloss = (id: string) => GLOSS.find(([p]) => id.startsWith(p))?.[1];

function Finding({ f }: { f: ReportFinding }) {
  return (
    <li data-testid={`finding-${f.severity}`} className="space-y-2 border-t border-line p-4 first:border-t-0 [overflow-wrap:anywhere]">
      <div className="flex flex-wrap items-center gap-2">
        <Tag tone={SEVERITY_TONE[f.severity]}>{f.severity}</Tag>
        <span className="text-[14px] text-bone">{f.title}</span>
      </div>
      <p className="text-[12.5px] text-bone-dim">{f.explanation}</p>
      <p className="border-l-2 border-copper/60 pl-3 text-[12.5px] text-bone">
        <span className="text-copper">Why this matters: </span>
        {f.impact ?? 'No impact was recorded for this finding.'}
      </p>
      {f.suggested_fix && <p className="text-[12px] text-mute">What to do: {f.suggested_fix}</p>}
      {gloss(f.check_id) && <p className="text-[11px] text-mute">{gloss(f.check_id)}</p>}
      <details>
        <summary className="cursor-pointer font-mono text-[10.5px] uppercase tracking-[0.1em] text-copper-2">Show proof</summary>
        <p className="mt-1 font-mono text-[10.5px] text-mute">
          {f.check_id}
          {f.column ? ` · column ${f.column}` : ''}
        </p>
        <pre className="mt-1 max-h-72 overflow-auto whitespace-pre-wrap border border-line bg-ink p-3 font-mono text-[11px] text-bone">{f.repro}</pre>
        <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap font-mono text-[10.5px] text-mute">{JSON.stringify(f.evidence, null, 2)}</pre>
      </details>
    </li>
  );
}

const VERDICT_LINE = {
  trustworthy: { big: 'No blocking findings', sub: 'No check found a problem. That is not a guarantee: see what could not be checked below.' },
  'issues found': { big: 'Issues found', sub: 'Fix these before relying on the model.' },
  'do not ship': { big: 'Do not ship', sub: 'Review the critical evidence before making a release decision.' },
  inconclusive: { big: 'Cannot tell', sub: 'The checks that could run were not enough to say. Either no check could use the predictions, or the score you quoted could not be recomputed. The reasons are under “Not available”.' },
} as const;

function Result({ audit, past }: { audit: AuditRead; past: AuditSummary[] }) {
  const [error, setError] = useState<string | null>(null);
  const report = audit.report;
  if (audit.status === 'queued' || audit.status === 'running')
    return <PendingAudit key={audit.id} audit={audit}/>;
  if (audit.status === 'failed' || !report)
    return (
      <Panel className="mt-3">
        <p role="alert" className="p-4 text-[12px] text-clay" data-testid="audit-failed">
          The audit could not run: {audit.error ?? 'no reason was recorded'}
          <span className="mt-1 block text-mute">Nothing was changed. Correct the input, for example rows with a missing label or prediction, and run it again.</span>
        </p>
      </Panel>
    );

  const found = report.findings;
  const counts = report.severity_counts;
  const priority = SEVERITIES.map(level => found.find(f => f.severity === level)).find(Boolean);
  return (
    <div className="mt-3 space-y-3" data-testid="audit-result">
      <Panel className="verdict-panel">
        <CardHeader
          title={audit.input.data === "synthetic-demo.csv" ? "Synthetic demo result" : "Audit result"}
          sub={`${report.run.rows} rows · label ${report.run.target}`}
          right={
            <Btn size="sm" onClick={() => downloadReport(audit.id).catch((e) => setError(describeError(e)))}>
              Download report (HTML)
            </Btn>
          }
        />
        <div className="space-y-2 p-4">
          <div className="flex flex-wrap items-center gap-2">
            <span data-testid="audit-verdict" className="font-display text-[34px] font-extrabold uppercase leading-none tracking-wide">
              <Tag tone={VERDICT_TONE[report.verdict]}>{VERDICT_LINE[report.verdict].big}</Tag>
            </span>
            {SEVERITIES.filter((s) => (counts[s] ?? 0) > 0).map((s) => (
              <Tag key={s} tone={SEVERITY_TONE[s]}>
                {counts[s]} {s}
              </Tag>
            ))}
          </div>
          <p className="text-sm text-bone-dim">{priority?.check_id === 'leakage.availability'
            ? 'The model used information that arrived after the decision. Remove late inputs, retrain and check the score again.'
            : VERDICT_LINE[report.verdict].sub}</p>
          {!priority && report.verdict === 'inconclusive' && <a className="block text-sm text-copper underline underline-offset-4" href="#not-available"
            onClick={e => { e.preventDefault(); document.getElementById('not-available')?.focus(); }}>
            See what could not be checked →
          </a>}
          {priority && <a className="block text-sm text-copper underline underline-offset-4" href="#findings"
            onClick={e => { e.preventDefault(); document.getElementById('findings')?.focus(); }}>
            {priority.title} · See evidence →
          </a>}
          {error && <p role="alert" className="text-[12px] text-clay">{error}</p>}
        </div>
      </Panel>

      <Evidence key={audit.id} audit={audit} past={past}/>
      <DecisionBrief key={"brief-" + audit.id} report={report} demo={audit.input.data === "synthetic-demo.csv"}/>
      <Investigation audit={audit}/>
      <Panel>
        <div id="findings" tabIndex={-1}><CardHeader title="Findings" sub={`${found.length} found`} /></div>
        {found.length > 0 && <p className="px-4 pt-3 text-[12px] text-mute">Each finding comes with proof you can rerun.</p>}
        {found.length === 0 && <p className="p-4 font-mono text-[11px] text-mute">No check proved a problem.</p>}
        {SEVERITIES.map((s) => {
          const group = found.filter((f) => f.severity === s);
          return group.length === 0 ? null : (
            <section key={s} aria-label={`${s} findings`}>
              <ul>{group.map((f) => <Finding key={f.id} f={f} />)}</ul>
            </section>
          );
        })}
      </Panel>

      {(audit.fixes ?? []).length > 0 && (
        <Panel>
          <CardHeader title="Suggested fixes" sub="Nothing here has changed your data or your model" />
          <ul data-testid="suggested-fixes" className="divide-y divide-line [overflow-wrap:anywhere]">
            {audit.fixes!.map((f) => (
              <li key={f.code} className="p-4">
                <p className="text-[13px] text-bone">{f.description}</p>
                <pre className="mt-2 overflow-auto whitespace-pre-wrap border border-line bg-ink p-3 font-mono text-[11px] text-bone">{f.code}</pre>
                {!f.safe && <p className="mt-1 text-[12px] text-mute">Check this one yourself first: the data alone does not prove it is wrong.</p>}
              </li>
            ))}
          </ul>
          <p className="border-t border-line px-4 py-3 text-[12px] text-mute">
            To apply them, retrain and compare both audits in one step, run <code className="font-mono">mlpilot fix --help</code>.
          </p>
        </Panel>
      )}

      <Panel>
        <div id="not-available" tabIndex={-1}><CardHeader title="Not available" sub={`${report.not_checked.length} check(s) could not run on this input`} /></div>
        {report.not_checked.length === 0 && <p className="p-4 font-mono text-[11px] text-mute">Every check ran.</p>}
        <ul className="divide-y divide-line [overflow-wrap:anywhere]">
          {report.not_checked.map((n) => (
            <li key={n.check_id} className="px-4 py-2 text-[12px] text-bone-dim">
              <span className="text-bone">{n.title}</span> <span className="font-mono text-[10.5px] text-mute">{n.check_id}</span>: {n.reason}
            </li>
          ))}
        </ul>
        {report.clear_checks.length > 0 && <p className="border-t border-line px-4 py-2 font-mono text-[10.5px] text-mute">Ran and found nothing: {report.clear_checks.join(', ')}</p>}
      </Panel>
    </div>
  );
}

/** Upload rows and predictions (or a model), run the audit and read the findings. Every number is the backend's. */
export function AuditView() {
  const [audit, setAudit] = useState<AuditRead | null>(null);
  const [past, setPast] = useState<AuditSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const form = useRef<HTMLDetailsElement>(null);
  const result = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const position = () => {
      if (window.location.hash === '#/audit/data' && form.current) {
        form.current.open = true;
        form.current.querySelector('select')?.focus({preventScroll:true});
        form.current.scrollIntoView();
      } else if (window.location.hash === '#/audit') {
        window.scrollTo(0, 0);
      }
    };
    position();
    window.addEventListener('hashchange', position);
    return () => window.removeEventListener('hashchange', position);
  }, []);

  const loadPast = useCallback(() => {
    listAudits()
      .then(setPast)
      .catch((e) => setError(describeError(e)));
  }, []);
  useEffect(loadPast, [loadPast]);

  useEffect(() => {
    if (audit || busy || error) {
      result.current?.focus({preventScroll:true});
      result.current?.scrollIntoView({block:'start'});
    }
  }, [audit?.id, busy, error]);

  // Poll an audit that has not finished.
  const id = audit?.id;
  const open = audit?.status === 'queued' || audit?.status === 'running';
  useEffect(() => {
    if (!id || !open) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const next = await getAudit(id);
        if (!active) return;
        setAudit(next);
        setError(null);
        if (next.status === 'succeeded' || next.status === 'failed') {
          loadPast();
          return;
        }
      } catch (err) {
        if (active) setError(describeError(err));
      }
      if (active) timer = setTimeout(poll, 1200);
    };
    timer = setTimeout(poll, 800);
    return () => { active = false; clearTimeout(timer); };
  }, [id, open, loadPast]);

  const run = (form: AuditForm) => {
    setError(null);
    setBusy(true);
    setAudit(null);
    startAudit(form)
      .then(setAudit)
      .catch((e) => setError(describeError(e)))
      .finally(() => setBusy(false));
  };

  return (
    <PageFrame active="audit">
      <main className="mx-auto max-w-[1200px] px-6 py-10" data-testid="audit-page">
        <div className="flex flex-wrap items-center justify-between gap-5 pb-5">
          <div>
            <div className="eyeline">Model review</div>
            <h1 className="mt-3 text-4xl font-semibold">Check a model</h1>
            <p className="mt-3 max-w-xl text-sm text-mute">Try the public example or use your own data. Compare predictions with real outcomes, inspect the evidence and download a report.</p>
          </div>
          <div>
            <Btn onClick={() => run(demoAudit())} disabled={busy || open}>Try with sample</Btn>
            <p className="mt-2 text-xs text-mute">Synthetic demo · copied labels</p>
          </div>
        </div>
        <BankExample busy={busy || open} run={run}/>
        <div ref={result} tabIndex={-1} className="audit-feedback">
          {busy && <p role="status">Submitting audit…</p>}
          {error && <p role="alert" className="mt-3 text-sm text-clay">{error}</p>}
          {audit && <Result audit={audit} past={past ?? []}/>}
        </div>
        <details ref={form} open={!audit} className="mt-6 scroll-mt-6">
          <summary className="cursor-pointer text-lg font-semibold">{audit ? 'Start another audit' : 'Use your own data'}</summary>
          <Form busy={busy || open} onRun={run} />
        </details>
        <Panel className="mt-6">
          <CardHeader title="Earlier audits" right={<Btn size="sm" onClick={loadPast}>Refresh</Btn>} />
          {past && past.length === 0 && <p className="p-4 font-mono text-[11px] text-mute">No audit has been run in this project yet.</p>}
          <ul className="divide-y divide-line [overflow-wrap:anywhere]">
            {(past ?? []).map((a) => (
              <li key={a.id}>
                <button disabled={busy || open} className="flex w-full flex-wrap items-center gap-3 px-4 py-2 text-left [overflow-wrap:anywhere] font-mono text-[11px] text-bone-dim hover:bg-panel-2" onClick={() => getAudit(a.id).then(setAudit).catch((e) => setError(describeError(e)))}>
                  <span>{new Date(a.created_at).toLocaleString()}</span>
                  <span className="text-bone">{String(a.input.data ?? '')}</span>
                  <Tag tone={a.verdict ? VERDICT_TONE[a.verdict] : a.status === 'failed' ? 'clay' : 'neutral'}>{a.verdict ? VERDICT_LINE[a.verdict].big : a.status}</Tag>
                </button>
              </li>
            ))}
          </ul>
        </Panel>
      </main>
    </PageFrame>
  );
}
