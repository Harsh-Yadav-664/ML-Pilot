import { useCallback, useEffect, useState } from 'react';
import { describeError } from '../api';
import { listConnections, type ConnectionRead } from '../api/connections';
import { SEVERITIES, downloadReport, getAudit, listAudits, startAudit, type AuditForm, type AuditRead, type AuditSummary, type ReportFinding } from '../api/audits';
import { leaveRoute } from '../route';
import { Btn, CardHeader, Eyebrow, Panel, Tag, fieldCls } from '../ui';
import { PlainWords } from '../components/PlainWords';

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
  const [connections, setConnections] = useState<ConnectionRead[]>([]);
  const [f, setF] = useState<AuditForm>({ target: '' });
  const set = (patch: Partial<AuditForm>) => setF((cur) => ({ ...cur, ...patch }));
  useEffect(() => {
    listConnections()
      .then(setConnections)
      .catch(() => setConnections([]));
  }, []);

  const rowsOk = rowsFrom === 'file' ? !!f.data : !!f.connectionId && !!f.query?.trim();
  const bringOk = bring === 'predictions' ? !!f.predictions?.trim() : bring === 'model' ? !!f.model && !!f.featureColumns?.trim() : !!f.endpoint?.trim() && !!f.featureColumns?.trim();
  const ready = !!f.target.trim() && rowsOk && bringOk;

  const submit = () =>
    onRun({
      target: f.target.trim(),
      data: rowsFrom === 'file' ? f.data : undefined,
      connectionId: rowsFrom === 'database' ? f.connectionId : undefined,
      query: rowsFrom === 'database' ? f.query : undefined,
      predictions: bring === 'predictions' ? f.predictions : undefined,
      model: bring === 'model' ? f.model : undefined,
      endpoint: bring === 'endpoint' ? f.endpoint : undefined,
      featureColumns: bring === 'predictions' ? undefined : f.featureColumns,
      train: f.train,
      timeColumn: f.timeColumn,
      claim: f.claim,
    });

  return (
    <Panel className="mt-3">
      <CardHeader title="Audit a model" sub="the rows, and the model's predictions or the model" />
      <form
        className="grid gap-4 p-4 md:grid-cols-2"
        onSubmit={(e) => {
          e.preventDefault();
          if (ready) submit();
        }}
      >
        <div className="space-y-3">
          <Field label="Rows come from">
            <select aria-label="Rows come from" className={fieldCls} value={rowsFrom} onChange={(e) => setRowsFrom(e.target.value as RowsFrom)}>
              <option value="file">A file (CSV, TSV or Parquet)</option>
              <option value="database">A saved database connection (one read-only SELECT)</option>
            </select>
          </Field>
          {rowsFrom === 'file' ? (
            <FileInput label="Data file" accept=".csv,.tsv,.parquet" onFile={(data) => set({ data })} hint="The rows to evaluate on, with the label column." />
          ) : connections.length === 0 ? (
            <p role="status" className="text-[11px] text-mute">No saved connection in this project. Add one on the Connect a database page.</p>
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
          <Field label="Label column">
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
            <Field label="Prediction column(s)" hint="One column, or one probability column per class, comma-separated.">
              <input aria-label="Prediction column(s)" className={fieldCls} placeholder="score" value={f.predictions ?? ''} onChange={(e) => set({ predictions: e.target.value })} />
            </Field>
          )}
          {bring === 'model' && <FileInput label="Model file" accept=".onnx,.skops" onFile={(model) => set({ model })} hint="Pickle and joblib files are refused: they run code when loaded. Save with skops or export to ONNX." />}
          {bring === 'endpoint' && (
            <Field label="Endpoint URL" hint="Takes POST {rows: [...]} and returns the predictions.">
              <input aria-label="Endpoint URL" className={fieldCls} placeholder="https://models.example.com/predict" value={f.endpoint ?? ''} onChange={(e) => set({ endpoint: e.target.value })} />
            </Field>
          )}
          {bring !== 'predictions' && (
            <Field label="Model input columns" hint="Comma-separated.">
              <input aria-label="Model input columns" className={fieldCls} placeholder="age, plan, tenure" value={f.featureColumns ?? ''} onChange={(e) => set({ featureColumns: e.target.value })} />
            </Field>
          )}
        </div>
        <div className="space-y-3">
          <Eyebrow className="text-copper">Optional</Eyebrow>
          <FileInput label="Training data file" accept=".csv,.tsv,.parquet" onFile={(train) => set({ train })} hint="Lets the audit look for rows seen in training and for a split in time." />
          <Field label="Time column">
            <input aria-label="Time column" className={fieldCls} value={f.timeColumn ?? ''} onChange={(e) => set({ timeColumn: e.target.value })} />
          </Field>
          <Field label="Claimed metric" hint="The number the model's owner reports, like auc=0.91. It is checked, not trusted.">
            <input aria-label="Claimed metric" className={fieldCls} placeholder="auc=0.91" value={f.claim ?? ''} onChange={(e) => set({ claim: e.target.value })} />
          </Field>
          <Btn type="submit" variant="primary" disabled={!ready || busy}>
            {busy ? 'Running…' : 'Run audit'}
          </Btn>
        </div>
      </form>
    </Panel>
  );
}

function Finding({ f }: { f: ReportFinding }) {
  return (
    <li data-testid={`finding-${f.severity}`} className="space-y-2 border-t border-line p-4 first:border-t-0">
      <div className="flex flex-wrap items-center gap-2">
        <Tag tone={SEVERITY_TONE[f.severity]}>{f.severity}</Tag>
        <span className="text-[13px] text-bone">{f.title}</span>
        <span className="font-mono text-[10.5px] text-mute">
          {f.check_id}
          {f.column ? ` · ${f.column}` : ''}
        </span>
      </div>
      <p className="text-[12px] text-bone-dim">{f.explanation}</p>
      {f.impact && <p className="text-[12px] text-mute">Why it matters: {f.impact}</p>}
      {f.suggested_fix && <p className="text-[12px] text-mute">Fix: {f.suggested_fix}</p>}
      <details>
        <summary className="cursor-pointer font-mono text-[10.5px] uppercase tracking-[0.1em] text-copper-2">Reproduce it</summary>
        <pre className="mt-1 max-h-72 overflow-auto whitespace-pre-wrap border border-line bg-ink p-3 font-mono text-[11px] text-bone">{f.repro}</pre>
        <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap font-mono text-[10.5px] text-mute">{JSON.stringify(f.evidence, null, 2)}</pre>
      </details>
    </li>
  );
}

function Result({ audit }: { audit: AuditRead }) {
  const [error, setError] = useState<string | null>(null);
  const report = audit.report;
  if (audit.status === 'queued' || audit.status === 'running')
    return (
      <Panel className="mt-3">
        <p role="status" className="p-4 font-mono text-[12px] text-bone-dim">
          {audit.status === 'queued' ? 'Waiting to start…' : 'Running the checks…'}
        </p>
      </Panel>
    );
  if (audit.status === 'failed' || !report)
    return (
      <Panel className="mt-3">
        <p role="alert" className="p-4 text-[12px] text-clay" data-testid="audit-failed">
          The audit could not run: {audit.error ?? 'no reason was recorded'}
        </p>
      </Panel>
    );

  const found = report.findings;
  const counts = report.severity_counts;
  return (
    <div className="mt-3 space-y-3" data-testid="audit-result">
      <Panel>
        <CardHeader
          title="Verdict"
          sub={`${report.run.rows} rows · label ${report.run.target}`}
          right={
            <Btn size="sm" onClick={() => downloadReport(audit.id).catch((e) => setError(describeError(e)))}>
              Download report (HTML)
            </Btn>
          }
        />
        <div className="space-y-2 p-4">
          <div className="flex flex-wrap items-center gap-2">
            <span data-testid="audit-verdict">
              <Tag tone={VERDICT_TONE[report.verdict]}>{report.verdict}</Tag>
            </span>
            {SEVERITIES.filter((s) => (counts[s] ?? 0) > 0).map((s) => (
              <Tag key={s} tone={SEVERITY_TONE[s]}>
                {counts[s]} {s}
              </Tag>
            ))}
          </div>
          {report.claimed_metric && (
            <p className="font-mono text-[11.5px] text-bone-dim">
              Claimed by the owner: {report.claimed_metric.name} = {report.claimed_metric.value}.{' '}
              {report.honest_metric
                ? `Re-measured here: ${report.honest_metric.name} = ${report.honest_metric.value.toFixed(4)}.`
                : 'Re-measured here: not available.'}
            </p>
          )}
          {error && <p role="alert" className="text-[12px] text-clay">{error}</p>}
        </div>
      </Panel>

      <Panel>
        <CardHeader title="Findings" sub={`${found.length} proven`} />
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

      <Panel>
        <CardHeader title="Not available" sub={`${report.not_checked.length} check(s) could not run on this input`} />
        {report.not_checked.length === 0 && <p className="p-4 font-mono text-[11px] text-mute">Every check ran.</p>}
        <ul className="divide-y divide-line">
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

  const loadPast = useCallback(() => {
    listAudits()
      .then(setPast)
      .catch((e) => setError(describeError(e)));
  }, []);
  useEffect(loadPast, [loadPast]);

  // Poll an audit that has not finished.
  const id = audit?.id;
  const open = audit?.status === 'queued' || audit?.status === 'running';
  useEffect(() => {
    if (!id || !open) return;
    const timer = setInterval(() => {
      getAudit(id)
        .then((a) => {
          setAudit(a);
          if (a.status === 'succeeded' || a.status === 'failed') loadPast();
        })
        .catch((e) => setError(describeError(e)));
    }, 800);
    return () => clearInterval(timer);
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
    <div className="relative min-h-screen overflow-y-auto text-bone" data-testid="audit-page">
      <div className="guides" aria-hidden />
      <header className="mx-auto flex h-14 max-w-[1200px] items-center justify-between px-6">
        <Btn variant="ghost" size="sm" onClick={leaveRoute}>
          ← Back
        </Btn>
        <Tag tone="copper">checks run by code, never by an LLM</Tag>
      </header>
      <main className="mx-auto max-w-[1200px] px-6 pb-16">
        <Eyebrow className="text-copper">Model audit</Eyebrow>
        <h1 className="mt-1 font-display text-[44px] font-extrabold uppercase leading-none tracking-wide text-bone">Audit</h1>
        <p className="mt-3 max-w-2xl text-[14px] leading-relaxed text-mute">
          Bring the rows a model was scored on and its predictions, or the model itself. The audit looks for leakage and other problems that make a reported score
          too good, shows each one with code that reproduces it, and says plainly which checks could not run.
        </p>
        <PlainWords
          terms={['leakage', 'honest', 'slice', 'verdict', 'repro']}
          example={
            <>
              <p>
                A lender's default-prediction model scores 96% in testing. You upload the test rows (a CSV with the true outcome in a column such as <code>defaulted</code>) and
                either the model's predictions or the model file.
              </p>
              <p>
                The audit finds a column that is only filled in after a customer stops paying, shows the score drops sharply without it, and finds a group of applicants
                where the model is much worse. Verdict: do not ship, with a script for each finding.
              </p>
              <p className="text-mute">What you need: the rows the model was tested on, the name of the answer column, and predictions or the model (ONNX or skops).</p>
            </>
          }
        />
        <Form busy={busy} onRun={run} />
        {error && (
          <p role="alert" className="mt-3 text-[12px] text-clay">
            {error}
          </p>
        )}
        {audit && <Result audit={audit} />}

        <Panel className="mt-6">
          <CardHeader title="Earlier audits" right={<Btn size="sm" onClick={loadPast}>Refresh</Btn>} />
          {past && past.length === 0 && <p className="p-4 font-mono text-[11px] text-mute">No audit has been run in this project yet.</p>}
          <ul className="divide-y divide-line">
            {(past ?? []).map((a) => (
              <li key={a.id}>
                <button className="flex w-full items-center gap-3 px-4 py-2 text-left font-mono text-[11px] text-bone-dim hover:bg-panel-2" onClick={() => getAudit(a.id).then(setAudit).catch((e) => setError(describeError(e)))}>
                  <span>{new Date(a.created_at).toLocaleString()}</span>
                  <span className="text-bone">{String(a.input.data ?? '')}</span>
                  <Tag tone={a.verdict ? VERDICT_TONE[a.verdict] : a.status === 'failed' ? 'clay' : 'neutral'}>{a.verdict ?? a.status}</Tag>
                </button>
              </li>
            ))}
          </ul>
        </Panel>
      </main>
    </div>
  );
}
