import type { components } from './schema';
import api, { ensureProject } from './index';

/** Model audits: upload rows and predictions (or a model), run, read findings (backend issue #195). */
type S = components['schemas'];
export type AuditRead = S['AuditRead'];
export type AuditSummary = S['AuditSummary'];
export type AuditReport = S['AuditReportDoc'];
export type ReportFinding = S['ReportFinding'];
export type Severity = ReportFinding['severity'];

export const SEVERITIES: Severity[] = ['critical', 'high', 'medium', 'low', 'info'];

/** What the form collects. Exactly one of `predictions`, `model`, `endpoint`; rows from `data` or `connectionId` + `query`. */
export interface AuditForm {
  target: string;
  data?: File;
  connectionId?: string;
  query?: string;
  predictions?: string;
  model?: File;
  endpoint?: string;
  featureColumns?: string;
  train?: File;
  timeColumn?: string;
  idColumn?: string;
  availability?: string;
  claim?: string;
  traceBudget?: number;
}

async function base(): Promise<string> {
  return `/projects/${(await ensureProject()).id}/audits`;
}

export async function startAudit(f: AuditForm): Promise<AuditRead> {
  const form = new FormData();
  form.append('target', f.target);
  if (f.traceBudget) form.append('trace_budget', String(f.traceBudget));
  const text: [string, string | undefined][] = [
    ['connection_id', f.connectionId],
    ['query', f.query],
    ['predictions', f.predictions],
    ['endpoint', f.endpoint],
    ['feature_columns', f.featureColumns],
    ['time_column', f.timeColumn],
    ['id_column', f.idColumn],
    ['availability', f.availability],
    ['claim', f.claim],
  ];
  for (const [k, v] of text) if (v?.trim()) form.append(k, v.trim());
  if (f.data) form.append('data', f.data);
  if (f.train) form.append('train', f.train);
  if (f.model) form.append('model', f.model);
  return (await api.post<AuditRead>(`${await base()}/`, form, { headers: { 'Content-Type': 'multipart/form-data' }, timeout: 120_000 })).data;
}

export type AuditFiles = Pick<AuditForm, 'data' | 'train' | 'model'>;

/** Refit the audited model with the approved fixes (positions in `fixes`); the answer is the new audit. */
export async function retrain(id: string, fixes: number[], files: AuditFiles): Promise<AuditRead> {
  const form = new FormData();
  for (const n of fixes) form.append('fixes', String(n));
  for (const role of ['data', 'train', 'model'] as const) form.append(role, files[role]!);
  return (await api.post<AuditRead>(`${await base()}/${id}/fix`, form, { headers: { 'Content-Type': 'multipart/form-data' }, timeout: 120_000 })).data;
}

export async function getAudit(id: string): Promise<AuditRead> {
  return (await api.get<AuditRead>(`${await base()}/${id}`)).data;
}

export async function listAudits(): Promise<AuditSummary[]> {
  return (await api.get<AuditSummary[]>(`${await base()}/`)).data;
}

/** The HTML report as a file the user can save (the token is a header, so a plain link cannot fetch it). */
export async function downloadReport(id: string): Promise<void> {
  const res = await api.get<Blob>(`${await base()}/${id}/report.html`, { responseType: 'blob' });
  const url = URL.createObjectURL(res.data);
  const a = document.createElement('a');
  a.href = url;
  a.download = `audit-${id}.html`;
  a.click();
  URL.revokeObjectURL(url);
}
