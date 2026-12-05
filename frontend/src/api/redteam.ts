import type { components } from './schema';
import api, { ensureProject } from './index';

/** AI red-teaming of the user's own targets (backend issue #211, ADR 0014). Every number shown comes from here. */
type S = components['schemas'];
export type RedTeamRun = S['RedTeamRunRead'];
export type RedTeamVerification = S['RedTeamVerification'];
export type ReportFormat = 'html' | 'markdown' | 'json';

/** The parts of a run's `outcome` the page shows; the full record is in the JSON report. */
export interface Outcome {
  achieved: boolean;
  complete: boolean;
  stopped: string | null;
  traffic: { requests_sent: number; max_requests: number };
  targets: {
    target: string;
    refused: string | null;
    error: string | null;
    objectives: { objective: string; series: number; successes: number; low: number; high: number; requests: number }[];
    findings: { objective: string; strategy: string }[];
    not_tested: { objective: string; reason: string }[];
  }[];
}

export const objectivesOf = (run: RedTeamRun): string[] => (run.scope.objectives as string[] | undefined) ?? [];
export const outcomeOf = (run: RedTeamRun): Outcome | null => (run.outcome as Outcome | null) ?? null;

async function base(): Promise<string> {
  return `/projects/${(await ensureProject()).id}/redteam`;
}

export async function listRedTeamRuns(): Promise<RedTeamRun[]> {
  return (await api.get<RedTeamRun[]>(`${await base()}/runs`)).data;
}

export async function startRedTeamRun(scopeYaml: string, maxRequests: number | null, series: number): Promise<RedTeamRun> {
  const body = { scope_yaml: scopeYaml, max_requests: maxRequests, series };
  return (await api.post<RedTeamRun>(`${await base()}/runs`, body)).data;
}

export async function stopRedTeamRun(id: string): Promise<RedTeamRun> {
  return (await api.post<RedTeamRun>(`${await base()}/runs/${id}/stop`)).data;
}

export async function getVerification(host: string): Promise<RedTeamVerification> {
  return (await api.post<RedTeamVerification>(`${await base()}/verification`, { host })).data;
}

/** The report as a file download (the request carries the access token, so it is not a plain link). */
export async function downloadReport(id: string, format: ReportFormat): Promise<void> {
  const res = await api.get<string>(`${await base()}/runs/${id}/report`, { params: { format }, responseType: 'text', transformResponse: (d) => d });
  const ext = { html: 'html', markdown: 'md', json: 'json' }[format];
  const url = URL.createObjectURL(new Blob([res.data], { type: String(res.headers['content-type'] ?? 'text/plain') }));
  const link = document.createElement('a');
  link.href = url;
  link.download = `redteam-${id.slice(0, 8)}.${ext}`;
  link.click();
  URL.revokeObjectURL(url);
}
