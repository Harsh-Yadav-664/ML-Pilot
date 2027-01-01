import type { components } from './schema';
import api, { ensureProject } from './index';

/** How much MLPilot does by itself (per project) and who answers its LLM calls (per installation). */
type S = components['schemas'];
export type Mode = NonNullable<S['ProjectRead']['mode']>;
export type LLMSetup = S['LLMSetup'];
export type LLMSetupRead = S['LLMSetupRead'];
export type LLMTest = S['LLMTest'];

export const getMode = async (): Promise<Mode> => (await ensureProject()).mode ?? 'auto';

export async function setMode(mode: Mode): Promise<Mode> {
  const project = await ensureProject();
  return (await api.patch<S['ProjectRead']>(`/projects/${project.id}`, { mode } satisfies S['ProjectUpdate'])).data.mode ?? mode;
}

export const getLLM = async () => (await api.get<LLMSetupRead>('/llm')).data;
export const saveLLM = async (body: LLMSetup) => (await api.put<LLMSetupRead>('/llm', body)).data;
export const testLLM = async () => (await api.post<LLMTest>('/llm/test')).data;
