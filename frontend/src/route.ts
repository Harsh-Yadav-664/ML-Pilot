import { useEffect, useState } from 'react';

/** Pages that live outside the workspace store. Only the hash changes, so a reload keeps the page. */
export type Route = 'home' | 'build' | 'settings' | 'connect' | 'tasks' | 'run' | 'audit' | 'redteam' | null;

const read = (): Route => {
  if (window.location.hash === '#/home') return 'home';
  if (window.location.hash === '#/build') return 'build';
  if (window.location.hash === '#/settings') return 'settings';
  if (window.location.hash === '#/audit' || window.location.hash === '#/audit/data') return 'audit';
  if (window.location.hash === '#/connect') return 'connect';
  if (window.location.hash === '#/tasks') return 'tasks';
  if (window.location.hash === '#/redteam') return 'redteam';
  if (window.location.hash.startsWith('#/run/')) return 'run';
  return null;
};

export function useRoute(): Route {
  // The whole hash is the state, so going from one run to another renders again too.
  const [, setHash] = useState(window.location.hash);
  useEffect(() => {
    const on = () => setHash(window.location.hash);
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  return read();
}

/** The run in `#/run/<id>`. */
export const runIdFromHash = (): string => decodeURIComponent(window.location.hash.slice('#/run/'.length));
export const goRun = (id: string) => {
  window.location.hash = `#/run/${encodeURIComponent(id)}`;
};
export const goConnect = () => {
  window.location.hash = '#/connect';
};
export const goTasks = () => {
  window.location.hash = '#/tasks';
};
export const goRedTeam = () => {
  window.location.hash = '#/redteam';
};

export const goAuditData = () => {
  window.location.hash = '#/audit/data';
};
export const goAudit = () => {
  window.location.hash = '#/audit';
};
export const leaveRoute = () => {
  // Drop the hash without leaving a bare "#" in the URL.
  history.pushState(null, '', window.location.pathname + window.location.search);
  window.dispatchEvent(new HashChangeEvent('hashchange'));
};
export const goHome = () => {
  window.location.hash = '#/home';
};
export const goBuild = () => {
  window.location.hash = '#/build';
};
export const goSettings = () => {
  window.location.hash = '#/settings';
};
