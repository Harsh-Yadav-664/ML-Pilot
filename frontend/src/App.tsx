import { useEffect, useRef, useState } from 'react';
import { PanelRight, Search, Upload, X } from 'lucide-react';
import { StoreProvider, useStore } from './store';
import { Columns, Dashboard } from './views/Dashboard';
import { UploadModal } from './views/UploadModal';
import { ExperimentsView } from './views/ExperimentsView';
import { Deployments } from './views/Deployments';
import { Settings } from './views/Settings';
import { AgentPanel } from './components/AgentPanel';
import { connection } from './api';
import { CommandPalette, ConnectionBanner, Toasts } from './components/Chrome';
import { Landing } from './Landing';
import { BuildView } from './views/Build';
import { PageFrame, menuFor } from './components/PageFrame';
import { ConnectView } from './views/Connect';
import { TaskEditor } from './views/TaskEditor';
import { RunView } from './views/RunView';
import { AuditView } from './views/Audit';
import { RedTeamView } from './views/RedTeam';
import { goBuild, runIdFromHash, useRoute } from './route';
import { NAV } from './nav';

function Shell() {
  const { started } = useStore();
  const route = useRoute();
  if (route === 'build') return <BuildView />;
  if (route === 'settings')
    return (
      <PageFrame active={menuFor(route)}>
        <Settings />
      </PageFrame>
    );
  if (route === 'home') return <Landing />;
  if (route === 'connect') return <ConnectView />;
  if (route === 'tasks') return <TaskEditor />;
  if (route === 'run') return <RunView key={runIdFromHash()} />; // a fresh page per run
  if (route === 'audit') return <AuditView />;
  if (route === 'redteam') return <RedTeamView />;
  if (!started) return <Landing />;
  return <Workspace />;
}

function Assistant() {
  const { setAgentOpen } = useStore();
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return <dialog className="assistant" aria-label="Model assistant" ref={ref} onCancel={() => setAgentOpen(false)}>
    <button className="absolute top-3 right-3 p-2" aria-label="Close assistant" onClick={() => setAgentOpen(false)}><X size={18}/></button>
    <AgentPanel/>
  </dialog>;
}

function Outcome() {
  const { columns, target, setTarget, agentStatus } = useStore();
  const [choice, choose] = useState(target);
  return <div className="outcome">
    <label>Predict
      <select aria-label="Predict" value={choice} onChange={e => choose(e.target.value)} disabled={agentStatus !== 'idle'}>
        {columns.map(c => <option key={c.name}>{c.name}</option>)}
      </select>
    </label>
    {choice !== target && <button className="primary" onClick={() => setTarget(choice)}>Load or train</button>}
  </div>;
}

function Workspace() {
  const s = useStore();
  const { view, setView, setAgentOpen, setPaletteOpen, select, uploadOpen, agentOpen } = s;
  const intro = s.feed.find(f => f.id === 'intro');
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (uploadOpen || agentOpen || s.paletteOpen) return;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen(true);
        return;
      }
      if (['INPUT','TEXTAREA','SELECT'].includes((e.target as HTMLElement).tagName)) return;
      if (e.key === 'Escape') select(null);
      const item = NAV[Number(e.key) - 1];
      if (item) setView(item.key);
      if (e.key === '\\') setAgentOpen(true);
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, [uploadOpen, agentOpen, s.paletteOpen, select, setAgentOpen, setPaletteOpen, setView]);

  return <PageFrame active={view === 'settings' ? 'settings' : 'build'} onSettings={() => setView('settings')}>
    <ConnectionBanner/>
    <main className="builder" data-testid="file-builder">
      <div className="section-heading">
        <div>
          <button className="eyeline" onClick={goBuild}>← Data sources</button>
          <h1>{s.fileName ?? 'Build from a file'}</h1>
        </div>
        <div className="tools">
          <button className="tool" onClick={() => setPaletteOpen(true)}><Search size={15}/> Commands</button>
          <button className="tool" onClick={() => s.setUploadOpen(true)} disabled={s.loading}><Upload size={15}/> Upload a CSV</button>
          {s.metrics && <button className="primary" onClick={() => setAgentOpen(true)}><PanelRight size={15}/> Assistant</button>}
        </div>
      </div>
      {s.loading ? <p role="status">Loading data and checking columns…</p> :
        !s.metrics ? <p className="lead">{intro?.kind === 'text' ? intro.text : 'Choose a CSV or return to Data sources for the telecom example.'}</p> :
        <>
          <div className="dataset-line">
            <span>{`Loaded ${s.fileName}${s.dataVersion ? ' (data version ' + s.dataVersion + ')' : ''}: ${s.metrics.total_rows.toLocaleString('en-US')} rows, ${s.metrics.total_columns} columns`}</span>
            <Outcome key={s.target}/>
          </div>
          <nav aria-label="Model workspace" className="workspace-nav">
            {NAV.filter(n => n.key !== 'settings').map(item =>
              <button key={item.key} aria-current={view === item.key ? 'page' : undefined} onClick={() => setView(item.key)}>
                {item.label}
              </button>)}
          </nav>
          {view === 'dashboard' && <Dashboard/>}
          {view === 'columns' && <Columns/>}
          {view === 'experiments' && <ExperimentsView/>}
          {view === 'deployments' && connection.demo && <Deployments/>}
        </>}
      {view === 'settings' && <Settings/>}
    </main>
    {agentOpen && <Assistant/>}
    {uploadOpen && <UploadModal/>}
    <Toasts/>
    <CommandPalette/>
  </PageFrame>;
}

export default function App() {
  return <StoreProvider><Shell/></StoreProvider>;
}
