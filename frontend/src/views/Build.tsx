import { Database, FlaskConical } from 'lucide-react';
import { PageFrame } from '../components/PageFrame';
import { useStore } from '../store';
import { Btn, Eyebrow } from '../ui';
import { goConnect, leaveRoute } from '../route';

/** Where building a model starts. Two ways in; the model is only handed over if it passes the same audit as "Check a model". */
export function BuildView() {
  const { startApp } = useStore();
  const open = (source: 'sample' | 'upload') => {
    startApp(source);
    leaveRoute();
  };
  return (
    <PageFrame active="build">
      <main className="mx-auto max-w-[900px] px-6 py-10" data-testid="build-page">
        <Eyebrow className="text-copper">Build a model</Eyebrow>
        <h1 className="mt-1 font-display text-[44px] font-extrabold uppercase leading-none tracking-wide text-bone">Build a model</h1>
        <p className="mt-3 max-w-2xl text-[14px] leading-relaxed text-mute">
          Start from your data and a question, such as “which customers will cancel next month?”. MLPilot builds the model and checks it with the same audit before
          handing it over. Your database is only read, never changed.
        </p>
        <div className="mt-8 grid gap-5 md:grid-cols-2">
          <div className="ticks flex flex-col border border-line bg-panel/70 p-5">
            <div className="flex items-center gap-2">
              <Database size={18} className="text-copper" />
              <h2 className="font-display text-[22px] font-bold uppercase tracking-wide text-bone">From your database</h2>
            </div>
            <p className="mt-3 text-[13px] leading-relaxed text-bone-dim">Connect read-only to Postgres, MySQL, SQLite or DuckDB, describe what to predict and review the plan before anything runs.</p>
            <div className="mt-auto pt-5">
              <Btn variant="primary" onClick={goConnect}>
                Connect a database →
              </Btn>
            </div>
          </div>
          <div className="ticks flex flex-col border border-line bg-panel/70 p-5">
            <div className="flex items-center gap-2">
              <FlaskConical size={18} className="text-copper" />
              <h2 className="font-display text-[22px] font-bold uppercase tracking-wide text-bone">From a file</h2>
            </div>
            <p className="mt-3 text-[13px] leading-relaxed text-bone-dim">Upload a CSV, or try a public telecom table (7,043 customers) to see the whole flow.</p>
            <div className="mt-auto flex flex-wrap gap-3 pt-5">
              <Btn variant="primary" onClick={() => open('sample')}>
                Try the sample table
              </Btn>
              <Btn onClick={() => open('upload')}>Upload a CSV</Btn>
            </div>
          </div>
        </div>
      </main>
    </PageFrame>
  );
}
