import { ArrowRight, Database, FileSpreadsheet, Table2 } from 'lucide-react';
import { PageFrame } from '../components/PageFrame';
import { useStore } from '../store';
import { RunHistory } from '../components/RunHistory';
import { goConnect, leaveRoute } from '../route';

export function BuildView() {
  const { startApp, fileName, target, demo } = useStore();
  const open = (source?: 'sample' | 'upload') => {
    startApp(source);
    leaveRoute();
  };
  return (
    <PageFrame active="build">
      <main className="builder" data-testid="build-page">
        <div className="eyeline">Model training</div>
        <h1>Build a model</h1>
        <p className="lead">Start with what you want to predict. For example, which customers are likely to cancel?</p>
        {fileName && !demo && <button className="resume" onClick={() => open()}>
          Resume {fileName} · Predicting {target} <ArrowRight size={16}/>
        </button>}
        <div className="source-grid">
          <section>
            <h2>Choose a data source</h2>
            <button className="source-row" onClick={() => open('upload')} aria-label="Upload a CSV">
              <FileSpreadsheet/><span><strong>Upload a CSV</strong>
              One row per case. Choose the outcome column before training a classifier.</span><ArrowRight/>
            </button>
            <button className="source-row" onClick={goConnect} aria-label="Connect a database">
              <Database/><span><strong>Connect a database</strong>
              Link Postgres, SQLite or DuckDB read-only. Define a prediction date and test on later records.</span><ArrowRight/>
            </button>
            <button className="source-row" onClick={() => open('sample')} aria-label="Try the sample table">
              <Table2/><span><strong>Try the sample table</strong>
              {demo ? 'Explore labeled demo data.' : 'Train on 7,043 telecom customers. The sample predicts whether a customer left.'}</span><ArrowRight/>
            </button>
          </section>
          <aside>
            <h2>What happens next</h2>
            <ol className="steps">
              <li><strong>Define the outcome</strong>Pick the answer you want the model to learn. The sample already has one.</li>
              <li><strong>Measure a starting point</strong>The first model is your baseline. See how well it predicts outcomes on separate records.</li>
              <li><strong>Review the evidence</strong>Inspect warnings and compare runs before you export a training script or database scoring bundle.</li>
            </ol>
          </aside>
        </div>
        <RunHistory/>
      </main>
    </PageFrame>
  );
}
