import { ArrowUpRight, FileCheck2, ScanLine, ShieldCheck, Wrench } from 'lucide-react';
import { PageFrame } from './components/PageFrame';
import { goAudit, goBuild, goRedTeam } from './route';

const paths = [
  { icon: FileCheck2, title: 'Check a model', action: goAudit, text: 'Verify a reported score against labeled rows and predictions. Inspect leakage, weak groups and missing evidence.' },
  { icon: Wrench, title: 'Build a model', action: goBuild, text: 'Train a baseline from a file or database. Review which proposed features improve validation results.' },
  { icon: ShieldCheck, title: 'Test an AI app', action: goRedTeam, text: 'Evaluate policy handling in a controlled environment for an application you own. Requires verified scope.' },
];

export function Landing() {
  return <PageFrame active="home">
    <main className="review-home">
      <div className="intro">
        <section>
          <div className="eyeline"><ScanLine size={17} /> Model review</div>
          <h1>Can you trust<br/>that <em>score?</em></h1>
          <p>Check a model before you rely on it. Trace suspicious results to the data and share a report your team can reproduce.</p>
          <button className="run" onClick={goAudit}>Start an audit <ArrowUpRight size={18}/></button>
        </section>
        <aside className="case">
          <div className="eyeline">Field study / Chicago transit</div>
          <h2>One model, two time windows</h2>
          <p>Could a calendar predict days with over a million rides? We froze the model after 2024 and checked it on later days.</p>
          <figure aria-label="ROC-AUC results from the Chicago ridership case">
            {([['2025', 0.8443], ['Jan–Sep 2026', 0.8832]] as const).map(([year, value]) =>
              <div key={year}><span>{year}</span><strong>{value.toFixed(4)}</strong><div className="track"><div style={{width: value*100+'%'}} /></div></div>)}
          </figure>
          <div className="case-note">Historical ROC-AUC · 273 days in 2026 · <a href="https://github.com/Harsh-Yadav-664/ML-Pilot/blob/b37d20c/backend/scripts/ridership_case.py" target="_blank" rel="noreferrer">Reproduce</a></div>
        </aside>
      </div>
      <h2 className="workspace-title">Choose a workflow</h2>
      <div className="paths" data-testid="home-cards">
        {paths.map(({icon:Icon,title,action,text}) =>
          <button key={title} data-testid="home-card" onClick={action}>
            <Icon size={23}/><ArrowUpRight className="float-right" size={17}/>
            <h3>{title}</h3><p>{text}</p>
          </button>)}
      </div>
    </main>
  </PageFrame>;
}
