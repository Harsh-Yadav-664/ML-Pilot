import { ArrowRight, ArrowUpRight, Boxes, CirclePlay, ScanLine, ShieldCheck, Orbit } from 'lucide-react';
import { PageFrame } from './components/PageFrame';
import { Surface } from './components/Surface';
import { goAudit, goAuditData, goBuild, goRedTeam } from './route';

const paths = [
  { icon: ScanLine, title: 'Check a model', action: goAudit, text: 'Compare predictions with actual outcomes. See which issues could change your score.' },
  { icon: Boxes, title: 'Build a model', action: goBuild, text: 'Train on a CSV or a read-only database. Choose what to predict and review the results.' },
  { icon: ShieldCheck, title: 'Test an AI app', action: goRedTeam, text: 'Check whether an app you own reveals a test secret or breaks its instructions.' },
];

export function Landing() {
  return <PageFrame active="home">
    <main className="review-home">
      <section className="intro">
        <Surface/>
        <div className="eyeline"><Orbit size={17}/> Model review</div>
        <h1>Can you trust<br/><span>that score?</span></h1>
        <p>Find out if your model used information it couldn’t have known. Verify the score and share a report your team can reproduce.</p>
        <div className="actions">
          <button className="run" onClick={goAuditData}>Start an audit <ArrowRight size={17}/></button>
          <button onClick={goAudit}><CirclePlay size={18}/> Try an example</button>
        </div>
      </section>
      <h2>Choose a workflow</h2>
      <div className="paths" data-testid="home-cards">
        {paths.map(({icon: Icon,title,action,text}) =>
          <button key={title} data-testid="home-card" onClick={action}>
            <span><Icon size={23} strokeWidth={1.8}/></span><ArrowUpRight size={18}/>
            <h3>{title}</h3><p>{text}</p>
          </button>)}
      </div>
      <section className="first-review">
        <div><strong>First time here?</strong> Try the bank model on 9,043 records from a public dataset. No upload needed.</div>
        <button onClick={goAudit}>Explore example <ArrowRight size={16}/></button>
      </section>
    </main>
  </PageFrame>;
}
