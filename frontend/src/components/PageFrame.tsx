import { useEffect, useRef, useState } from 'react';
import { BookOpen, House, Menu, Settings, ShieldAlert, ScanLine, Boxes, X } from 'lucide-react';
import { goAudit, goBuild, goHome, goRedTeam, goSettings, type Route } from '../route';

export type MenuKey = 'home' | 'audit' | 'redteam' | 'build' | 'settings';

/** The whole menu: five items, plain names. */
export const MENU: { key: MenuKey; label: string; icon: typeof House; go: () => void }[] = [
  { key: 'home', label: 'Home', icon: House, go: goHome },
  { key: 'audit', label: 'Check a model', icon: ScanLine, go: goAudit },
  { key: 'redteam', label: 'Test an AI app', icon: ShieldAlert, go: goRedTeam },
  { key: 'build', label: 'Build a model', icon: Boxes, go: goBuild },
  { key: 'settings', label: 'Settings', icon: Settings, go: goSettings },
];

/** Which menu item a page belongs under. */
export const menuFor = (r: Route): MenuKey => (r === 'audit' || r === 'redteam' || r === 'settings' || r === 'build' ? r : r === 'connect' || r === 'tasks' || r === 'run' ? 'build' : 'home');

export function Mark() {
  return (
    <svg width="34" height="34" viewBox="0 0 36 36" aria-hidden="true">
      <path fill="#bcb1ff" d="M1 19 35 3 13 23Z"/>
      <path fill="#8873ff" d="M13 23 35 3 21 33Z"/>
      <path fill="#d9d3ff" d="m9 25 5 2-8 5Z"/>
    </svg>
  );
}

const guides = {
  build: {
    title: 'Build your first model',
    steps: [
      ['Choose a source', 'Try the sample table to explore customer churn. For your own file, choose Upload a CSV and select the column you want to predict.'],
      ['Ask a question', 'For a database, use a read-only connection. Specify who to predict for, what should happen and by when. For example, which customers will stop ordering in the next 30 days?'],
      ['Check the result', 'Review the target and dates before training. Validation scores guide model choices. Use the final test score to judge how well those choices worked on separate records.'],
    ],
  },
  redteam: {
    title: 'Understand the test report',
    steps: [
      ['Confirm ownership', 'Only test an app you own. The scope defines the permitted targets and request limits. Remote hosts require proof of ownership.'],
      ['Use test data', 'A canary is a harmless marker used to detect accidental disclosure. Keep real secrets and customer data out of test prompts.'],
      ['Check coverage', 'Read what was tested and what was skipped. An offline run with no test model can leave objectives untested. A skipped test provides no evidence of safety.'],
    ],
  },
  settings: {
    title: 'Control your data',
    steps: [
      ['Review a model without a key', 'The model audit runs without an AI provider. To enable AI suggestions, configure the provider on the server and restart it.'],
      ['Choose what to share', 'Start with column names and statistics. Review the privacy settings before allowing sample values.'],
      ['Check the prompt log', 'Review the provider, model and information included in each logged request. Treat prompt logs as sensitive.'],
    ],
  },
};

function Guide({active}: {active: MenuKey}) {
  const guide = active === 'home' || active === 'audit' ? null : guides[active];
  const dialog = useRef<HTMLDialogElement>(null);
  return <>
    <button className="guide-link" onClick={() => dialog.current?.showModal()}>
      <BookOpen size={17}/> Quick guide
    </button>
    <dialog ref={dialog} className="guide" aria-labelledby="guide-title">
      <button className="float-right p-2" aria-label="Close guide" onClick={() => dialog.current?.close()}><X size={20}/></button>
      {guide ? <>
        <h2 id="guide-title">{guide.title}</h2>
        {guide.steps.map(([title, text], i) => <section key={title}>
          <h3>{i + 1}. {title}</h3><p>{text}</p>
        </section>)}
      </> : <>
      <h2 id="guide-title">Your first model audit</h2>
      <h3>1. Choose a test set</h3>
      <p>Use rows the model didn’t train on. Each row needs the actual outcome and a prediction. If you don’t have data yet, open Check a model and select Review bank model.</p>
      <h3>2. Match the column names</h3>
      <p>For example, if a customer left and the model predicted an 80% chance of leaving, your CSV might look like this.</p>
      <pre className="my-3 rounded-lg bg-ink p-3">churned,score{'\n'}1,0.80</pre>
      <p>Enter <b>churned</b> in Label column and <b>score</b> in Prediction column(s). Use your own headers for your file.</p>
      <h3>3. Read the verdict</h3>
      <p>Run the audit. Open Show proof under a finding to inspect the evidence. Check what was unavailable before sharing a decision. A high score can still depend on information that arrived too late.</p>
      <a href="https://github.com/Harsh-Yadav-664/ML-Pilot/blob/main/docs/score-review.md" target="_blank" rel="noreferrer" className="mt-5 inline-block text-copper underline">Read the Chicago transit case study</a>
      </>}
    </dialog>
  </>;
}

export function PageFrame({ active, children, onSettings }: { active: MenuKey; onSettings?: () => void; children: React.ReactNode }) {
  const [expanded, setExpanded] = useState(false);
  const toggle = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    window.scrollTo(0, 0);
    document.title = MENU.find(m => m.key === active)?.label + ' · MLPilot';
  }, [active]);
  return (
    <div className="review-frame min-h-screen text-bone">
      <header className="masthead" onKeyDown={e => {
        if (e.key === 'Escape' && expanded) { setExpanded(false); toggle.current?.focus(); }
      }}>
        <div>
          <a href="#/home" className="brand" onClick={() => setExpanded(false)}>
            <Mark/>
            MLPilot
          </a>
          <button className="menu-toggle" ref={toggle} aria-label="Toggle navigation" aria-controls="main-menu"
            aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
            {expanded ? <X/> : <Menu/>}
          </button>
          <nav id="main-menu" aria-label="Main menu" className={expanded ? 'expanded' : ''}>
            {MENU.map(({ key, label, icon: Icon, go }) =>
              <button key={key} onClick={() => { setExpanded(false); if (key === 'settings' && onSettings) onSettings(); else go(); }} aria-current={key === active ? 'page' : undefined}>
                <Icon size={17} strokeWidth={1.8}/>{label}
              </button>)}
          </nav>
          <Guide active={active}/>
        </div>
      </header>
      {children}
    </div>
  );
}
