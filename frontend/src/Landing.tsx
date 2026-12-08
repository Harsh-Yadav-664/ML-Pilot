import { ShieldAlert, ShieldCheck, Wrench } from 'lucide-react';
import { useStore } from './store';
import { Btn, Eyebrow, Tag } from './ui';
import { goAudit, goConnect, goRedTeam } from './route';

function Logo() {
  return (
    <svg viewBox="0 0 32 32" className="h-8 w-8" fill="none" aria-label="MLPilot">
      <rect width="32" height="32" fill="#e0a24f" />
      <g transform="rotate(38 16 16)">
        <ellipse cx="16" cy="16" rx="7.5" ry="11" fill="#0c0907" />
        <path d="M16 5.6C20.6 11 11.4 21 16 26.4" stroke="#e0a24f" strokeWidth="1.7" strokeLinecap="round" />
      </g>
    </svg>
  );
}

/** The real-world story the home page tells: one model, what went wrong, what the audit shows. Illustrative, labelled as an example. */
const STORY = [
  { n: '01', title: 'The model looks great', sub: 'A lender trains a model to predict which loan applicants will default. In testing it is right 96% of the time. The team is ready to ship.' },
  {
    n: '02',
    title: 'It would fail in real life',
    sub: 'One column, "collections_calls", is only filled in after a customer has already stopped paying. The model learned to read the answer from it. On new applicants that column is empty.',
  },
  {
    n: '03',
    title: 'The audit catches it',
    sub: 'MLPilot flags the column as leakage, re-scores the model without it (much lower), and finds it is far worse for applicants with a short credit history. Verdict: do not ship.',
  },
  { n: '04', title: 'Proof, not opinion', sub: 'Each finding comes with a short script that shows the problem again, and a report the team can hand to a reviewer or a regulator.' },
];

const JOBS = [
  {
    icon: ShieldCheck,
    name: 'Audit a model',
    what: 'You already have a model, built anywhere. MLPilot checks whether its score can be trusted before it goes live.',
    example: 'A bank checks its credit-scoring model before a regulator does. An insurer checks a claims-fraud model before it starts rejecting claims.',
    checks: ['leakage', 'honest score', 'failing groups', 'fragility'],
    cta: 'Audit a model',
    go: goAudit,
  },
  {
    icon: Wrench,
    name: 'Build a model',
    what: 'You have data and a question, such as "which customers will cancel next month?". MLPilot builds the model and only hands it over if it passes its own audit.',
    example: 'A subscription business connects its database read-only and gets a cancellation-risk list, the SQL behind it and a model file it can keep.',
    checks: ['read-only', 'no future data', 'readable SQL features', 'export'],
    cta: 'Connect a database',
    go: goConnect,
  },
  {
    icon: ShieldAlert,
    name: 'Red-team your AI',
    what: 'You built a chatbot or AI agent. MLPilot attacks it, the way a malicious user would, to see whether it leaks what it must not.',
    example: 'A shop checks whether its support bot can be tricked into revealing another customer’s order or an internal discount code.',
    checks: ['your apps only', 'planted secret', 'success rate', 'report'],
    cta: 'Red-team your AI',
    go: goRedTeam,
  },
];

export function Landing() {
  const { startApp } = useStore();

  return (
    <div className="relative min-h-screen overflow-y-auto">
      <div className="guides" aria-hidden />

      <header className="mx-auto flex h-14 max-w-[1200px] items-center justify-between px-6">
        <div className="flex items-center gap-3">
          <Logo />
          <span className="font-display text-[20px] font-extrabold tracking-wide text-bone">MLPilot</span>
          <Tag className="max-sm:hidden">self-hosted · open source</Tag>
        </div>
      </header>

      <main className="mx-auto max-w-[1200px] px-6">
        {/* hero */}
        <section className="py-14">
          <Eyebrow className="text-copper">Test, fix and prove machine-learning models</Eyebrow>
          <h1 className="mt-4 max-w-4xl font-display text-[clamp(40px,5vw,72px)] font-extrabold uppercase leading-[0.95] text-bone">
            Find out if your model is wrong <span className="text-copper-2">before your customers do.</span>
          </h1>
          <p className="mt-5 max-w-2xl text-[15px] leading-relaxed text-mute">
            Many models look excellent in testing and fail in real use, because they were tested the wrong way or learned from a clue they will not have later.
            MLPilot checks a model, shows every problem with proof you can rerun, and says plainly when something could not be checked.
          </p>
        </section>

        {/* three jobs */}
        <section className="grid gap-5 border-t border-line py-10 lg:grid-cols-3">
          {JOBS.map((j) => (
            <div key={j.name} className="ticks flex flex-col border border-line bg-panel/70 p-5">
              <div className="flex items-center gap-2">
                <j.icon size={18} className="text-copper" />
                <h2 className="font-display text-[24px] font-bold uppercase leading-tight tracking-wide text-bone">{j.name}</h2>
              </div>
              <p className="mt-3 text-[13.5px] leading-relaxed text-bone-dim">{j.what}</p>
              <p className="mt-3 border-l-2 border-copper/60 pl-3 text-[12.5px] leading-relaxed text-mute">
                <span className="text-copper">For example: </span>
                {j.example}
              </p>
              <div className="mt-4 flex flex-wrap gap-1.5">
                {j.checks.map((c) => (
                  <Tag key={c}>{c}</Tag>
                ))}
              </div>
              <div className="mt-auto pt-5">
                <Btn variant="primary" onClick={j.go}>
                  {j.cta} →
                </Btn>
              </div>
            </div>
          ))}
        </section>

        {/* the story */}
        <section className="border-t border-line py-12">
          <Eyebrow>An example of what it catches</Eyebrow>
          <h2 className="mt-2 font-display text-[32px] font-extrabold uppercase leading-none tracking-wide text-bone">The loan model that was too good</h2>
          <ol className="mt-6 grid gap-x-8 gap-y-6 md:grid-cols-2 lg:grid-cols-4">
            {STORY.map((st) => (
              <li key={st.n} className="border-l-2 border-line pl-4">
                <span className="font-mono text-[11px] text-copper">{st.n}</span>
                <h3 className="mt-1 font-display text-[19px] font-bold uppercase leading-tight tracking-wide text-bone">{st.title}</h3>
                <p className="mt-1 text-[12.5px] leading-relaxed text-mute">{st.sub}</p>
              </li>
            ))}
          </ol>
          <p className="mt-6 font-mono text-[10.5px] uppercase tracking-[0.1em] text-mute">
            Illustrative example. The numbers in your own audit come from your model and your data.
          </p>
        </section>

        {/* quick try */}
        <section className="border-t border-line py-12">
          <div className="grid items-center gap-6 md:grid-cols-[minmax(0,1fr)_auto]">
            <div>
              <h2 className="font-display text-[28px] font-extrabold uppercase leading-none tracking-wide text-bone">Just want to see it work?</h2>
              <p className="mt-2 max-w-xl text-[13.5px] leading-relaxed text-mute">
                Load a public telecom table (7,043 customers): MLPilot predicts who will cancel, checks the data for leakage and trains on the real backend.
              </p>
            </div>
            <div className="flex flex-wrap gap-3">
              <Btn variant="primary" size="lg" onClick={() => startApp('sample')}>
                ▶ Start with sample data
              </Btn>
              <Btn size="lg" onClick={() => startApp('upload')}>
                Upload your own CSV
              </Btn>
            </div>
          </div>
        </section>

        <footer className="border-t border-line py-8 text-center font-mono text-[10px] uppercase tracking-[0.14em] text-mute">
          Runs on your machine · read-only on your database · the AI sees column names and statistics, never your rows · checks are decided by code, not by the AI
        </footer>
      </main>
    </div>
  );
}
