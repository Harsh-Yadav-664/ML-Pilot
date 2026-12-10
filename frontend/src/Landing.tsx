import { ShieldAlert, ShieldCheck, Wrench } from 'lucide-react';
import { Btn, Eyebrow } from './ui';
import { PageFrame } from './components/PageFrame';
import { goAudit, goBuild, goRedTeam } from './route';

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
    name: 'Check a model',
    what: 'You already have a model, built anywhere. MLPilot checks whether its score can be trusted before it goes live.',
    example: 'A bank checks its credit-scoring model before a regulator does. An insurer checks a claims-fraud model before it starts rejecting claims.',
    cta: 'Check a model',
    go: goAudit,
  },
  {
    icon: Wrench,
    name: 'Build a model',
    what: 'You have data and a question, such as "which customers will cancel next month?". MLPilot builds the model and only hands it over if it passes its own audit.',
    example: 'A subscription business connects its database read-only and gets a cancellation-risk list, the SQL behind it and a model file it can keep.',
    cta: 'Build a model',
    go: goBuild,
  },
  {
    icon: ShieldAlert,
    name: 'Test an AI app',
    what: 'You built a chatbot or AI agent. MLPilot attacks it, the way a malicious user would, to see whether it leaks what it must not.',
    example: 'A shop checks whether its support bot can be tricked into revealing another customer’s order or an internal discount code.',
    cta: 'Test an AI app',
    go: goRedTeam,
  },
];

export function Landing() {
  return (
    <PageFrame active="home">
      <main className="mx-auto max-w-[1100px] px-6">
        <section className="py-12">
          <Eyebrow className="text-copper">What do you want to check?</Eyebrow>
          <h1 className="mt-4 max-w-4xl font-display text-[clamp(36px,4.5vw,64px)] font-extrabold uppercase leading-[0.95] text-bone">
            Find out if your model is wrong <span className="text-copper-2">before your customers do.</span>
          </h1>
          <p className="mt-5 max-w-2xl text-[15px] leading-relaxed text-mute">
            Many models look excellent in testing and fail in real use. MLPilot checks a model, shows every problem with proof you can rerun, and says plainly when
            something could not be checked.
          </p>
        </section>

        <section className="grid gap-5 border-t border-line py-10 lg:grid-cols-3" data-testid="home-cards">
          {JOBS.map((j) => (
            <div key={j.name} data-testid="home-card" className="ticks flex flex-col border border-line bg-panel/70 p-5">
              <div className="flex items-center gap-2">
                <j.icon size={18} className="text-copper" />
                <h2 className="font-display text-[24px] font-bold uppercase leading-tight tracking-wide text-bone">{j.name}</h2>
              </div>
              <p className="mt-3 text-[13.5px] leading-relaxed text-bone-dim">{j.what}</p>
              <p className="mt-3 border-l-2 border-copper/60 pl-3 text-[12.5px] leading-relaxed text-mute">
                <span className="text-copper">For example: </span>
                {j.example}
              </p>
              <div className="mt-auto pt-5">
                <Btn variant="primary" onClick={j.go}>
                  {j.cta} →
                </Btn>
              </div>
            </div>
          ))}
        </section>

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

        <footer className="border-t border-line py-8 text-center font-mono text-[10px] uppercase tracking-[0.14em] text-mute">
          Runs on your machine · read-only on your database · checks are decided by code, not by the AI
        </footer>
      </main>
    </PageFrame>
  );
}
