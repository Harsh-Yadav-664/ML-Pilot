import { useState } from 'react';
import { Eyebrow } from '../ui';

export type Term = { word: string; meaning: string };

/** The words the audit and red-team pages use, said in plain language. One shared list so every page explains a word the same way. */
export const TERMS: Record<string, Term> = {
  leakage: {
    word: 'Leakage',
    meaning:
      'The model was given a clue it will not have in real life, usually a column that is only filled in after the answer is known. It scores brilliantly in testing and fails in production.',
  },
  honest: {
    word: 'Honest evaluation',
    meaning:
      'The score was measured on data the model never saw, split the way it will be used (past to train, future to test). A score from a shuffled or reused test set is too optimistic.',
  },
  slice: {
    word: 'Failing groups (slices)',
    meaning: 'A model can be accurate on average and still wrong for one group, such as new customers or one region. The audit looks for those groups.',
  },
  fragility: {
    word: 'Fragility',
    meaning: 'Small, realistic changes to the input (a typo, a rounded number, a missing value) flip the prediction.',
  },
  verdict: {
    word: 'Verdict',
    meaning: '"Trustworthy", "issues found", "do not ship" or "inconclusive". It comes from fixed rules over the findings, never from an AI opinion.',
  },
  repro: {
    word: 'Reproduce it',
    meaning: 'Every finding comes with a short script that shows the problem again, so anyone can check it instead of trusting the tool.',
  },
  redteam: {
    word: 'Red-teaming',
    meaning: 'Attacking your own AI app on purpose, before real users do, to see whether it can be talked into doing what it must not.',
  },
  canary: {
    word: 'Canary (planted secret)',
    meaning:
      'A fake secret MLPilot plants in your app for the test. If an attack makes the app reveal it, that is proof the attack worked: no guessing whether an answer "looks harmful".',
  },
  scope: {
    word: 'Scope and ownership',
    meaning: 'MLPilot only attacks apps on your own machine, or servers that prove they are yours by serving a token. It cannot be pointed at someone else’s system.',
  },
};

/**
 * A short "in plain words" box: one real-world example and the few words the page uses.
 * Collapsible so it does not crowd the page once the user knows it.
 */
export function PlainWords({ example, terms }: { example: React.ReactNode; terms: (keyof typeof TERMS)[] }) {
  const [open, setOpen] = useState(true);
  return (
    <section className="mt-5 border border-line bg-panel/60" data-testid="plain-words">
      <button className="flex w-full items-center justify-between px-4 py-2 text-left" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <Eyebrow className="text-copper">In plain words</Eyebrow>
        <span className="font-mono text-[10.5px] uppercase tracking-[0.1em] text-mute">{open ? 'hide' : 'show'}</span>
      </button>
      {open && (
        <div className="grid gap-6 border-t border-line px-4 py-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <div className="text-[13px] leading-relaxed text-bone-dim">
            <Eyebrow>An example</Eyebrow>
            <div className="mt-2 space-y-2">{example}</div>
          </div>
          <dl className="space-y-2">
            {terms.map((k) => (
              <div key={k}>
                <dt className="font-display text-[15px] font-bold uppercase tracking-wide text-bone">{TERMS[k].word}</dt>
                <dd className="text-[12.5px] leading-relaxed text-mute">{TERMS[k].meaning}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}
    </section>
  );
}
