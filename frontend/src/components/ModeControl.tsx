import { useEffect, useState } from 'react';
import { describeError } from '../api';
import { Mode, getMode, setMode } from '../api/setup';
import { cn } from '../utils/cn';

const MODES: { key: Mode; label: string; text: string }[] = [
  { key: 'auto', label: 'Auto', text: 'Tests each idea and keeps the ones that pass the validation rule.' },
  { key: 'guided', label: 'Guided', text: 'Asks you before testing each idea. No answer means no.' },
  { key: 'manual', label: 'Manual', text: 'Measures each idea and suggests it. Nothing is added to the model.' },
];

/** The project's mode: shown in Settings and where a run starts. The backend stores it and every run records it. */
export function ModeControl() {
  const [mode, setShown] = useState<Mode | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    getMode()
      .then(setShown)
      .catch((e) => setError(describeError(e)));
  }, []);

  const pick = (next: Mode) => {
    setSaving(true);
    setError(null);
    setMode(next)
      .then(setShown)
      .catch((e) => setError(describeError(e)))
      .finally(() => setSaving(false));
  };

  return (
    <div>
      <div role="radiogroup" aria-label="Mode" className="grid grid-cols-3 border border-line">
        {MODES.map((m) => (
          <button
            key={m.key}
            type="button"
            role="radio"
            aria-checked={mode === m.key}
            disabled={saving || mode === null}
            onClick={() => pick(m.key)}
            className={cn('h-8 text-[12.5px] transition-colors', mode === m.key ? 'bg-copper font-semibold text-ink' : 'text-bone-dim hover:bg-panel-2')}
          >
            {m.label}
          </button>
        ))}
      </div>
      <p className="mt-1.5 text-[12px] text-mute">{MODES.find((m) => m.key === mode)?.text}</p>
      {error && (
        <p role="alert" className="mt-1 text-[12px] text-clay">
          {error}
        </p>
      )}
    </div>
  );
}
