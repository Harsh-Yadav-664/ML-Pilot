import { useEffect, useState } from 'react';
import { describeError } from '../api';
import { LLMSetup, LLMSetupRead, LLMTest, getLLM, saveLLM, testLLM } from '../api/setup';
import { Btn, Panel, fieldCls } from '../ui';
import { cn } from '../utils/cn';

const CHOICES: { key: LLMSetup['mode']; label: string; text: string }[] = [
  { key: 'none', label: 'No language model', text: 'Audits, baselines and generated features work without one.' },
  { key: 'local', label: 'Local model', text: 'Ollama on this machine or your network. Free, and prompts stay with you.' },
  { key: 'key', label: 'Your own API key', text: 'The provider bills you directly and receives the prompts.' },
];

const KEY_STATE: Record<NonNullable<LLMSetupRead['key_state']>, string> = {
  encrypted: 'A key is stored, encrypted.',
  until_restart: 'The key is kept in memory until the server stops. Set MLPILOT_SECRET_KEY to store it encrypted.',
  environment: 'The key comes from an environment variable.',
  missing: 'The key is gone since the server restarted. Enter it again.',
};

/** Who answers the LLM calls. A key is sent once to the backend and never comes back. */
export function LLMPanel() {
  const [saved, setSaved] = useState<LLMSetupRead | null>(null);
  const [mode, setMode] = useState<LLMSetup['mode'] | null>(null);
  const [provider, setProvider] = useState('');
  const [model, setModel] = useState('');
  const [url, setUrl] = useState('');
  const [key, setKey] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<LLMTest | null>(null);

  const show = (s: LLMSetupRead) => {
    setSaved(s);
    setMode(s.mode);
    setProvider(s.mode === 'key' ? (s.provider ?? '') : s.providers[0]);
    setModel(s.model ?? '');
    setUrl(s.base_url ?? '');
    setKey('');
  };
  useEffect(() => {
    getLLM()
      .then(show)
      .catch((e) => setError(describeError(e)));
  }, []);

  const save = async () => {
    if (!mode) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      show(
        await saveLLM({
          mode,
          provider: mode === 'key' ? provider : null,
          model: model.trim() || null,
          base_url: mode === 'local' ? url.trim() || null : null,
          api_key: mode === 'key' && key.trim() ? key.trim() : null,
        })
      );
      setResult(await testLLM());
    } catch (e) {
      setError(describeError(e));
    } finally {
      setBusy(false);
    }
  };

  if (!saved) return <Panel className="mt-3 p-5 text-[12px] text-mute">{error ?? 'Loading…'}</Panel>;
  const defaultModel = saved.default_models[mode === 'local' ? 'ollama' : provider] ?? '';

  return (
    <Panel ticks className="mt-3">
      {saved.mode === null && (
        <p className="border-b border-line px-5 py-3 text-[12px] text-mute">
          {saved.from_environment.length > 0
            ? `Set by environment variables: ${saved.from_environment.join(', ')}. A choice here replaces them.`
            : 'Nothing is chosen, so no language model is used.'}
        </p>
      )}
      <div role="radiogroup" aria-label="Language model">
        {CHOICES.map((c) => (
          <button
            key={c.key}
            type="button"
            role="radio"
            aria-checked={mode === c.key}
            disabled={busy}
            onClick={() => {
              setMode(c.key);
              setModel(saved.mode === c.key ? (saved.model ?? '') : '');
              setResult(null);
            }}
            className={cn('flex w-full items-start gap-3 border-b border-line px-5 py-3 text-left', mode === c.key ? 'bg-panel-2' : 'hover:bg-panel-2/50')}
          >
            <span className={cn('mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center border', mode === c.key ? 'border-copper' : 'border-rule')}>
              {mode === c.key && <span className="h-2 w-2 bg-copper" />}
            </span>
            <span>
              <span className="block text-[14px] font-semibold text-bone">{c.label}</span>
              <span className="mt-0.5 block text-[12px] text-mute">{c.text}</span>
            </span>
          </button>
        ))}
      </div>
      <form
        className="space-y-3 p-5"
        onSubmit={(e) => {
          e.preventDefault();
          void save();
        }}
      >
        {mode === 'local' && (
          <label className="block text-[12px] text-bone-dim">
            Ollama address
            <input className={cn(fieldCls, 'mt-1')} value={url} onChange={(e) => setUrl(e.target.value)} placeholder="http://localhost:11434" />
          </label>
        )}
        {mode === 'key' && (
          <>
            <label className="block text-[12px] text-bone-dim">
              Provider
              <select
                className={cn(fieldCls, 'mt-1')}
                value={provider}
                onChange={(e) => {
                  setProvider(e.target.value);
                  setModel('');
                }}
              >
                {saved.providers.map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            </label>
            <label className="block text-[12px] text-bone-dim">
              API key
              <input
                className={cn(fieldCls, 'mt-1')}
                type="password"
                autoComplete="off"
                value={key}
                onChange={(e) => setKey(e.target.value)}
                placeholder={saved.key_state && saved.key_state !== 'missing' && saved.provider === provider ? 'Leave empty to keep the current key' : ''}
              />
            </label>
            {saved.key_state && saved.provider === provider && <p className="text-[12px] text-mute">{KEY_STATE[saved.key_state]}</p>}
          </>
        )}
        {(mode === 'local' || mode === 'key') && (
          <label className="block text-[12px] text-bone-dim">
            Model
            <input className={cn(fieldCls, 'mt-1')} value={model} onChange={(e) => setModel(e.target.value)} placeholder={defaultModel} />
          </label>
        )}
        <Btn type="submit" variant="primary" disabled={busy || !mode}>
          {busy ? 'Saving…' : 'Save and test'}
        </Btn>
        {result && (
          <p role="status" className={cn('text-[12px]', result.ok ? 'text-sage' : 'text-clay')}>
            {result.message}
          </p>
        )}
        {error && (
          <p role="alert" className="text-[12px] text-clay">
            {error}
          </p>
        )}
      </form>
    </Panel>
  );
}
