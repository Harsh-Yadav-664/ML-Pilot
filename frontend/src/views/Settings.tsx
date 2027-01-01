import { Eyebrow, Panel, SectionHead } from '../ui';
import { LLMPanel } from '../components/LLMPanel';
import { ModeControl } from '../components/ModeControl';
import { PrivacyPanel } from '../components/PrivacyPanel';
import { PromptLog } from './PromptLog';

export function Settings() {
  return (
    <div className="fade-up mx-auto max-w-[720px] space-y-8 p-6">
      <div>
        <Eyebrow className="text-copper">Workspace</Eyebrow>
        <h1 className="mt-1 font-display text-[44px] font-extrabold uppercase leading-none tracking-wide text-bone">Settings</h1>
        <p className="mt-2 text-[13px] text-mute">Choose what MLPilot may do by itself, which language model it uses and what that model sees.</p>
      </div>

      <div>
        <SectionHead n="01" title="How much runs by itself" />
        <Panel ticks className="mt-3 p-5">
          <ModeControl />
        </Panel>
      </div>

      <div>
        <SectionHead n="02" title="Language model" />
        <LLMPanel />
      </div>

      <div>
        <SectionHead n="03" title="What the LLM sees" />
        <PrivacyPanel />
      </div>

      <div>
        <SectionHead n="04" title="Prompt log" />
        <PromptLog />
      </div>
    </div>
  );
}
