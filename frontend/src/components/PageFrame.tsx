import { Home, Settings, ShieldAlert, ShieldCheck, Wrench } from 'lucide-react';
import { cn } from '../utils/cn';
import { goAudit, goBuild, goHome, goRedTeam, goSettings, type Route } from '../route';

export type MenuKey = 'home' | 'audit' | 'redteam' | 'build' | 'settings';

/** The whole menu: five items, plain names. */
export const MENU: { key: MenuKey; label: string; icon: typeof Home; go: () => void }[] = [
  { key: 'home', label: 'Home', icon: Home, go: goHome },
  { key: 'audit', label: 'Check a model', icon: ShieldCheck, go: goAudit },
  { key: 'redteam', label: 'Test an AI app', icon: ShieldAlert, go: goRedTeam },
  { key: 'build', label: 'Build a model', icon: Wrench, go: goBuild },
  { key: 'settings', label: 'Settings', icon: Settings, go: goSettings },
];

/** Which menu item a page belongs under. */
export const menuFor = (r: Route): MenuKey => (r === 'audit' || r === 'redteam' || r === 'settings' || r === 'build' ? r : r === 'connect' || r === 'tasks' || r === 'run' ? 'build' : 'home');

/** Left menu plus the page. On narrow screens the menu becomes a bar across the top. */
export function PageFrame({ active, children }: { active: MenuKey; children: React.ReactNode }) {
  return (
    <div className="review-frame relative flex min-h-screen flex-col text-bone md:flex-row">
      <div className="guides" aria-hidden />
      <nav aria-label="Main menu" className="z-10 flex shrink-0 gap-1 overflow-x-auto border-b border-line bg-ink p-2 md:w-56 md:flex-col md:border-b-0 md:border-r md:p-3">
        <span className="brand hidden px-3 pb-4 pt-1 font-display text-[20px] font-extrabold tracking-wide text-bone md:block"><span aria-hidden="true">◩</span> MLPilot</span>
        {MENU.map((m) => {
          const Icon = m.icon;
          const on = m.key === active;
          return (
            <button
              key={m.key}
              onClick={m.go}
              aria-current={on ? 'page' : undefined}
              className={cn(
                'flex rounded-lg shrink-0 items-center gap-2.5 whitespace-nowrap px-3 py-2 text-left text-[13px] transition-colors',
                on ? 'bg-panel-2 text-copper-2' : 'text-mute hover:bg-panel hover:text-bone'
              )}
            >
              <Icon className="h-[16px] w-[16px]" strokeWidth={1.6} />
              {m.label}
            </button>
          );
        })}
      </nav>
      <div className="relative min-w-0 flex-1 overflow-y-auto">{children}</div>
    </div>
  );
}
