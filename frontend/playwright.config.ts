import { randomBytes } from 'node:crypto';
import { defineConfig, devices } from '@playwright/test';

/**
 * UI smoke test via `python start.py`: the real backend (offline stub LLM, throwaway SQLite DB) and the real UI.
 * PW_CHROMIUM lets a machine with a preinstalled Chromium skip `playwright install`.
 */
const python = process.env.PYTHON ?? 'python';
const db = `sqlite+aiosqlite:///${process.env.SMOKE_DB ?? '/tmp/mlpilot-smoke.db'}`;
// A throwaway Fernet key (urlsafe base64 of 32 random bytes) so the connect-a-database test can store a typed password.
const secretKey = randomBytes(32).toString('base64').replace(/\+/g, '-').replace(/\//g, '_');

export default defineConfig({
  testDir: 'e2e',
  timeout: 180_000,
  retries: 0,
  reporter: 'list',
  use: {
    baseURL: 'http://localhost:5173',
    trace: 'retain-on-failure',
    launchOptions: process.env.PW_CHROMIUM ? { executablePath: process.env.PW_CHROMIUM } : {},
  },
  // The smoke test expects a fresh database (it watches the first project being created), so it
  // runs first; the other specs share the server and its data and run after it.
  projects: [
    { name: 'smoke', testMatch: /smoke\.spec\.ts/, use: { ...devices['Desktop Chrome'] } },
    {
      name: 'features',
      testMatch: /(connect|privacy|settings|task|editor|run|audit|redteam|home)\.spec\.ts/,
      dependencies: ['smoke'],
      use: { ...devices['Desktop Chrome'] },
    },
  ],
  // The one command a user runs: it creates the access token on first start and hands
  // it to the UI, so the test proves there is no manual token step.
  webServer: {
    command: `${python} start.py`,
    cwd: '..',
    url: 'http://localhost:5173',
    env: {
      DATABASE_URL: db,
      MLPILOT_TOKEN_FILE: process.env.SMOKE_TOKEN_FILE ?? '/tmp/mlpilot-smoke/token',
      MLPILOT_SECRET_KEY: secretKey,
      MLPILOT_HOME: process.env.SMOKE_HOME ?? '/tmp/mlpilot-smoke/home',
      // The password of the read-write demo role, read by the backend through the "password variable" option.
      DEMO_E2E_RW_PASSWORD: process.env.MLPILOT_E2E_PG_RW_PASSWORD ?? '',
    },
    timeout: 120_000,
    reuseExistingServer: false,
  },
});
