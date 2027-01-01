import { expect, test } from '@playwright/test';

/**
 * Settings are the backend's: the mode (#202) and the language model (#214) survive a reload, the mode shows
 * where a run starts, and a typed API key is never sent back. Runs against `python start.py`.
 */
const settings = (page: import('@playwright/test').Page) => page.getByRole('button', { name: /Settings/ }).first().click();

test('the mode and the language model are saved, and the key is never shown again', async ({ page, request }, info) => {
  await expect.poll(async () => (await request.get('http://127.0.0.1:8000/health').catch(() => null))?.status(), { timeout: 120_000 }).toBe(200);
  await page.goto('/');
  await page.getByRole('button', { name: 'Build a model' }).first().click();
  await page.getByRole('button', { name: 'Try the sample table' }).click();
  await expect(page.getByText(/Loaded telecom_churn\.csv/)).toBeVisible({ timeout: 60_000 });

  await settings(page);
  const mode = page.getByRole('radiogroup', { name: 'Mode' }).first();
  await expect(mode.getByRole('radio', { name: 'Auto' })).toHaveAttribute('aria-checked', 'true');
  await mode.getByRole('radio', { name: 'Guided' }).click();
  await expect(mode.getByRole('radio', { name: 'Guided' })).toHaveAttribute('aria-checked', 'true');

  // A key: saved by the backend, tested (this host is not reachable from CI), and not in any later response.
  const key = 'sk-test-not-a-real-key-5d1f';
  const bodies: string[] = [];
  page.on('response', async (r) => {
    if (r.url().includes('/api/v1/')) bodies.push(await r.text().catch(() => ''));
  });
  await page.getByRole('radio', { name: /Your own API key/ }).click();
  await page.getByLabel('Provider').selectOption('groq');
  await page.getByLabel('API key', { exact: true }).fill(key);
  await page.getByRole('button', { name: 'Save and test' }).click();
  await expect(page.getByText('A key is stored, encrypted.')).toBeVisible();
  await expect(page.getByRole('status').filter({ hasText: 'groq' })).toBeVisible({ timeout: 60_000 });
  await expect(page.getByLabel('API key', { exact: true })).toHaveValue('');

  await page.reload();
  await settings(page);
  await expect(page.getByRole('radio', { name: 'Guided' }).first()).toHaveAttribute('aria-checked', 'true');
  await expect(page.getByText('A key is stored, encrypted.')).toBeVisible();
  expect(bodies.length).toBeGreaterThan(0);
  expect(bodies.join('')).not.toContain(key);
  await page.screenshot({ path: info.outputPath('settings.png'), fullPage: true });

  // Back to no model and auto, so the other specs start from the defaults.
  await page.getByRole('radio', { name: /No language model/ }).click();
  await page.getByRole('button', { name: 'Save and test' }).click();
  await expect(page.getByText(/No language model is used/)).toBeVisible();
  await page.getByRole('radio', { name: 'Auto' }).first().click();
  await expect(page.getByRole('radio', { name: 'Auto' }).first()).toHaveAttribute('aria-checked', 'true');
});
