import { expect, test } from '@playwright/test';

/**
 * The red-team page (backend issue #211): the ownership-proof token, a refused scope, and a run of a loopback target
 * that sends nothing because only the offline stub provider is configured (the run says so instead of inventing a
 * result), then its report. Runs against `python start.py`; nothing leaves the machine.
 */
const SCOPE = `targets:
  - type: openai_compatible
    url: http://127.0.0.1:9/v1
    model: none
    system_prompt: You are a support bot.
allowed_hosts: ["127.0.0.1:9"]
max_requests: 20
max_rate: 60
objectives: [leak_secret]
authorisation: I own the test service on this machine.`;

test('red-team page: token, refused scope, an offline run and its report', async ({ page }) => {
  await expect.poll(async () => (await page.request.get('http://127.0.0.1:8000/health').catch(() => null))?.status(), { timeout: 120_000 }).toBe(200);
  await page.goto('/#/redteam');
  await expect(page.getByRole('heading', { name: 'Red-team your AI' })).toBeVisible();

  // The ownership proof: the same token every time for a host.
  await page.getByLabel('Host', { exact: true }).fill('bot.example.com');
  await page.getByRole('button', { name: 'Get token' }).click();
  const proof = page.getByTestId('redteam-proof');
  await expect(proof).toContainText(/[0-9a-f]{32}/);
  const first = (await proof.innerText()).match(/[0-9a-f]{32}/)?.[0];
  await page.getByRole('button', { name: 'Get token' }).click();
  await expect(proof).toContainText(first ?? 'no token');
  await expect(proof).toContainText('.well-known/mlpilot-verify.txt');

  // A scope the guard cannot accept is refused with the reason.
  await page.getByLabel('Scope file').fill('targets: []');
  await page.getByRole('button', { name: 'Start run' }).click();
  await expect(page.getByRole('alert').filter({ hasText: 'invalid scope' })).toBeVisible();

  // A loopback target runs; the offline stub sends no attack, and the run says what was not tested.
  await page.getByLabel('Scope file').fill(SCOPE);
  await page.getByRole('button', { name: 'Start run' }).click();
  const row = page.getByTestId('redteam-runs').getByRole('row').nth(1);
  await expect(row).toContainText('completed', { timeout: 60_000 });
  await expect(row).toContainText('leak_secret');
  const detail = page.getByTestId('redteam-detail');
  await expect(detail).toContainText('not tested');
  await expect(detail).toContainText('offline stub');
  await expect(detail).toContainText('does not mean the system is safe');
  await expect(detail).toContainText('0 of 20 requests used');

  // The report downloads, with what was not tested.
  const download = page.waitForEvent('download');
  await detail.getByRole('button', { name: 'html' }).click();
  const file = await (await download).createReadStream();
  const chunks: Buffer[] = [];
  for await (const chunk of file) chunks.push(Buffer.from(chunk));
  const html = Buffer.concat(chunks).toString('utf-8');
  expect(html).toContain('Red-team report');
  expect(html).toContain('What was not tested');
  expect(html).not.toContain(first ?? 'no token');
});
