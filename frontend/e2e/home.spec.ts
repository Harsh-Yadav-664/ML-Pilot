import { expect, test } from '@playwright/test';

/** The home page: three cards, five menu items, none of the old loop/agent wording on the first pages. */
test('home shows three cards and the five menu items without v1 words', async ({ page }) => {
  await page.goto('/#/home');
  await expect(page.getByTestId('home-card')).toHaveCount(3);
  const menu = page.getByRole('navigation', { name: 'Main menu' });
  await expect(menu.getByRole('button')).toHaveText(['Home', 'Check a model', 'Test an AI app', 'Build a model', 'Settings']);
  for (const hash of ['#/home', '#/audit', '#/redteam']) {
    await page.goto(`/${hash}`);
    await expect(page.locator('body')).toBeVisible();
    const text = (await page.locator('body').innerText()).toLowerCase();
    for (const word of ['agent run', 'task spec', 'experiment loop', 'autopilot']) expect(text).not.toContain(word);
  }
});
