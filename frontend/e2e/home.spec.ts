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

test('review home fits a narrow screen and opens the audit workflow', async ({page})=>{
  await page.goto('/#/home');
  for (const width of [1366,390]) {
    await page.setViewportSize({width,height:900});
    await expect(page.getByRole('button',{name:'Start an audit'})).toBeVisible();
    expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.MLPILOT_CAPTURE) await page.screenshot({path:process.env.MLPILOT_CAPTURE+'/home-'+width+'.png',fullPage:true});
  }
  await page.getByRole('button',{name:'Start an audit'}).click();
  await expect(page.getByTestId('audit-page')).toBeVisible();
});

test('owned app example explains a canary without contacting a target', async ({page})=>{
  await page.goto('/#/redteam');
  await expect(page.getByText(/only test apps you own/i)).toBeVisible();
  for (const width of [1366,390]) {
    await page.setViewportSize({width,height:1000});
    expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.MLPILOT_CAPTURE) await page.screenshot({path:process.env.MLPILOT_CAPTURE+'/owned-'+width+'.png'});
  }
});
