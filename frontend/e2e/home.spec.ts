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
  for (const width of [1366,1024,768,390,320]) {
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
  for (const width of [1366,1024,768,390,320]) {
    await page.setViewportSize({width,height:1000});
    expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.MLPILOT_CAPTURE) await page.screenshot({path:process.env.MLPILOT_CAPTURE+'/owned-'+width+'.png'});
  }
});

test('first-time users can read the guide and choose sample or personal data', async ({ page }) => {
  for (const width of [320, 768, 1440]) {
    await page.setViewportSize({ width, height: 800 });
    await page.goto('/#/home');
    await page.getByRole('button', { name: 'Quick guide' }).click();
    await expect(page.getByRole('dialog')).toContainText('Label column');
    await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog')).toHaveCount(0);
    await page.getByRole('button', { name: 'Try an example' }).click();
    await expect(page.getByRole('button', { name: 'Review bank model' })).toBeInViewport();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.goto('/#/home');
    await page.getByRole('button', { name: 'Start an audit' }).click();
    await expect(page.getByLabel('Data file', { exact: true })).toBeInViewport();
    await expect(page.getByTestId('audit-required')).toContainText('label column');
    await expect(page.getByRole('button', { name: 'Run audit' })).toBeDisabled();
  }
});

test('mobile navigation opens, closes with Escape and reaches every workspace', async ({page}) => {
  await page.setViewportSize({width: 360, height: 780});
  await page.goto('/#/home');
  const menu = page.getByRole('navigation', {name: 'Main menu'});
  const toggle = page.getByRole('button', {name: 'Toggle navigation'});
  await toggle.click();
  await expect(menu).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(toggle).toBeFocused();
  for (const name of ['Build a model', 'Settings', 'Test an AI app', 'Check a model', 'Home']) {
    await toggle.click();
    await menu.getByRole('button', {name}).click();
    await expect(menu).toBeHidden();
    await expect(page).toHaveTitle(name + ' · MLPilot');
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
  }
});

test('guides follow the current task, including the database builder', async ({page}) => {
  await page.setViewportSize({width: 320, height: 800});
  for (const [route,title] of [['connect','Build your first model'],['tasks','Build your first model'],['settings','Control your data'],['redteam','Understand the test report']]) {
    await page.goto('/#/' + route);
    await page.getByRole('button', {name: 'Quick guide'}).click();
    await expect(page.getByRole('dialog', {name:title})).toBeVisible();
    await page.getByRole('button', {name: 'Close guide'}).click();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
  }
});
