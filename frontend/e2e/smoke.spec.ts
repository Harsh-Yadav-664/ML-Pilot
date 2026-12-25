import { expect, test } from '@playwright/test';

/**
 * Load the sample from the landing page and watch the baseline finish, against the real
 * backend. Every API call the page makes must go to the project-scoped /api/v1 routes.
 */
test('sample data loads and the baseline completes through the project API', async ({ page, request }) => {
  const apiCalls: string[] = [];
  // What the page saw, printed when the test fails so that a failure on a CI runner can be
  // diagnosed from the log alone (the Playwright trace is not always retrievable).
  const seen: string[] = [];
  const stamp = () => new Date().toISOString().slice(11, 23);
  page.on('request', (req) => {
    const url = new URL(req.url());
    if (url.port === '8000') {
      apiCalls.push(`${req.method()} ${url.pathname}`);
      seen.push(`${stamp()} -> ${req.method()} ${url.pathname}`);
    }
  });
  page.on('response', (res) => {
    const url = new URL(res.url());
    if (url.port === '8000') seen.push(`${stamp()} <- ${res.status()} ${res.request().method()} ${url.pathname}`);
  });
  page.on('requestfailed', (req) =>
    seen.push(`${stamp()} FAILED ${req.method()} ${req.url()} ${req.failure()?.errorText}`),
  );
  page.on('console', (msg) => {
    if (['error', 'warning'].includes(msg.type())) seen.push(`${stamp()} console.${msg.type()}: ${msg.text()}`);
  });
  page.on('pageerror', (err) => seen.push(`${stamp()} pageerror: ${err.message}`));

  try {
    // start.py starts the backend next to the UI; wait until it answers.
    const backend = 'http://127.0.0.1:8000';
    await expect.poll(async () => (await request.get(`${backend}/health`).catch(() => null))?.status(), {
      timeout: 120_000,
    }).toBe(200);
    // The API itself refuses a caller without the token; the UI below has it.
    expect((await request.get(`${backend}/api/v1/projects/`)).status()).toBe(401);

    await page.goto('/');
    await page.getByRole('button', { name: 'Build a model' }).first().click();
  await page.getByRole('button', { name: 'Try the sample table' }).click();

    // Real numbers from the stored data version, with its short hash.
    await expect(page.getByText(/Loaded telecom_churn\.csv \(data version [0-9a-f]{12}\): 7,043 rows, 21 columns/)).toBeVisible({
      timeout: 60_000,
    });
    // The baseline queued on load reaches a final status and becomes the champion.
    await expect(page.getByText(/holds the lead/).first()).toBeVisible({ timeout: 150_000 });

    expect(apiCalls.length).toBeGreaterThan(3);
    const outside = apiCalls.filter((c) => !/ \/api\/v1\/projects(\/|$)/.test(c));
    expect(outside, `calls outside /api/v1/projects: ${outside.join(', ')}`).toEqual([]);
    expect(apiCalls).toContain('POST /api/v1/projects/');
    expect(apiCalls.some((c) => /^POST \/api\/v1\/projects\/[^/]+\/datasets\/sample$/.test(c))).toBe(true);
    expect(apiCalls.some((c) => /^POST \/api\/v1\/projects\/[^/]+\/experiments\/baseline$/.test(c))).toBe(true);
  } catch (error) {
    const text = await page
      .locator('body')
      .innerText({ timeout: 2_000 })
      .catch(() => '(page not readable)');
    console.log(`\n--- page activity ---\n${seen.join('\n')}\n--- page text ---\n${text.slice(0, 1500)}\n--- end ---`);
    throw error;
  }
});

test('CSV training starts with the chosen target and keeps results separate', async ({page}) => {
  const rows = Array.from({length: 240}, (_, i) => [i, i%7, i%2, Number(i%3 === 0)].join(','));
  await page.goto('/#/build');
  await page.getByRole('button', {name: 'Upload a CSV'}).click();
  const dialog = page.getByRole('dialog');
  await dialog.locator('input[type=file]').setInputFiles({ name: 'outcomes.csv', mimeType: 'text/csv',
    buffer: Buffer.from(['index,group,renewed,cancelled', ...rows].join('\n')) });
  const train = dialog.getByRole('button', {name:'Open and train baseline'});
  await expect(train).toBeDisabled({timeout: 30000});
  await dialog.getByLabel('Outcome column').selectOption('renewed');
  const submitted: string[] = [];
  page.on('request', r => {
    if (r.url().endsWith('/experiments/baseline')) submitted.push(r.postDataJSON().target_column);
  });
  await train.click();
  const current = page.getByText(/holds the lead/).first();
  await expect(current).toBeVisible({timeout: 90000});
  await page.getByRole('button',{name:'Columns',exact:true}).click();
  await expect(page.getByRole('row').filter({hasText:'renewed'})).toContainText('target');
  await page.getByRole('button',{name:'Dashboard',exact:true}).click();
  for (const target of ['cancelled', 'renewed']) {
    await page.getByLabel('Predict', {exact:true}).selectOption(target);
    await page.getByRole('button',{name:'Load or train'}).click();
    await expect(page.getByLabel('Predict', {exact:true})).toHaveValue(target);
    await expect(current).toBeVisible({timeout:90000});
    await expect(page.getByRole('button',{name:/Inspect experiments/})).toContainText('(1)');
  }
  expect(submitted).toEqual(['renewed', 'cancelled']);
});

test('the file builder explains scores, filters columns, exports and opens its assistant', async ({page}) => {
  await page.goto('/#/build');
  const button = (name:string) => page.getByRole('button', {name, exact:true});
  await button('Try the sample table').click();
  await expect(page.getByText(/holds the lead/).first()).toBeVisible({timeout:90000});
  await expect(page.getByText('Balance of precision and recall')).toBeVisible();
  const result = page.waitForEvent('download', {timeout:30000});
  await button('Training script').click();
  expect((await result).suggestedFilename()).toMatch(/\.py$/);
  await button('Columns').click();
  await page.getByLabel('Filter columns').fill('Churn');
  await expect(page.getByRole('row').filter({hasText:'Churn'})).toContainText('target');
  await button('Experiments').click();
  await page.getByLabel('Filter by status').selectOption('completed');
  await page.getByRole('button',{name:/Random Forest/}).first().click();
  await expect(button('script')).toBeVisible();
  await button('Show lineage').click();
  await expect(button('Show results')).toBeVisible();
  await button('Show results').click();
  for (const width of [320,768,1366]) {
    await page.setViewportSize({width,height:900});
    for (const tab of ['Dashboard','Columns','Experiments']) {
      await button(tab).click();
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    }
  }
  await button('Assistant').click();
  await expect(page.getByLabel('Ask about these runs')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
});
