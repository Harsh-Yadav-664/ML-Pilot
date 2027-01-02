import { execFileSync } from 'node:child_process';
import { expect, test } from '@playwright/test';

/**
 * Model audit page: upload a table that holds a copy of the label next to a prediction column, run
 * the audit and see the critical finding the leakage check proves. Runs against `python start.py`.
 */
function fixtureCsv(): string {
  // Deterministic rows: the label is a function of a and b; `leak` is a copy of the label.
  const lines = ['a,b,y,leak,score'];
  for (let i = 0; i < 300; i++) {
    const a = Math.sin(i * 12.9898) * 10;
    const b = Math.cos(i * 78.233) * 10;
    const y = a + 0.5 * b + Math.sin(i * 3.1) * 4 > 0 ? 1 : 0;
    const score = 1 / (1 + Math.exp(-(a + 0.5 * b) / 4));
    lines.push(`${a.toFixed(4)},${b.toFixed(4)},${y},${y},${score.toFixed(4)}`);
  }
  return lines.join('\n');
}

test('the audit page runs an audit and shows a critical finding with its repro', async ({ page, request }) => {
  await expect
    .poll(async () => (await request.get('http://127.0.0.1:8000/health').catch(() => null))?.status(), { timeout: 120_000 })
    .toBe(200);
  await page.goto('/#/audit');
  await expect(page.getByRole('heading', { name: 'Check a model', exact: true })).toBeVisible();
  await expect(page.getByText('No audit has been run in this project yet.')).toBeVisible({ timeout: 30_000 });

  await page.getByLabel('Data file', { exact: true }).setInputFiles({ name: 'scored.csv', mimeType: 'text/csv', buffer: Buffer.from(fixtureCsv()) });
  await page.getByLabel('Label column').fill('y');
  await page.getByLabel('Prediction column(s)').fill('score');
  await page.getByLabel('Claimed metric').fill('auc=0.99');
  await page.getByRole('button', { name: 'Run audit' }).click();

  await expect(page.getByTestId('audit-result')).toBeVisible({ timeout: 120_000 });
  await expect(page.getByTestId('audit-verdict')).toHaveText('Do not ship');
  const critical = page.getByTestId('finding-critical').first();
  await expect(critical).toBeVisible();
  await expect(critical).toContainText('leak');
  await critical.getByText('Show proof').click();
  await expect(critical.locator('pre').first()).not.toBeEmpty();
  await expect(page.getByText('Not available').first()).toBeVisible();
  await expect(page.getByRole('button', { name: 'Download report (HTML)' })).toBeVisible();

  // The run is listed afterwards.
  await expect(page.getByRole('button', { name: /scored\.csv/ })).toBeVisible();
});

test('a pickle model is refused with the reason', async ({ page, request }) => {
  await expect
    .poll(async () => (await request.get('http://127.0.0.1:8000/health').catch(() => null))?.status(), { timeout: 120_000 })
    .toBe(200);
  await page.goto('/#/audit');
  await page.getByLabel('Data file', { exact: true }).setInputFiles({ name: 'scored.csv', mimeType: 'text/csv', buffer: Buffer.from(fixtureCsv()) });
  await page.getByLabel('Label column').fill('y');
  await page.getByLabel('What the audit looks at').selectOption('model');
  await expect(page.getByText(/Pickle and joblib files are refused/)).toBeVisible();
  await page.getByLabel('Model file').setInputFiles({ name: 'm.joblib', mimeType: 'application/octet-stream', buffer: Buffer.from('x') });
  await page.getByLabel('Model input columns').fill('a,b');
  await page.getByRole('button', { name: 'Run audit' }).click();
  await expect(page.getByRole('alert').filter({ hasText: 'arbitrary code' })).toBeVisible();
});

test('one-click synthetic review and comparison use the audit API', async ({page})=>{
  await page.goto('/#/audit');
  const demo = page.getByRole('button',{name:'Try with sample'});
  for (let i=0;i<2;i++) {
    await demo.click();
    await expect(page.getByTestId('audit-verdict')).toHaveText('Do not ship',{timeout:90000});
    await expect(page.getByTestId('finding-critical').first()).toContainText('Why this matters');
    await expect(page.getByRole('button',{name:/synthetic-demo.csv/})).toHaveCount(i+1);
  }
  await page.getByLabel('Compare with a saved report').selectOption({index:1});
  await expect(page.getByTestId('comparison')).toContainText('difference 0.0000');
  for (const width of [1366,390]) {
    await page.setViewportSize({width,height:900});
    await expect(page.getByTestId('audit-verdict')).toBeVisible();
    if (process.env.MLPILOT_CAPTURE) await page.screenshot({path:process.env.MLPILOT_CAPTURE+'/review-'+width+'.png'});
  }
});

test('timing rules follow the model inputs and survive the audit job', async ({ page }) => {
  await page.goto('/#/audit');
  await page.getByLabel('Data file', { exact: true }).setInputFiles({
    name: 'timing.csv', mimeType: 'text/csv', buffer: Buffer.from(fixtureCsv()),
  });
  await page.getByLabel('Label column').fill('y');
  await page.getByLabel('Prediction column(s)').fill('score');
  await page.getByLabel('Check when inputs became available').check();
  await page.getByLabel('Model input columns').fill('a,b');
  const run = page.getByRole('button', { name: 'Run audit' });
  await expect(run).toBeDisabled();
  await page.getByLabel('Timing for a', { exact: true }).selectOption('before');
  await page.getByLabel('Timing for b', { exact: true }).selectOption('@');
  await expect(run).toBeDisabled();
  await page.getByLabel('Timing for b', { exact: true }).selectOption('after');
  await page.setViewportSize({ width: 390, height: 860 });
  await expect(run).toBeEnabled();
  await run.click();
  await expect(page.getByText('Input arrives too late: b', {exact: true})).toBeVisible({timeout: 90000});
  await expect(page.getByText('a=before,b=after', {exact: true})).toBeVisible();
  await page.getByText('Preview decision brief', {exact:true}).click();
  await expect(page.getByTestId('decision-brief')).toContainText('Measured score unavailable');
});

test('public bank example distinguishes a reproducible score from an available input', async ({ page }) => {
  await page.goto('/#/audit');
  await page.getByLabel('Show investigation steps').check();
  await page.getByRole('button', { name: 'Review bank model' }).click();
  await expect(page.getByRole('button',{name:'Cancel audit'})).toBeVisible();
  await expect(page.getByTestId('audit-verdict')).toHaveText('Do not ship', {timeout: 120000});
  await expect(page.getByText('Input arrives too late: duration', { exact: true })).toBeVisible();
  await expect(page.getByTestId('investigation')).toContainText('Stopped at a critical finding');
  await expect(page.getByTestId('investigation')).toContainText('Check when inputs arrived');
  await page.getByLabel('Show investigation steps').uncheck();
  await expect(page.getByTestId('audit-result')).toContainText('0.7728');
  await expect(page.getByTestId('audit-result')).toContainText('9043 rows');
  await expect(page.getByTestId('audit-result')).toContainText('ROC AUC measures');
  await page.getByRole('link', {name: /See evidence/}).click();
  await expect(page.locator('#findings')).toBeFocused();
  await expect(page.getByTestId('finding-critical').first()).toBeInViewport();
  await page.getByText('Preview decision brief', {exact:true}).click();
  const brief = page.getByTestId('decision-brief');
  await expect(brief).toContainText('Confirm when inputs arrive');
  await expect(brief).toContainText('Measured ROC AUC 0.7728');
  await expect(brief).not.toContainText('duration');
  for (const width of [1366,390]) {
    await page.setViewportSize({width,height:1000});
    expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.MLPILOT_CAPTURE) await page.screenshot({path:process.env.MLPILOT_CAPTURE+'/bank-'+width+'.png'});
  }
  await page.getByRole('button', { name: 'Review pre-call model' }).click();
  await expect(page.getByTestId('audit-result')).toContainText('0.4751', {timeout: 120000});
  await expect(brief).not.toBeVisible();
  await expect(page.getByTestId('audit-result')).toContainText('No late inputs under the supplied rules.');
  await expect(page.getByText('Input arrives too late: duration', {exact: true})).toHaveCount(0);
  await page.getByLabel('Compare with a saved report').selectOption({index:1});
  await expect(page.getByTestId('comparison')).toContainText('Score difference withheld');
});

test('opt-in investigation replays, exports and reopens without replacing the full verdict', async ({page})=>{
  await page.goto('/#/audit');
  await page.getByLabel('Data file', {exact:true}).setInputFiles({name:'verify.csv',mimeType:'text/csv',buffer:Buffer.from(fixtureCsv())});
  await page.getByLabel('Label column').fill('y');
  await page.getByLabel('Prediction column(s)').fill('score');
  await page.getByLabel('Investigation budget').selectOption('1');
  await expect(page.getByRole('button',{name:'Run audit'})).toBeDisabled();
  await page.getByLabel('Claimed metric').fill('auc=0.99');
  await page.getByRole('button',{name:'Run audit'}).click();
  const trace=page.getByTestId('investigation');
  await expect(trace).toContainText('Tool budget exhausted.',{timeout:90000});
  await expect(page.getByTestId('audit-verdict')).toHaveText('Do not ship');
  await expect(trace).toContainText('2 executions');
  const download=page.waitForEvent('download');
  await trace.getByRole('button',{name:'Save steps (JSON)'}).click();
  const file=await download;
  const { readFile }=await import("node:fs/promises");
  const data=JSON.parse(await readFile(await file.path(),"utf8"));
  expect(data.trace[0].proof_sha256).toMatch(/^[a-f0-9]{64}$/);
  expect(data.trace[0].observations).toBeUndefined();
  await page.reload();
  await page.getByRole('button',{name:/verify\.csv/}).first().click();
  await expect(trace).toContainText('Tool budget exhausted.');
  await page.setViewportSize({width:390,height:960});
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test('decision brief saves only the preview and excludes free-form evidence', async ({page}) => {
  await page.goto('/#/audit');
  const csv = fixtureCsv().replace('leak', 'private_client_code').replace('score', 'private_probability');
  await page.getByLabel('Data file', {exact:true}).setInputFiles({
    name:'private_list.csv',mimeType:'text/csv',buffer:Buffer.from(csv)
  });
  await page.getByLabel('Label column').fill('y');
  await page.getByLabel('Prediction column(s)').fill('private_probability');
  await page.getByLabel('Claimed metric').fill('auc=0.99');
  await page.getByRole('button',{name:'Run audit'}).click();
  await expect(page.getByTestId('finding-critical').first()).toContainText('private_client_code',{timeout:90000});
  await expect(page.getByRole('button',{name:'Download report (HTML)'})).toBeVisible();
  await page.getByText('Preview decision brief', {exact:true}).click();
  const preview = await page.getByTestId('decision-brief').innerText();
  const pending = page.waitForEvent('download');
  await page.getByRole('button',{name:'Save brief (TXT)'}).click();
  const file = await pending;
  const {readFile} = await import('node:fs/promises');
  const brief = await readFile(await file.path(),'utf8');
  expect(file.suggestedFilename()).toBe('model-review.txt');
  expect(brief).toBe(preview);
  expect(brief).toContain('Do not ship');
  expect(brief).toContain('Reported ROC AUC 0.9900');
  expect(brief).toContain('Check for a copy of the outcome');
  expect(brief).toContain('Unavailable checks');
  expect(brief).not.toMatch(/private_|[0-9a-f]{32}|import pandas|\.csv/i);
});

test('approved fixes retrain the model and show before and after', async ({ page, request }, info) => {
  await expect
    .poll(async () => (await request.get('http://127.0.0.1:8000/health').catch(() => null))?.status(), { timeout: 120_000 })
    .toBe(200);
  // A real skops model that reads a copy of the label.
  const dir = info.outputPath('');
  const script = `
import sys; from pathlib import Path
import numpy as np, pandas as pd, skops.io as sio
from sklearn.linear_model import LogisticRegression
d = Path(sys.argv[1]); rng = np.random.default_rng(1)
df = pd.DataFrame(rng.normal(size=(600, 2)), columns=["a", "b"])
df["y"] = ((df.a + 0.5 * df.b + rng.normal(0, 1, 600)) > 0).astype(int); df["leak"] = df.y
df[:400].to_csv(d / "train.csv", index=False); df[400:].to_csv(d / "test.csv", index=False)
sio.dump(LogisticRegression().fit(df[:400][["a", "b", "leak"]], df.y[:400]), d / "m.skops")`;
  execFileSync(process.env.PYTHON ?? 'python', ['-c', script, dir]);

  await page.goto('/#/audit');
  await page.getByLabel('Data file', { exact: true }).setInputFiles(`${dir}/test.csv`);
  await page.getByLabel('Label column').fill('y');
  await page.getByLabel('What the audit looks at').selectOption('model');
  await page.getByLabel('Model file').setInputFiles(`${dir}/m.skops`);
  await page.getByLabel('Model input columns').fill('a,b,leak');
  await page.getByLabel('Training data file').setInputFiles(`${dir}/train.csv`);
  await page.getByRole('button', { name: 'Run audit' }).click();

  const approve = page.getByRole('button', { name: 'Approve and retrain' });
  await expect(approve).toBeDisabled({ timeout: 120_000 }); // nothing happens without a person's tick
  await page.getByRole('checkbox', { name: /Drop 'leak'/ }).first().check();
  await approve.click();
  const outcome = page.getByTestId('fix-outcome');
  await expect(outcome).toContainText("Drop 'leak'", { timeout: 120_000 });
  await expect(outcome.getByRole('row', { name: /roc_auc 1\.0000 0\./ })).toBeVisible();
  await page.screenshot({ path: info.outputPath('outcome.png'), fullPage: true });

  // The original is still there and says its rows were used; after a reload the files must come again.
  await page.getByRole('button', { name: 'Open the original audit' }).click();
  await expect(page.getByTestId('fix-reuse')).toContainText('already scored 1 retrained model');
  await expect(page.getByLabel('Model for retraining')).toHaveCount(0);
  await page.reload();
  await page.getByRole('button', { name: /test\.csv(?! · retrained)/ }).last().click();
  await expect(page.getByLabel('Model for retraining')).toBeVisible();
});
