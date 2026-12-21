import { expect, test } from '@playwright/test';

test('the UI picks the PHP API and shows a live score', async ({ page }) => {
  const scored = page.waitForResponse((r) => r.url().endsWith('/api/php/predict') && r.status() === 200);
  await page.goto('/');
  await expect(page.locator('.engine summary')).toContainText('via the PHP API');
  await page.getByLabel('Comment').fill('You are an idiot and your argument is garbage.');
  await scored;
  await expect(page.locator('.score')).toContainText('would flag this');
});

test('probe page scores identity terms through the PHP API', async ({ page }) => {
  const probed = page.waitForResponse((r) => r.url().endsWith('/api/php/probe') && r.status() === 200);
  await page.goto('/#/probe');
  await probed;
  await expect(page.locator('.strip .row')).toHaveCount(14);
  await expect(page.getByText('through the PHP API', { exact: false }).last()).toBeVisible();
});

test('findings page shows the research results', async ({ page }) => {
  await page.goto('/#/findings');
  await expect(page.locator('.tbl').first()).toBeVisible();
});

test('a reader signs up, saves a reading, reopens it and signs out', async ({ page }) => {
  const username = `ui_${Date.now().toString(36)}`;
  await page.goto('/#/saved');
  await page.getByLabel('Username').fill(username);
  await page.getByLabel(/^Password/).fill(`pw-${username}`);
  await page.getByRole('button', { name: 'Create account' }).click();
  await expect(page.getByText(`Signed in as ${username}`)).toBeVisible();

  await page.getByLabel('Score and save a comment').fill('What a pathetic, brainless take.');
  await page.getByRole('button', { name: 'Score and save' }).click();
  const row = page.getByTestId('records').locator('tbody tr');
  await expect(row).toHaveCount(1);
  await expect(page.getByTestId('detail')).toContainText('Python model service');

  await page.reload();
  await row.getByRole('button').click();
  await expect(page.getByTestId('detail')).toContainText('What a pathetic, brainless take.');

  await page.getByRole('button', { name: 'Sign out' }).click();
  await expect(page.getByRole('button', { name: 'Create account' })).toBeVisible();
});
