import { defineConfig } from '@playwright/test';

// BASE_URL: the UI behind Nginx. PHP_URL: the PHP port itself, a different origin, for the CORS test.
export default defineConfig({
  testDir: 'tests',
  timeout: 30_000,
  retries: 0,
  forbidOnly: !!process.env['CI'],
  reporter: [['list'], ['html', { open: 'never' }]],
  use: {
    baseURL: process.env['BASE_URL'] ?? 'http://localhost:8080',
    screenshot: 'on',
    trace: 'retain-on-failure',
  },
});
