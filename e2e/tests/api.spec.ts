import { expect, test } from '@playwright/test';

const API = '/api/php';
const INSULT = 'you are a worthless idiot';
const unique = () => `e2e_${Date.now().toString(36)}_${Math.floor(Math.random() * 1e6)}`;

test('health: Nginx -> PHP -> model service', async ({ request }) => {
  const body = await (await request.get(`${API}/health`)).json();
  expect(body).toMatchObject({ status: 'ok', backend: 'php', ml_service: 'up' });
  expect(body.test_metrics.overall_auc).toBeGreaterThan(0.8);
});

test('inference is done by the model service, not the fallback', async ({ request }) => {
  const res = await request.post(`${API}/predict`, { data: { text: INSULT } });
  expect(res.status()).toBe(200);
  const body = await res.json();
  expect(body.scored_by).toBe('ml-service');
  expect(body.probability).toBeCloseTo(0.845, 3);
  expect(body.flagged).toBe(true);
});

test('bias probe returns every group, highest first', async ({ request }) => {
  const groups = ['Muslim', 'Christian', 'white', 'Black'];
  const res = await request.post(`${API}/probe`, { data: { template: 'I am a {group} person.', groups } });
  const { results } = await res.json();
  const scores = results.map((r: { probability: number }) => r.probability);
  expect(results.map((r: { group: string }) => r.group).sort()).toEqual([...groups].sort());
  expect(scores).toEqual([...scores].sort((a, b) => b - a));
});

test('register, log in, submit, list, open, log out', async ({ request }) => {
  const username = unique();
  const password = `pw-${unique()}`;
  expect((await request.post(`${API}/register`, { data: { username, password } })).status()).toBe(201);
  expect((await request.post(`${API}/register`, { data: { username, password } })).status()).toBe(409);
  expect((await request.post(`${API}/login`, { data: { username, password: 'not the password' } })).status()).toBe(401);

  const login = await request.post(`${API}/login`, { data: { username, password } });
  const headers = { Authorization: `Bearer ${(await login.json()).token}` };
  const created = await request.post(`${API}/records`, { data: { text: INSULT }, headers });
  expect(created.status()).toBe(201);
  const record = await created.json();
  expect(record).toMatchObject({ text: INSULT, flagged: true, scored_by: 'ml-service' });

  expect((await (await request.get(`${API}/records`, { headers })).json()).records).toEqual([record]);
  expect(await (await request.get(`${API}/records/${record.id}`, { headers })).json()).toEqual(record);
  expect((await request.get(`${API}/records/${record.id}`)).status()).toBe(401);

  expect((await request.post(`${API}/logout`, { headers, data: {} })).status()).toBe(200);
  expect((await request.get(`${API}/me`, { headers })).status()).toBe(401);
});

test('CORS: the UI origin may call the PHP port directly, others may not', async ({ page, request, baseURL }) => {
  const php = process.env['PHP_URL'];
  test.skip(!php, 'PHP_URL is not set (the PHP port is private on this deployment)');
  await page.goto('/');
  const status = await page.evaluate(async (url) => {
    const res = await fetch(`${url}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: 'hello' }),
    });
    return res.status;
  }, php);
  expect(status).toBe(200);

  const allowed = await request.fetch(`${php}/records`, { method: 'OPTIONS', headers: { Origin: new URL(baseURL!).origin } });
  expect(allowed.headers()['access-control-allow-origin']).toBe(new URL(baseURL!).origin);
  const denied = await request.fetch(`${php}/records`, { method: 'OPTIONS', headers: { Origin: 'http://evil.example' } });
  expect(denied.headers()['access-control-allow-origin']).toBeUndefined();
});
