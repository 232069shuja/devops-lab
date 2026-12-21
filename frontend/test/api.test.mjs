import { afterEach, test } from 'node:test';
import assert from 'node:assert/strict';
import { ApiError, callApi } from '../src/app/core/api.ts';

const realFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = realFetch; });

function answer(body, status = 200) {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init });
    return new Response(body, { status });
  };
  return calls;
}

test('GET without a body, trailing slash trimmed', async () => {
  const calls = answer('{"ok":true}');
  assert.deepEqual(await callApi('http://api.test/', '/health'), { ok: true });
  assert.equal(calls[0].url, 'http://api.test/health');
  assert.equal(calls[0].init.method, 'GET');
  assert.equal(calls[0].init.headers['Authorization'], undefined);
});

test('POST sends JSON and the bearer token', async () => {
  const calls = answer('{}');
  await callApi('/api/php', '/records', { body: { text: 'hi' }, token: 'abc' });
  assert.equal(calls[0].init.method, 'POST');
  assert.equal(calls[0].init.body, '{"text":"hi"}');
  assert.equal(calls[0].init.headers['Authorization'], 'Bearer abc');
});

test('an API error keeps its message and status', async () => {
  answer('{"error":"That username is taken."}', 409);
  await assert.rejects(callApi('', '/register', { body: {} }), (e) =>
    e instanceof ApiError && e.status === 409 && e.message === 'That username is taken.');
});

test('an HTML page is rejected, not treated as the API', async () => {
  answer('<!doctype html>');
  await assert.rejects(callApi('', '/health'), /did not answer with JSON/);
});
